"""PostgreSQL + PostGIS access (psycopg 3, small connection pool)."""
from __future__ import annotations

import json
from contextlib import contextmanager

import pandas as pd
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app import city
from app.config import settings

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(settings.pg_dsn, min_size=1, max_size=8, kwargs={"row_factory": dict_row}, open=True)
    return _pool


@contextmanager
def conn():
    with pool().connection() as c:
        yield c


def query(sql: str, params: dict | tuple | None = None) -> list[dict]:
    with conn() as c:
        return list(c.execute(sql, params or {}).fetchall())


def execute(sql: str, params: dict | tuple | None = None) -> None:
    with conn() as c:
        c.execute(sql, params or {})


def frame(sql: str, params: dict | None = None) -> pd.DataFrame:
    return pd.DataFrame(query(sql, params))


def seed_areas() -> None:
    with conn() as c:
        for a in city.AREAS:
            ring = ", ".join(f"{lon} {lat}" for lon, lat in city.area_polygon(a))
            c.execute(
                """INSERT INTO areas (id, name, profile, geom)
                   VALUES (%s, %s, %s, ST_GeomFromText(%s, 4326))
                   ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, profile = EXCLUDED.profile, geom = EXCLUDED.geom""",
                (a.id, a.name, a.profile, f"POLYGON(({ring}))"),
            )


def insert_incident(i: dict) -> None:
    execute(
        """INSERT INTO incidents (id, ts, type, area_id, cell_id, severity, description, entities, event_id, geom)
           VALUES (%(id)s, %(ts)s, %(type)s, %(area_id)s, %(cell_id)s, %(severity)s, %(description)s,
                   %(entities)s, %(event_id)s, ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326))
           ON CONFLICT (id) DO NOTHING""",
        {**i, "entities": json.dumps(i.get("entities", []))},
    )


def insert_event(e: dict) -> None:
    lat, lon = city.cell_center(*e["cell"])
    execute(
        """INSERT INTO events (id, name, kind, area_id, start_ts, end_ts, expected_crowd, geom)
           VALUES (%(id)s, %(name)s, %(kind)s, %(area_id)s, %(start)s, %(end)s, %(expected_crowd)s,
                   ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326))
           ON CONFLICT (id) DO UPDATE SET end_ts = EXCLUDED.end_ts""",
        {**e, "lat": lat, "lon": lon},
    )


def insert_crowd(o: dict) -> None:
    execute(
        """INSERT INTO crowd_observations (ts, camera_id, area_id, cell_id, person_count, density, flow_mag,
                                           flow_entropy, source, geom)
           VALUES (%(ts)s, %(camera_id)s, %(area_id)s, %(cell_id)s, %(person_count)s, %(density)s, %(flow_mag)s,
                   %(flow_entropy)s, %(source)s, ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326))""",
        {"source": "vision", **o},
    )


def incidents_frame(hours: int) -> pd.DataFrame:
    return frame(
        """SELECT id, ts, type, area_id, cell_id, severity, entities FROM incidents
           WHERE ts > now() - make_interval(hours => %(h)s) ORDER BY ts""",
        {"h": hours},
    )


def events_frame() -> pd.DataFrame:
    return frame("SELECT id, name, kind, area_id, start_ts AS start, end_ts AS end, expected_crowd FROM events")


def crowd_frame(hours: int) -> pd.DataFrame:
    return frame(
        """SELECT ts, camera_id, area_id, cell_id, person_count, density, flow_mag, flow_entropy
           FROM crowd_observations WHERE ts > now() - make_interval(hours => %(h)s) ORDER BY ts""",
        {"h": hours},
    )


def insert_news(post: dict, cls: dict) -> None:
    execute(
        """INSERT INTO news_posts (id, ts, source, area_id, text, label, confidence, tension, probs, real, link, outlet, summary, matched)
           VALUES (%(id)s, %(ts)s, %(source)s, %(area_id)s, %(text)s, %(label)s, %(confidence)s, %(tension)s, %(probs)s,
                   %(real)s, %(link)s, %(outlet)s, %(summary)s, %(matched)s)
           ON CONFLICT (id) DO NOTHING""",
        {"real": False, "link": None, "outlet": None, "summary": None, "matched": None,
         **post, **cls, "probs": json.dumps(cls["probs"])},
    )


def news_frame(hours: int, real: bool = False) -> pd.DataFrame:
    """Classified posts. real=False (default) is the simulated stream that the risk model and
    tension detector are built on; real headlines are kept apart so real and simulated signals
    are never mixed in one score."""
    return frame(
        """SELECT id, ts, area_id, label, tension, confidence FROM news_posts
           WHERE real = %(r)s AND ts > now() - make_interval(hours => %(h)s) ORDER BY ts""",
        {"h": hours, "r": real},
    )


def recurring_entities_sql(area_id: str, hours: int = 72, min_count: int = 2) -> list[dict]:
    """Same answer as graph.store.recurring_entities, from the incidents' JSONB entity lists.
    Used when Neo4j is unavailable, so the investigator degrades instead of failing."""
    return query(
        """WITH e AS (
             SELECT i.id, i.type, i.ts, i.area_id, ent->>'id' AS eid, ent->>'kind' AS kind
             FROM incidents i, jsonb_array_elements(i.entities) ent
             WHERE i.ts >= now() - make_interval(hours => %(h)s) AND ent->>'kind' <> 'venue')
           SELECT eid AS id, kind, count(DISTINCT id) FILTER (WHERE area_id = %(a)s) AS n,
                  array_agg(DISTINCT type) FILTER (WHERE area_id = %(a)s) AS types,
                  (array_agg(id) FILTER (WHERE area_id = %(a)s))[1:8] AS incidents,
                  min(ts) FILTER (WHERE area_id = %(a)s)::text AS first_seen,
                  max(ts) FILTER (WHERE area_id = %(a)s)::text AS last_seen,
                  coalesce(array_agg(DISTINCT area_id) FILTER (WHERE area_id <> %(a)s), '{}') AS other_areas
           FROM e GROUP BY eid, kind
           HAVING count(DISTINCT id) FILTER (WHERE area_id = %(a)s) >= %(m)s
           ORDER BY n DESC LIMIT 10""",
        {"a": area_id, "h": hours, "m": min_count},
    )


def area_events_sql(area_id: str, hours: int = 72) -> list[dict]:
    return query(
        """SELECT ev.id, ev.name, ev.kind, ev.start_ts::text AS start, ev.end_ts::text AS "end", ev.expected_crowd,
                  (SELECT count(*) FROM incidents i WHERE i.event_id = ev.id) AS linked_incidents
           FROM events ev WHERE ev.area_id = %(a)s AND ev.end_ts >= now() - make_interval(hours => %(h)s)""",
        {"a": area_id, "h": hours},
    )


def area_subgraph_sql(area_id: str, hours: int = 48, limit: int = 250) -> dict:
    """Relationship map without Neo4j: incidents in the area, their non-venue entities and events."""
    rows = query(
        """SELECT id, type, entities, event_id FROM incidents
           WHERE area_id = %(a)s AND ts > now() - make_interval(hours => %(h)s) ORDER BY ts DESC LIMIT %(l)s""",
        {"a": area_id, "h": hours, "l": limit},
    )
    from app import city
    nodes = {area_id: {"id": area_id, "group": "area", "label": city.AREA_BY_ID[area_id].name, "kind": None}}
    links = []
    ev_names = {e["id"]: e["name"] for e in query("SELECT id, name FROM events WHERE area_id = %(a)s", {"a": area_id})}
    for r in rows:
        nodes[r["id"]] = {"id": r["id"], "group": "incident", "label": r["id"], "kind": r["type"]}
        links.append({"source": r["id"], "target": area_id})
        for e in r["entities"]:
            if e["kind"] == "venue":
                continue
            nodes.setdefault(e["id"], {"id": e["id"], "group": "entity", "label": e["id"], "kind": e["kind"]})
            links.append({"source": r["id"], "target": e["id"]})
        if r["event_id"]:
            nodes.setdefault(r["event_id"], {"id": r["event_id"], "group": "event", "label": ev_names.get(r["event_id"], r["event_id"]), "kind": "event"})
            links.append({"source": r["id"], "target": r["event_id"]})
    deg: dict[str, int] = {}
    for l in links:
        deg[l["target"]] = deg.get(l["target"], 0) + 1
    for n in nodes.values():
        n["degree"] = deg.get(n["id"], 0)
    return {"nodes": list(nodes.values()), "links": links, "source": "sql_fallback"}
