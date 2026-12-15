"""Neo4j knowledge graph.

Schema
  (:Area {id,name})<-[:IN]-(:Cell {id})<-[:AT]-(:Incident {id,type,ts,severity})
  (:Incident)-[:INVOLVES]->(:Entity {id,kind})      kind: vehicle | group | venue
  (:Incident)-[:DURING]->(:Event {id,name,kind})-[:HELD_IN]->(:Area)
  (:Anomaly {id,kind,severity})-[:FLAGGED]->(:Area)

The graph answers questions SQL makes awkward: which actors keep recurring across incidents,
whether they also appear in other areas, and what events connect them.
"""
from __future__ import annotations

from neo4j import GraphDatabase

from app import city
from app.config import settings

_driver = None


def driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    return _driver


def init_schema() -> None:
    with driver().session() as s:
        for label in ("Area", "Cell", "Incident", "Entity", "Event", "Anomaly"):
            s.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")
        for a in city.AREAS:
            s.run("MERGE (a:Area {id:$id}) SET a.name=$name, a.profile=$profile", id=a.id, name=a.name, profile=a.profile)


def upsert_incident(i: dict) -> None:
    with driver().session() as s:
        s.run(
            """
            MERGE (a:Area {id:$area_id})
            MERGE (c:Cell {id:$cell_id}) MERGE (c)-[:IN]->(a)
            MERGE (i:Incident {id:$id})
              SET i.type=$type, i.ts=datetime($ts), i.severity=$severity, i.description=$description
            MERGE (i)-[:AT]->(c)
            FOREACH (_ IN CASE WHEN $event_id IS NULL THEN [] ELSE [1] END |
              MERGE (e:Event {id:$event_id}) MERGE (i)-[:DURING]->(e))
            WITH i
            UNWIND $entities AS ent
            MERGE (n:Entity {id: ent.id}) SET n.kind = ent.kind
            MERGE (i)-[:INVOLVES]->(n)
            """,
            **{**i, "entities": i.get("entities", []), "event_id": i.get("event_id")},
        )


def upsert_event(e: dict) -> None:
    with driver().session() as s:
        s.run(
            """MERGE (ev:Event {id:$id}) SET ev.name=$name, ev.kind=$kind, ev.start=datetime($start),
                   ev.end=datetime($end), ev.expected_crowd=$expected_crowd
               MERGE (a:Area {id:$area_id}) MERGE (ev)-[:HELD_IN]->(a)""",
            **e,
        )


def upsert_anomaly(an: dict) -> None:
    with driver().session() as s:
        s.run(
            """MERGE (x:Anomaly {id:$id}) SET x.kind=$kind, x.severity=$severity, x.window_end=datetime($window_end)
               MERGE (a:Area {id:$area_id}) MERGE (x)-[:FLAGGED]->(a)""",
            **an,
        )


def recurring_entities(area_id: str, hours: int = 72, min_count: int = 2) -> list[dict]:
    """Actors (vehicles, groups) linked to several incidents in the area, plus where else they appear."""
    with driver().session() as s:
        res = s.run(
            """
            MATCH (:Area {id:$area})<-[:IN]-(:Cell)<-[:AT]-(i:Incident)-[:INVOLVES]->(e:Entity)
            WHERE i.ts >= datetime() - duration({hours:$hours}) AND e.kind <> 'venue'
            WITH e, count(DISTINCT i) AS n, collect(DISTINCT i.type) AS types, collect(i.id)[..8] AS incidents,
                 min(i.ts) AS first_seen, max(i.ts) AS last_seen
            WHERE n >= $min
            OPTIONAL MATCH (e)<-[:INVOLVES]-(j:Incident)-[:AT]->(:Cell)-[:IN]->(other:Area)
            WHERE other.id <> $area AND j.ts >= datetime() - duration({hours:$hours})
            RETURN e.id AS id, e.kind AS kind, n, types, incidents,
                   toString(first_seen) AS first_seen, toString(last_seen) AS last_seen,
                   collect(DISTINCT other.id) AS other_areas
            ORDER BY n DESC LIMIT 10
            """,
            area=area_id, hours=hours, min=min_count,
        )
        return [r.data() for r in res]


def area_events(area_id: str, hours: int = 72) -> list[dict]:
    with driver().session() as s:
        res = s.run(
            """
            MATCH (ev:Event)-[:HELD_IN]->(:Area {id:$area})
            WHERE ev.end >= datetime() - duration({hours:$hours})
            OPTIONAL MATCH (i:Incident)-[:DURING]->(ev)
            RETURN ev.id AS id, ev.name AS name, ev.kind AS kind, toString(ev.start) AS start,
                   toString(ev.end) AS end, ev.expected_crowd AS expected_crowd, count(i) AS linked_incidents
            """,
            area=area_id, hours=hours,
        )
        return [r.data() for r in res]


def area_subgraph(area_id: str, hours: int = 48, limit: int = 250) -> dict:
    """Nodes/links for the frontend force graph: incidents in the area and everything they touch."""
    with driver().session() as s:
        res = s.run(
            """
            MATCH (a:Area {id:$area})<-[:IN]-(:Cell)<-[:AT]-(i:Incident)
            WHERE i.ts >= datetime() - duration({hours:$hours})
            WITH a, i ORDER BY i.ts DESC LIMIT $limit
            OPTIONAL MATCH (i)-[r]->(x) WHERE x:Entity OR x:Event
            RETURN a, i, collect(x) AS xs
            """,
            area=area_id, hours=hours, limit=limit,
        )
        nodes, links, seen = {}, [], set()

        def add(n, group):
            nid = n["id"]
            if nid not in nodes:
                label = n.get("name") or nid
                nodes[nid] = {"id": nid, "group": group, "label": label, "kind": n.get("kind") or n.get("type")}
            return nid

        for rec in res:
            a = add(rec["a"], "area")
            inc = add(rec["i"], "incident")
            nodes[inc]["kind"] = rec["i"].get("type")
            if (inc, a) not in seen:
                links.append({"source": inc, "target": a}); seen.add((inc, a))
            for x in rec["xs"]:
                grp = "event" if "Event" in x.labels else "entity"
                if grp == "entity" and x.get("kind") == "venue":
                    continue
                xid = add(x, grp)
                if (inc, xid) not in seen:
                    links.append({"source": inc, "target": xid}); seen.add((inc, xid))
        # degree, so the UI can size recurring actors larger
        deg: dict[str, int] = {}
        for l in links:
            deg[l["target"]] = deg.get(l["target"], 0) + 1
        for n in nodes.values():
            n["degree"] = deg.get(n["id"], 0)
        return {"nodes": list(nodes.values()), "links": links}
