"""FastAPI app: REST API for the dashboard + background analysis loop."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import city, db, pipeline
from app.config import settings
from app.graph import store
from app.investigator.engine import investigate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("api")


async def _loop():
    while True:
        try:
            await asyncio.to_thread(pipeline.run_cycle)
        except Exception:  # noqa: BLE001
            log.exception("analysis cycle failed")
        await asyncio.sleep(settings.scan_interval_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    for _ in range(30):
        try:
            db.seed_areas()
            break
        except Exception:  # noqa: BLE001
            log.info("waiting for postgres")
            await asyncio.sleep(2)
    task = asyncio.create_task(_loop())
    yield
    task.cancel()


app = FastAPI(title="City Intelligence Platform", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","), allow_methods=["*"], allow_headers=["*"])


def _fc(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


@app.get("/health")
def health():
    return {"ok": True, "model": pipeline.model().version}


@app.get("/areas")
def areas():
    """Area polygons with their latest risk score (GeoJSON)."""
    risk = {r["area_id"]: r for r in db.query(
        "SELECT DISTINCT ON (area_id) area_id, score, scored_at FROM risk_scores ORDER BY area_id, scored_at DESC")}
    counts = {r["area_id"]: r["n"] for r in db.query(
        "SELECT area_id, count(*) n FROM incidents WHERE ts > now() - interval '24 hours' GROUP BY area_id")}
    feats = []
    for a in city.AREAS:
        rk = risk.get(a.id)
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [city.area_polygon(a)]},
                      "properties": {"id": a.id, "name": a.name, "profile": a.profile, "rows": list(a.rows), "cols": list(a.cols),
                                     "landmark": a.landmark,
                                     "risk": rk["score"] if rk else None, "incidents_24h": counts.get(a.id, 0)}})
    return _fc(feats)


@app.get("/city")
def city_info():
    """Grid geometry for the dashboard's sector view."""
    return {"name": city.CITY, "rows": city.ROWS, "cols": city.COLS, "cell_deg": city.CELL_DEG,
            "center": [city.CENTER_LAT, city.CENTER_LON], "cameras": {k: list(v) for k, v in city.CAMERAS.items()},
            "simulated": True}


@app.get("/incidents")
def incidents(hours: int = Query(24, le=24 * 30), area: str | None = None):
    rows = db.query(
        """SELECT id, ts, type, area_id, cell_id, severity, description, entities, event_id,
                  ST_X(geom) lon, ST_Y(geom) lat FROM incidents
           WHERE ts > now() - make_interval(hours => %(h)s) AND (%(a)s::text IS NULL OR area_id = %(a)s)
           ORDER BY ts DESC LIMIT 5000""",
        {"h": hours, "a": area},
    )
    return _fc([{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.pop("lon"), r.pop("lat")]},
                 "properties": {**r, "ts": r["ts"].isoformat()}} for r in rows])


@app.get("/anomalies")
def anomalies(hours: int = 24, kind: str | None = None):
    return db.query(
        """SELECT id, kind, level, unit, area_id, window_start, window_end, observed, expected, p_value, severity, details
           FROM anomalies WHERE window_end > now() - make_interval(hours => %(h)s) AND (%(k)s::text IS NULL OR kind = %(k)s)
           ORDER BY window_end DESC, severity DESC LIMIT 200""",
        {"h": hours, "k": kind},
    )


@app.get("/risk")
def risk():
    rows = db.query("SELECT DISTINCT ON (area_id) area_id, score, contributions, scored_at FROM risk_scores ORDER BY area_id, scored_at DESC")
    return sorted(rows, key=lambda r: -r["score"])


@app.get("/risk/history")
def risk_history(area: str, hours: int = 48):
    return db.query(
        "SELECT scored_at, score FROM risk_scores WHERE area_id=%(a)s AND scored_at > now() - make_interval(hours => %(h)s) ORDER BY scored_at",
        {"a": area, "h": hours})


@app.get("/crowd")
def crowd(hours: int = 6):
    return db.query(
        """SELECT DISTINCT ON (camera_id) camera_id, area_id, ts, person_count, flow_mag, source, ST_X(geom) lon, ST_Y(geom) lat
           FROM crowd_observations WHERE ts > now() - make_interval(hours => %(h)s) ORDER BY camera_id, ts DESC""",
        {"h": hours})


@app.get("/news")
def news(hours: int = 12, area: str | None = None, min_tension: float = 0.0):
    """Simulated posts (the stream the risk model uses)."""
    return db.query(
        """SELECT id, ts, source, area_id, text, label, confidence, tension FROM news_posts
           WHERE NOT real AND ts > now() - make_interval(hours => %(h)s) AND (%(a)s::text IS NULL OR area_id = %(a)s)
             AND tension >= %(t)s ORDER BY tension DESC, ts DESC LIMIT 50""",
        {"h": hours, "a": area, "t": min_tension})


@app.get("/news/summary")
def news_summary(hours: int = 12):
    return db.query(
        """SELECT area_id, count(*) AS posts, round(sum(tension)::numeric, 1) AS tension,
                  count(*) FILTER (WHERE label='unrest') AS unrest, count(*) FILTER (WHERE label='crime_concern') AS crime_concern
           FROM news_posts WHERE NOT real AND ts > now() - make_interval(hours => %(h)s) GROUP BY area_id ORDER BY tension DESC""",
        {"h": hours})


# ---------------------------------------------------------------- real Pune news + labelling
LABELS = ["neutral", "civic_complaint", "event_info", "crime_concern", "unrest"]


@app.get("/news/real")
def real_news(hours: int = 72, area: str | None = None, unlabeled: bool = False, limit: int = Query(60, le=300)):
    """Live Pune headlines (RSS), newest first, with the model's label and any human label."""
    return db.query(
        """SELECT p.id, p.ts, p.area_id, p.text, p.summary, p.link, p.outlet, p.matched, p.label AS predicted,
                  p.confidence, p.tension, l.label AS human_label
           FROM news_posts p LEFT JOIN news_labels l ON l.post_id = p.id
           WHERE p.real AND p.ts > now() - make_interval(hours => %(h)s)
             AND (%(a)s::text IS NULL OR p.area_id = %(a)s) AND (NOT %(u)s OR l.label IS NULL)
           ORDER BY p.ts DESC LIMIT %(n)s""",
        {"h": hours, "a": area, "u": unlabeled, "n": limit})


class Label(BaseModel):
    label: str


@app.post("/news/{post_id}/label")
def label_post(post_id: str, body: Label):
    if body.label not in LABELS:
        raise HTTPException(400, f"label must be one of {LABELS}")
    if not db.query("SELECT 1 FROM news_posts WHERE id = %(i)s AND real", {"i": post_id}):
        raise HTTPException(404, "no real headline with that id")
    db.execute("""INSERT INTO news_labels (post_id, label) VALUES (%(i)s, %(l)s)
                  ON CONFLICT (post_id) DO UPDATE SET label = EXCLUDED.label, labeled_at = now()""",
               {"i": post_id, "l": body.label})
    return label_stats()


@app.get("/news/labels")
def label_stats():
    rows = db.query("SELECT label, count(*) n FROM news_labels GROUP BY label")
    total = db.query("SELECT count(*) n FROM news_posts WHERE real")[0]["n"]
    return {"labelled": sum(r["n"] for r in rows), "real_headlines": total, "by_label": {r["label"]: r["n"] for r in rows}}


@app.get("/news/feeds")
def feeds():
    return db.query("SELECT url, ok, items, last_error, checked_at, last_ok_at FROM news_feeds ORDER BY url")


@app.post("/admin/train-nlp")
def train_nlp():
    """Retrain the news classifier on synthetic data + your labels, report how it does on real
    headlines (cross-validated), then relabel every real headline with the new model."""
    from app.nlp.classifier import NewsClassifier, evaluate_on_human, train_tfidf
    rows = db.query("SELECT p.text, l.label FROM news_labels l JOIN news_posts p ON p.id = l.post_id")
    if len(rows) < 10:
        raise HTTPException(400, f"label at least 10 real headlines first (have {len(rows)})")
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    report = evaluate_on_human(texts, labels)
    train_tfidf(os.path.join(settings.model_dir, "news_tfidf.joblib"), human=(texts, labels))
    clf = NewsClassifier()
    posts = db.query("SELECT id, text FROM news_posts WHERE real")
    for i in range(0, len(posts), 200):
        chunk = posts[i:i + 200]
        for p, c in zip(chunk, clf.predict([x["text"] for x in chunk])):
            db.execute("UPDATE news_posts SET label=%(l)s, confidence=%(c)s, tension=%(t)s, probs=%(p)s WHERE id=%(i)s",
                       {"l": c["label"], "c": c["confidence"], "t": c["tension"], "p": json.dumps(c["probs"]), "i": p["id"]})
    report["relabelled"] = len(posts)
    with open(os.path.join(settings.model_dir, "news_human_eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


@app.get("/news/eval")
def news_eval():
    p = os.path.join(settings.model_dir, "news_human_eval.json")
    if not os.path.exists(p):
        return {"evaluated": False}
    with open(p) as f:
        return {"evaluated": True, **json.load(f)}


@app.get("/graph/area/{area_id}")
def graph(area_id: str, hours: int = 48):
    if area_id not in city.AREA_BY_ID:
        raise HTTPException(404, "unknown area")
    try:
        return store.area_subgraph(area_id, hours)
    except Exception:  # noqa: BLE001 - Neo4j down: serve the same shape from PostGIS
        log.warning("graph store unavailable; serving relationship map from SQL")
        return db.area_subgraph_sql(area_id, hours)


@app.get("/graph/area/{area_id}/recurring")
def recurring(area_id: str, hours: int = 72):
    try:
        return store.recurring_entities(area_id, hours)
    except Exception:  # noqa: BLE001
        return db.recurring_entities_sql(area_id, hours)


class Question(BaseModel):
    question: str


@app.post("/investigate")
def ask(q: Question):
    return investigate(q.question)


@app.get("/model")
def model_info():
    p = os.path.join(settings.model_dir, "risk_model.json")
    if not os.path.exists(p):
        return {"trained": False}
    with open(p) as f:
        return {"trained": True, **json.load(f)}


@app.post("/admin/scan")
def scan():
    return pipeline.run_cycle()


@app.post("/admin/train")
def retrain():
    try:
        meta = pipeline.retrain()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    pipeline.run_cycle()
    return meta
