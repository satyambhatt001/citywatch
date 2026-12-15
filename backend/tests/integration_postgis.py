# Run against a live PostGIS:  PG_DSN=... python tests/integration_postgis.py
"""Integration: real PostGIS, real ingest handlers, analysis cycle, every API endpoint.
Neo4j is replaced by no-op writes + the SQL fallback for reads (not available in this sandbox)."""
import os, time, json, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("PG_DSN", "postgresql://city:city@localhost:5432/city")
os.environ.update(MODEL_DIR="/tmp/integ_models",
                  NEO4J_URI="bolt://127.0.0.1:1", SCAN_INTERVAL_S="3600")
import logging; logging.basicConfig(level=logging.WARNING)
from datetime import datetime, timezone
from app.graph import store
def down(*a, **k): raise ConnectionError("neo4j not running in sandbox")
for f in ("upsert_incident", "upsert_event", "upsert_anomaly", "init_schema"): setattr(store, f, lambda *a, **k: None)
for f in ("recurring_entities", "area_events", "area_subgraph"): setattr(store, f, down)

from app import db
from app.streaming.consumer import handle
from app.config import TOPIC_INCIDENTS, TOPIC_EVENTS, TOPIC_CROWD, TOPIC_NEWS
from app.simulator.scenarios import generate_history_full
t = time.time()
db.seed_areas()
h = generate_history_full(90, datetime.now(timezone.utc), seed=7)
for e in h["events"]: handle(TOPIC_EVENTS, json.loads(json.dumps(e, default=str)))
for i in h["incidents"]: handle(TOPIC_INCIDENTS, i)
for c in h["crowd"]: handle(TOPIC_CROWD, c)
for n in h["news"]: handle(TOPIC_NEWS, n)
print(f"ingested in {time.time()-t:.0f}s:", {k: db.query(f"select count(*) n from {k}")[0]["n"] for k in ["incidents","events","crowd_observations","news_posts"]})

from app import pipeline
t = time.time(); print("cycle:", pipeline.run_cycle(), f"{time.time()-t:.0f}s")
print("model:", json.dumps(json.load(open("/tmp/integ_models/risk_model.json"))["metrics"]))

from fastapi.testclient import TestClient
from app.main import app
with TestClient(app) as c:
    for path in ["/health", "/areas", "/incidents?hours=6", "/anomalies", "/risk", "/crowd", "/news?area=E", "/news/summary", "/model", "/risk/history?area=A"]:
        r = c.get(path); assert r.status_code == 200, (path, r.status_code, r.text[:300])
        body = r.json(); n = len(body["features"]) if isinstance(body, dict) and "features" in body else len(body) if isinstance(body, list) else "ok"
        print(f"GET {path:24s} 200  items={n}")
    print("risk:", [(r["area_id"], r["score"], r["contributions"]["alert"]) for r in c.get("/risk").json()])
    print("anomalies:", [(a["kind"], a["unit"], round(a["severity"],1)) for a in c.get("/anomalies").json()][:12])
    g = c.get("/graph/area/A").json(); print("graph (SQL fallback):", len(g["nodes"]), "nodes", len(g["links"]), "links; top:", sorted([(n["degree"], n["id"]) for n in g["nodes"] if n["group"]!="incident"], reverse=True)[:5])
    for q in ["Why is Area A showing elevated risk?", "What is happening at Station Road?", "anything unusual?"]:
        r = c.post("/investigate", json={"question": q}).json()
        print("\nQ:", q, "| area", r["area"], "| mode", r["mode"], "| evidence", [e["source"].split(" ")[0] for e in r["evidence"]])
        print(r["answer"][:1600])
