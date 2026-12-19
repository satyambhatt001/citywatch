"""Periodic analysis: spike detection, crowd anomaly detection and risk scoring.

The API runs `run_cycle()` in the background every SCAN_INTERVAL_S seconds; it can also be
triggered by POST /admin/scan. Results are written to Postgres (and anomalies to Neo4j).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import pandas as pd

from app import db
from app.config import settings
from app.detection.spikes import TUNED, crowd_anomalies, detect_spikes
from app.graph import store
from app.ml.features import build_features
from app.ml.model import RiskModel, train

log = logging.getLogger("pipeline")
_model: RiskModel | None = None


def model() -> RiskModel:
    global _model
    if _model is None:
        _model = RiskModel(settings.model_dir)
    return _model


def _save_anomaly(a: dict) -> None:
    rec = {
        "kind": a["kind"], "level": a["level"], "unit": a["unit"], "area_id": a["area_id"],
        "window_start": a.get("window_start"), "window_end": a["window_end"],
        "observed": a.get("observed"), "expected": a.get("expected"), "p_value": a.get("p_value"),
        "severity": a["severity"], "details": json.dumps(a.get("details", {}), default=str),
    }
    rows = db.query(
        """INSERT INTO anomalies (kind, level, unit, area_id, window_start, window_end, observed, expected, p_value, severity, details)
           VALUES (%(kind)s, %(level)s, %(unit)s, %(area_id)s, %(window_start)s, %(window_end)s, %(observed)s,
                   %(expected)s, %(p_value)s, %(severity)s, %(details)s)
           ON CONFLICT (kind, unit, window_end) DO UPDATE SET severity = EXCLUDED.severity, details = EXCLUDED.details
           RETURNING id""",
        rec,
    )
    try:
        store.upsert_anomaly({"id": f"ANOM-{rows[0]['id']}", "kind": a["kind"], "severity": a["severity"],
                              "window_end": pd.Timestamp(a["window_end"]).isoformat(), "area_id": a["area_id"]})
    except Exception:  # noqa: BLE001 - graph is enrichment; don't fail the scan
        log.warning("could not write anomaly to graph", exc_info=True)


def scan_spikes(inc: pd.DataFrame, now: datetime) -> list[dict]:
    from app import city
    found = []
    for level in ("area_id", "cell_id"):
        best: dict[str, dict] = {}
        for w in TUNED["windows"]:  # a short burst and a sustained rise are both worth flagging
            for s in detect_spikes(inc, now, window_hours=w, level=level, baseline_days=TUNED["baseline_days"],
                                   p_threshold=TUNED["p_threshold"] if level == "area_id" else TUNED["p_threshold"] / 5,
                                   min_count=TUNED["min_count"] if level == "area_id" else 3):
                if s["unit"] not in best or s["p_value"] < best[s["unit"]]["p_value"]:
                    best[s["unit"]] = {**s, "window_hours": w}
        for s in best.values():
            area_id = s["unit"] if level == "area_id" else city.area_of_cell(*city.parse_cell(s["unit"])).id
            a = {**s, "area_id": area_id, "window_end": now.replace(minute=0, second=0, microsecond=0),
                 "details": {"drivers": s["drivers"], "ratio": s["ratio"], "window_hours": s["window_hours"]}}
            _save_anomaly(a)
            found.append(a)
    return found


def scan_crowd(now: datetime) -> list[dict]:
    cr = db.crowd_frame(24 * 14)
    if cr.empty:
        return []
    flagged = crowd_anomalies(cr, z_threshold=TUNED["crowd_z"])
    recent = flagged[(flagged.is_anomaly) & (flagged.ts > pd.Timestamp(now) - pd.Timedelta(hours=6))]
    out = []
    for cam, g in recent.groupby("camera_id"):
        top = g.sort_values("anomaly_score").iloc[-1]
        a = {
            "kind": "crowd_anomaly", "level": "camera", "unit": cam, "area_id": top.area_id,
            "window_start": g.ts.min().to_pydatetime(), "window_end": top.ts.floor("h").to_pydatetime(),
            "observed": float(top.person_count), "expected": None, "p_value": None,
            "severity": round(float(min(10, top.anomaly_score)), 2),
            "details": {"count_z": round(float(top.count_z), 2), "flow_z": round(float(top.flow_z), 2),
                        "person_count": int(top.person_count), "readings_flagged": int(len(g))},
        }
        _save_anomaly(a)
        out.append(a)
    return out


def scan_tension(now: datetime) -> list[dict]:
    """Surges in unrest / crime-concern posts: the same seasonal Poisson test as incidents,
    applied to classified news and social posts. Often fires *before* incidents rise."""
    nw = db.news_frame(24 * 16)
    if nw.empty:
        return []
    sig = nw[nw.label.isin(["unrest", "crime_concern"])].rename(columns={"label": "type"})
    best: dict[str, dict] = {}
    for w in (6, 12):
        for s in detect_spikes(sig, now, window_hours=w, level="area_id", min_count=3, p_threshold=TUNED["p_threshold"]):
            if s["unit"] not in best or s["p_value"] < best[s["unit"]]["p_value"]:
                best[s["unit"]] = {**s, "window_hours": w}
    out = []
    for s in best.values():
        a = {**s, "kind": "tension_surge", "area_id": s["unit"], "window_end": now.replace(minute=0, second=0, microsecond=0),
             "details": {"drivers": s["drivers"], "ratio": s["ratio"], "window_hours": s["window_hours"]}}
        _save_anomaly(a)
        out.append(a)
    return out


def features_now(now: datetime) -> pd.DataFrame | None:
    inc = db.incidents_frame(24 * 60)
    if inc.empty:
        return None
    cr = db.crowd_frame(24 * 60)
    if not cr.empty:
        cr = crowd_anomalies(cr, z_threshold=TUNED["crowd_z"])
    return build_features(inc, db.events_frame(), cr, now=pd.Timestamp(now), news=db.news_frame(24 * 60))


def score_risk(now: datetime) -> list[dict]:
    m = model()
    if not m.ready:
        return []
    feats = features_now(now)
    if feats is None:
        return []
    scores = m.score_latest(feats)
    for s in scores:
        db.execute(
            "INSERT INTO risk_scores (area_id, score, contributions, model_version) VALUES (%s, %s, %s, %s)",
            (s["area_id"], s["score"], json.dumps(s), s["model_version"]),
        )
    return scores


AUTO_TRAIN_MIN_INCIDENTS = 1500


def run_cycle() -> dict:
    now = datetime.now(timezone.utc)
    if not model().ready:  # first run: train automatically once enough history has been ingested
        n = db.query("SELECT count(*) AS n FROM incidents")[0]["n"]
        if n >= AUTO_TRAIN_MIN_INCIDENTS:
            log.info("no model yet and %d incidents ingested: training", n)
            try:
                retrain()
            except Exception:  # noqa: BLE001
                log.exception("auto-train failed")
    inc = db.incidents_frame(24 * 16)
    spikes = scan_spikes(inc, now) if not inc.empty else []
    crowd = scan_crowd(now)
    tension = scan_tension(now)
    risk = score_risk(now)
    log.info("cycle: %d spikes, %d crowd anomalies, %d tension surges, %d risk scores", len(spikes), len(crowd), len(tension), len(risk))
    return {"spikes": len(spikes), "crowd_anomalies": len(crowd), "tension_surges": len(tension), "risk_scored": len(risk)}


def retrain() -> dict:
    global _model
    feats = features_now(datetime.now(timezone.utc))
    if feats is None:
        raise ValueError("no incidents ingested yet")
    meta = train(feats, settings.model_dir)
    _model = RiskModel(settings.model_dir)
    return meta


if __name__ == "__main__":  # python -m app.pipeline train
    import sys
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(retrain() if sys.argv[-1] == "train" else run_cycle(), indent=2, default=str))
