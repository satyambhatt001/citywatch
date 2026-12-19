"""Offline tests: simulator, detectors, features, model and investigator narrative.
No database, Kafka or Neo4j needed:  cd backend && pytest -q"""
from datetime import datetime, timezone

import pandas as pd
import pytest

from app import city
import numpy as np

from app.detection.spikes import TUNED, crowd_anomalies, detect_spikes, hourly_counts, pvalues
from app.investigator.engine import template_answer
from app.ml.features import FEATURES, build_features
from app.ml.model import RiskModel, train
from app.nlp.classifier import NewsClassifier, evaluate
from app.simulator.news import LABELS
from app.simulator.scenarios import generate_history, generate_history_full

NOW = datetime(2026, 3, 1, 18, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def history():
    h = generate_history_full(56, NOW, seed=3)
    live = {s.name: s for s in h["scenarios"] if s.end > NOW}
    return pd.DataFrame(h["incidents"]), pd.DataFrame(h["events"]), pd.DataFrame(h["crowd"]), live


@pytest.fixture(scope="module")
def clf(tmp_path_factory):
    return NewsClassifier(model_dir=str(tmp_path_factory.mktemp("m")))


@pytest.fixture(scope="module")
def full(clf):
    h = generate_history_full(56, NOW, seed=3)
    news = pd.DataFrame(h["news"])
    pred = clf.predict(news.text.tolist())
    news["label"], news["tension"] = [p["label"] for p in pred], [p["tension"] for p in pred]
    return h, news


def test_city_geometry():
    assert sum(len(a.cells) for a in city.AREAS) == city.ROWS * city.COLS
    for a in city.AREAS:
        assert city.area_of_cell(*a.cam).id == a.id, f"camera of {a.name} must sit inside it"
    for r in range(city.ROWS):
        for c in range(city.COLS):
            assert city.area_of_cell(r, c)
    assert city.resolve_area("Why is area a risky?").id == "A"
    assert city.resolve_area("what is happening at Pune Station").name == "Pune Station"
    assert city.resolve_area("why is laxmi road flagged").name == "Peth Area"
    assert city.resolve_area("is kothrud safe tonight").name == "Kothrud"
    assert city.resolve_area("pimple saudagar traffic").name == "Pimple Saudagar"  # longest landmark wins over "pimpri"
    assert city.resolve_area("hello") is None


def test_planted_spike_is_found(history):
    inc, _, _, live = history
    market = live["organised-theft-night-market"].area_id
    hits = {s["unit"]: s for w in (6, 12, 24) for s in detect_spikes(inc, NOW, window_hours=w)}
    assert market in hits, f"the organised-theft episode in {city.AREA_BY_ID[market].name} should be detected"
    assert hits[market]["drivers"][0]["type"] in ("theft", "vehicle_theft")


def test_episodes_rotate_across_seeds():
    homes = {generate_history_full(3, NOW, seed=s)["scenarios"][0].area_id for s in range(8)}
    assert len(homes) >= 2, "the planted theft wave must not always land in the same locality"


def test_crowd_anomaly_at_event_camera(history):
    _, _, cr, live = history
    cams = [f"CAM-{s.area_id}" for s in live.values()]
    flagged = crowd_anomalies(cr, z_threshold=TUNED["crowd_z"])
    recent = flagged[flagged.ts > pd.Timestamp(NOW) - pd.Timedelta(hours=5)]
    assert recent[recent.is_anomaly].camera_id.isin(cams).any()


def test_vectorised_scan_matches_detect_spikes(history):
    """The replay used for tuning and model targets must agree with the live detector."""
    inc, _, _, _ = history
    areas = [a.id for a in city.AREAS]
    start = pd.Timestamp(NOW) - pd.Timedelta(days=56)
    m = hourly_counts(inc, start, 56 * 24, areas)
    p, obs = pvalues(m, 12, 14)
    for hours_back in (0, 30, 200):
        t = 56 * 24 - hours_back
        now = start + pd.Timedelta(hours=t)
        live = {s["unit"]: s for s in detect_spikes(inc, now.to_pydatetime(), window_hours=12, p_threshold=1.0, min_count=0)}
        for i, a in enumerate(areas):
            if a in live:
                assert live[a]["observed"] == obs[t, i]
                assert abs(live[a]["p_value"] - p[t, i]) < 1e-9


def test_news_classifier_generalises_to_unseen_phrasing(clf):
    r = evaluate(lambda t: [x["label"] for x in clf.predict(t)], n=1000)
    assert r["macro_f1"] > 0.85
    out = clf.predict(["Call to join the protest march at Station Road tomorrow, thousands expected"])[0]
    assert out["label"] == "unrest" and out["tension"] > 0.7 and set(out["probs"]) == set(LABELS)


def test_social_signal_leads_protest(full):
    """Unrest posts should rise in the protest locality before the protest starts (mobilisation)."""
    h, news = full
    protest = next(s for s in h["scenarios"] if s.name == "fare-protest")
    ts = pd.to_datetime(news.ts, utc=True)
    before = news[(news.area_id == protest.area_id) & (news.label == "unrest") & (ts >= pd.Timestamp(protest.start) - pd.Timedelta(hours=8))
                  & (ts < pd.Timestamp(protest.start))]
    usual = news[(news.area_id == protest.area_id) & (news.label == "unrest") & (ts < pd.Timestamp(protest.start) - pd.Timedelta(days=1))]
    per8h_usual = len(usual) / ((ts.max() - ts.min()) / pd.Timedelta(hours=8))
    assert len(before) >= 3 * max(per8h_usual, 1)


def _feats(full):
    h, news = full
    return build_features(pd.DataFrame(h["incidents"]), pd.DataFrame(h["events"]), crowd_anomalies(pd.DataFrame(h["crowd"])),
                          now=pd.Timestamp(NOW), news=news)


def test_features_have_no_future_leakage(full):
    f = _feats(full)
    assert set(FEATURES) <= set(f.columns)
    last = f.groupby("area_id").bucket.max()
    assert (last + pd.Timedelta(hours=6) == pd.Timestamp(NOW)).all(), "newest bucket must end exactly at now"
    # the last 12 h of buckets cannot be labelled yet (target looks 12 h ahead)
    recent = f[f.bucket > pd.Timestamp(NOW) - pd.Timedelta(hours=18)]
    assert recent.target.isna().all()
    # no labels before the detector has a full baseline
    early = f[f.bucket < f.bucket.min() + pd.Timedelta(days=TUNED["baseline_days"])]
    assert early.target.isna().all()


def test_train_calibrate_and_explain(full, tmp_path):
    f = _feats(full)
    meta = train(f, str(tmp_path))
    assert meta["metrics"]["ensemble"]["auc"] > 0.75
    assert meta["metrics"]["ensemble"]["auc"] > meta["metrics"]["persistence_baseline_auc"]
    scores = RiskModel(str(tmp_path)).score_latest(f)
    assert len(scores) == len(city.AREAS)
    assert all(0 <= s["score"] <= 1 and s["contributions"] for s in scores)
    by = {s["area_id"]: s["score"] for s in scores}
    assert len(set(by.values())) > 3, "calibration must not collapse scores"
    live = {s.area_id for s in full[0]["scenarios"] if s.end > NOW}
    assert max(by, key=by.get) in live, "a planted episode locality should rank first"


def test_template_answer_cites_evidence():
    ev = [
        {"id": "E1", "source": "risk_model (x)", "summary": "Risk model scores Area A at 0.81 (high).", "data": None},
        {"id": "E2", "source": "spike_detector (y)", "summary": "Area A: 30 incidents vs 9 usual.", "data": None},
        {"id": "E3", "source": "knowledge_graph (z)", "summary": "VEH-0042 recurs in 7 incidents.", "data": None},
    ]
    text = template_answer("why area a", city.AREA_BY_ID["A"], ev)
    for e in ("[E1]", "[E2]", "[E3]"):
        assert e in text
