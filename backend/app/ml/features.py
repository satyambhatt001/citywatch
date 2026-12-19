"""Feature engineering for area-level risk prediction.

Unit of prediction: (area, 6-hour bucket). Buckets are anchored so the newest one ends exactly
at `now`, which means the latest features always describe a complete 6 hours.

Target: will the spike detector flag this area at any point in the next 12 hours?

Why not "will the next 6 h have many incidents"? At these volumes that is mostly Poisson noise:
on simulated cities even an oracle that knows when a planted episode is running reaches only
AUC 0.60 on it (see app/ml/tune.py). A detector flag is a statistically confirmed abnormal
state, so predicting it is both learnable and what an operator actually wants to know.

Features only use information available at the end of the current bucket (no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app import city

BUCKET_H = 6
HORIZON_H = 12
FEATURES = [
    "count", "seasonal_base", "seasonal_ratio", "lag1", "lag2", "lag3", "lag4", "mean_7d", "ratio_to_7d", "trend",
    "same_bucket_yday", "bucket_of_day", "dow", "weekend",
    "theft_share", "disturbance_share", "severity_mean",
    "repeat_entities_24h", "event_active", "crowd_max_z",
    "news_tension", "news_tension_ratio", "unrest_posts", "crime_posts",
]

FEATURE_LABELS = {
    "count": "incidents in the last 6 hours",
    "lag1": "incidents in the previous 6-hour block",
    "lag2": "incidents 12 hours ago",
    "lag3": "incidents 18 hours ago",
    "lag4": "incidents 24 hours ago",
    "seasonal_base": "normal level for this time of day (14-day median)",
    "seasonal_ratio": "current level relative to normal for this time of day",
    "mean_7d": "7-day average per block",
    "ratio_to_7d": "current level relative to the 7-day average",
    "trend": "short-term trend (last block minus the one before)",
    "same_bucket_yday": "same time yesterday",
    "bucket_of_day": "time of day",
    "dow": "day of week",
    "weekend": "weekend",
    "theft_share": "share of incidents that are thefts",
    "disturbance_share": "share of incidents that are disturbances",
    "severity_mean": "average incident severity",
    "repeat_entities_24h": "entities (vehicles/groups) recurring across incidents in 24h",
    "event_active": "a large public event is underway in the area",
    "crowd_max_z": "peak crowd anomaly score from cameras",
    "news_tension": "tension in local news and social posts",
    "news_tension_ratio": "news and social tension relative to normal for this area",
    "unrest_posts": "posts about protests or unrest",
    "crime_posts": "posts voicing crime concerns",
}


def _anchor(ts: pd.Series, now: pd.Timestamp) -> pd.Series:
    step = pd.Timedelta(hours=BUCKET_H)
    k = ((now - ts) / step).apply(np.floor).astype(int)
    k = k.where(now - ts != k * step, k - 1)  # an event exactly at a boundary belongs to the earlier bucket
    return now - (k + 1) * step


def build_features(incidents: pd.DataFrame, events: pd.DataFrame | None = None, crowd: pd.DataFrame | None = None,
                   now: pd.Timestamp | None = None, news: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per (area_id, bucket) with FEATURES plus `target` (NaN for the last bucket)."""
    inc = incidents.copy()
    inc["ts"] = pd.to_datetime(inc["ts"], utc=True)
    now = pd.Timestamp(now or inc.ts.max()).tz_convert("UTC") if pd.Timestamp(now or inc.ts.max()).tzinfo else pd.Timestamp(now or inc.ts.max()).tz_localize("UTC")
    inc = inc[inc.ts <= now]
    inc["bucket"] = _anchor(inc.ts, now)
    start = inc.bucket.min()
    buckets = pd.date_range(start, now - pd.Timedelta(hours=BUCKET_H), freq=f"{BUCKET_H}h")
    idx = pd.MultiIndex.from_product([[a.id for a in city.AREAS], buckets], names=["area_id", "bucket"])

    g = inc.groupby(["area_id", "bucket"])
    df = pd.DataFrame(index=idx)
    df["count"] = g.size().reindex(idx, fill_value=0)
    df["theft_n"] = inc[inc.type == "theft"].groupby(["area_id", "bucket"]).size().reindex(idx, fill_value=0)
    df["dist_n"] = inc[inc.type == "disturbance"].groupby(["area_id", "bucket"]).size().reindex(idx, fill_value=0)
    df["severity_mean"] = g["severity"].mean().reindex(idx).fillna(0) if "severity" in inc else 0.0

    # repeated entities: entity ids appearing in >=2 incidents of the area within trailing 24h
    rep = _repeat_entities(inc, buckets)
    df["repeat_entities_24h"] = rep.reindex(idx, fill_value=0)

    df = df.reset_index().sort_values(["area_id", "bucket"])
    per = 24 // BUCKET_H
    grp = df.groupby("area_id")["count"]
    for k in range(1, 5):
        df[f"lag{k}"] = grp.shift(k)
    df["mean_7d"] = grp.transform(lambda s: s.shift(1).rolling(7 * per, min_periods=per).mean())
    df["ratio_to_7d"] = df["count"] / df["mean_7d"].clip(lower=0.5)
    df["trend"] = df["count"] - df["lag1"]
    df["same_bucket_yday"] = grp.shift(per)
    df["bucket_of_day"] = df.bucket.dt.hour // BUCKET_H
    df["seasonal_base"] = df.groupby(["area_id", "bucket_of_day"])["count"].transform(
        lambda s: s.shift(1).rolling(14, min_periods=3).median())  # median: an ongoing spike does not inflate "normal"
    df["seasonal_ratio"] = df["count"] / df["seasonal_base"].clip(lower=0.5)
    df["dow"] = df.bucket.dt.dayofweek
    df["weekend"] = (df.dow >= 5).astype(int)
    df["theft_share"] = df.theft_n / df["count"].clip(lower=1)
    df["disturbance_share"] = df.dist_n / df["count"].clip(lower=1)

    df["event_active"] = 0
    if events is not None and not events.empty:
        ev = events.copy()
        ev["start"] = pd.to_datetime(ev["start"], utc=True)
        ev["end"] = pd.to_datetime(ev["end"], utc=True)
        for _, e in ev.iterrows():
            m = (df.area_id == e.area_id) & (df.bucket + pd.Timedelta(hours=BUCKET_H) > e.start) & (df.bucket < e.end)
            df.loc[m, "event_active"] = 1

    df["crowd_max_z"] = 0.0
    if crowd is not None and not crowd.empty and "anomaly_score" in crowd:
        cr = crowd.copy()
        cr["ts"] = pd.to_datetime(cr["ts"], utc=True)
        cr = cr[cr.ts <= now]
        cr["bucket"] = _anchor(cr.ts, now)
        cz = cr.groupby(["area_id", "bucket"])["anomaly_score"].max().rename("cz")
        df = df.merge(cz, on=["area_id", "bucket"], how="left")
        df["crowd_max_z"] = df.cz.fillna(0).clip(lower=0)
        df = df.drop(columns="cz")

    df["news_tension"] = 0.0
    df["unrest_posts"] = 0
    df["crime_posts"] = 0
    if news is not None and not news.empty and "label" in news:
        nw = news.copy()
        nw["ts"] = pd.to_datetime(nw["ts"], utc=True)
        nw = nw[nw.ts <= now]
        nw["bucket"] = _anchor(nw.ts, now)
        agg = nw.groupby(["area_id", "bucket"]).agg(
            nt=("tension", "sum"), up=("label", lambda s: int((s == "unrest").sum())),
            cp=("label", lambda s: int((s == "crime_concern").sum()))).reset_index()
        df = df.merge(agg, on=["area_id", "bucket"], how="left")
        df["news_tension"] = df.nt.fillna(0.0)
        df["unrest_posts"] = df.up.fillna(0).astype(int)
        df["crime_posts"] = df.cp.fillna(0).astype(int)
        df = df.drop(columns=["nt", "up", "cp"])
    nbase = df.groupby(["area_id", "bucket_of_day"])["news_tension"].transform(
        lambda s: s.shift(1).rolling(14, min_periods=3).median())
    df["news_tension_ratio"] = df["news_tension"] / nbase.clip(lower=0.5)

    # target: area flagged by the (tuned) spike detector within the next HORIZON_H hours
    from app.detection.spikes import fire_matrix, hourly_counts
    areas = [a.id for a in city.AREAS]
    H = int((now - start) / pd.Timedelta(hours=1))
    fire = fire_matrix(hourly_counts(inc, start, H, areas))
    end = ((df.bucket + pd.Timedelta(hours=BUCKET_H) - start) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    ai = df.area_id.map({a: i for i, a in enumerate(areas)}).to_numpy()
    burn = 24 * (TUNED_BASELINE_DAYS() + 1)
    tgt = np.full(len(df), np.nan)
    for i, (e, a) in enumerate(zip(end, ai)):
        if e >= burn and e + HORIZON_H <= H:
            tgt[i] = float(fire[e + 1: e + HORIZON_H + 1, a].any())
    df["flagged_now"] = [bool(fire[max(0, e - BUCKET_H + 1): e + 1, a].any()) for e, a in zip(end, ai)]
    df["target"] = tgt
    return df.drop(columns=["theft_n", "dist_n"])


def TUNED_BASELINE_DAYS() -> int:  # noqa: N802
    from app.detection.spikes import TUNED
    return int(TUNED["baseline_days"])


def _repeat_entities(inc: pd.DataFrame, buckets: pd.DatetimeIndex) -> pd.Series:
    rows = []
    if "entities" not in inc:
        return pd.Series(dtype=float)
    ex = inc[["area_id", "ts", "entities"]].explode("entities").dropna(subset=["entities"])
    if ex.empty:
        return pd.Series(dtype=float)
    ex["eid"] = ex.entities.map(lambda e: e["id"] if isinstance(e, dict) else e)
    # venues are places, not actors; recurring venues aren't a signal
    ex = ex[~ex.eid.str.startswith("VEN")]
    for b in buckets:
        end = b + pd.Timedelta(hours=BUCKET_H)
        w = ex[(ex.ts > end - pd.Timedelta(hours=24)) & (ex.ts <= end)]
        if w.empty:
            continue
        c = w.groupby(["area_id", "eid"]).size()
        rep = (c >= 2).groupby(level=0).sum()
        for a, n in rep.items():
            rows.append((a, b, int(n)))
    if not rows:
        return pd.Series(dtype=float)
    s = pd.DataFrame(rows, columns=["area_id", "bucket", "n"]).set_index(["area_id", "bucket"])["n"]
    return s
