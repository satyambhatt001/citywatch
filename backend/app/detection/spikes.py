"""Crime spike detection.

For every area (and every cell) compare the incident count in the recent window with a
*seasonal* baseline: the same clock-hours on each of the previous N days. Under a Poisson
model with that baseline rate, the tail probability P(X >= observed) tells us how surprising
the window is. We also break the excess down by incident type so the investigator can say
*what* is spiking, not just *that* something is.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import poisson

# Defaults chosen by app/detection/tune.py against the simulator's planted ground truth.
_TUNED_PATH = os.path.join(os.path.dirname(__file__), "tuned.json")
TUNED = {"windows": [6, 24], "baseline_days": 14, "p_threshold": 0.005, "min_count": 4, "crowd_z": 3.0}
if os.path.exists(_TUNED_PATH):
    with open(_TUNED_PATH) as _f:
        TUNED.update(json.load(_f)["params"])


def detect_spikes(
    incidents: pd.DataFrame,
    now: datetime,
    window_hours: int = 6,
    baseline_days: int = 14,
    level: str = "area_id",
    p_threshold: float = 0.005,
    min_count: int = 4,
) -> list[dict]:
    """Return one dict per unit (area or cell) whose recent count is anomalously high.

    `incidents` needs columns: ts (tz-aware datetime), type, area_id, cell_id.
    """
    if incidents.empty:
        return []
    df = incidents[["ts", "type", level]].copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    win_start = now - timedelta(hours=window_hours)

    recent = df[(df.ts > win_start) & (df.ts <= now)]
    # baseline: same window shifted back by 1..baseline_days days
    base_parts = []
    for d in range(1, baseline_days + 1):
        s, e = win_start - timedelta(days=d), now - timedelta(days=d)
        part = df[(df.ts > s) & (df.ts <= e)]
        base_parts.append(part.assign(day=d))
    base = pd.concat(base_parts) if base_parts else df.iloc[0:0]
    days_with_data = max(1, base["day"].nunique() if not base.empty else 1)  # used for per-type means

    obs = recent.groupby(level).size()
    # robust expected count: median over baseline days (zero-filled), so earlier spike days
    # (including an ongoing multi-day spike) don't inflate what counts as "normal"
    daily = base.groupby([level, "day"]).size().unstack(fill_value=0).reindex(columns=range(1, baseline_days + 1), fill_value=0)
    exp = daily.median(axis=1)
    obs_t = recent.groupby([level, "type"]).size()
    exp_t = base.groupby([level, "type"]).size() / days_with_data

    out = []
    for unit, o in obs.items():
        e = float(exp.get(unit, 0.0))
        lam = max(e, 0.25)  # floor so empty baselines don't make everything infinite
        p = float(poisson.sf(o - 1, lam))
        if o >= min_count and p < p_threshold:
            drivers = []
            for t in obs_t.loc[unit].index:
                ot = int(obs_t.loc[(unit, t)])
                et = float(exp_t.get((unit, t), 0.0))
                if ot - et >= 1:
                    drivers.append({"type": t, "observed": ot, "expected": round(et, 2), "excess": round(ot - et, 2)})
            drivers.sort(key=lambda d: -d["excess"])
            out.append({
                "kind": "incident_spike",
                "level": "area" if level == "area_id" else "cell",
                "unit": unit,
                "window_start": win_start,
                "window_end": now,
                "observed": int(o),
                "expected": round(e, 2),
                "ratio": round(o / lam, 2),
                "p_value": p,
                "severity": round(float(min(10.0, -np.log10(max(p, 1e-10)))), 2),
                "drivers": drivers[:4],
            })
    out.sort(key=lambda r: r["p_value"])
    return out


def crowd_anomalies(crowd: pd.DataFrame, z_threshold: float = 3.0, baseline_hours: int = 72) -> pd.DataFrame:
    """Flag crowd observations whose person count or motion is far above that camera's usual
    level *for that hour of day*. Works on simulated metrics or on output of the vision module.
    Returns crowd rows with z-scores and an is_anomaly flag."""
    if crowd.empty:
        return crowd.assign(count_z=[], flow_z=[], is_anomaly=[])
    df = crowd.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["hour"] = df.ts.dt.hour
    df = df.sort_values("ts")
    latest = df.ts.max()
    hist = df[df.ts < latest - pd.Timedelta(hours=baseline_hours // 6)]
    stats = hist.groupby(["camera_id", "hour"]).agg(
        c_mu=("person_count", "mean"), c_sd=("person_count", "std"),
        f_mu=("flow_mag", "mean"), f_sd=("flow_mag", "std"),
    ).reset_index()
    df = df.merge(stats, on=["camera_id", "hour"], how="left")
    df["count_z"] = (df.person_count - df.c_mu) / df.c_sd.clip(lower=3)
    df["flow_z"] = (df.flow_mag - df.f_mu) / df.f_sd.clip(lower=0.1)
    df[["count_z", "flow_z"]] = df[["count_z", "flow_z"]].fillna(0)
    df["anomaly_score"] = df[["count_z", "flow_z"]].max(axis=1)
    df["is_anomaly"] = df.anomaly_score >= z_threshold
    return df.drop(columns=["c_mu", "c_sd", "f_mu", "f_sd"])


# ---------------------------------------------------------------------------------------------
# Vectorised replay of detect_spikes() over every hour of a history (used for model targets and
# detector tuning). counts[h, area] = incidents in hour h; window ending at hour t = bins t-w..t-1.

def hourly_counts(df: pd.DataFrame, start: pd.Timestamp, hours: int, areas: list[str]) -> np.ndarray:
    ts = pd.to_datetime(df.ts, utc=True)
    h = ((ts - start) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    a = df.area_id.map({x: i for i, x in enumerate(areas)}).to_numpy()
    m = np.zeros((hours, len(areas)), dtype=np.int32)
    ok = (h >= 0) & (h < hours)
    np.add.at(m, (h[ok], a[ok]), 1)
    return m


def pvalues(m: np.ndarray, window: int, baseline_days: int) -> tuple[np.ndarray, np.ndarray]:
    """p[t, area] and observed count for the window ending at hour t (t = 0..T)."""
    cs = np.vstack([np.zeros((1, m.shape[1])), np.cumsum(m, axis=0)])
    T = m.shape[0]
    t = np.arange(T + 1)

    def win(end):
        ok = (end - window >= 0)[:, None]
        return np.where(ok, cs[np.clip(end, 0, T)] - cs[np.clip(end - window, 0, T)], np.nan)

    obs = win(t)
    base = np.stack([win(t - 24 * d) for d in range(1, baseline_days + 1)])
    med = np.median(base, axis=0)
    with np.errstate(invalid="ignore"):
        p = poisson.sf(obs - 1, np.maximum(med, 0.25))
    p[np.isnan(med) | np.isnan(obs)] = 1.0
    return p, obs


def fire_matrix(m: np.ndarray, params: dict | None = None) -> np.ndarray:
    """fire[t, area]: would the area-level detector (with tuned params) flag at hour t?"""
    q = {**TUNED, **(params or {})}
    fire = np.zeros((m.shape[0] + 1, m.shape[1]), bool)
    for w in q["windows"]:
        p, obs = pvalues(m, w, q["baseline_days"])
        fire |= (p < q["p_threshold"]) & (obs >= q["min_count"])
    fire[: 24 * (q["baseline_days"] + 1)] = False  # no verdicts before a full baseline exists
    return fire
