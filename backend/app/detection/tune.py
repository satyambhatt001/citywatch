"""Tune the spike, tension and crowd detectors against the simulator's planted ground truth.

For several simulated cities (different seeds) we replay history hour by hour, as the live
system would scan it, and score every configuration on:
  * episode recall  - share of planted episodes flagged at least once while active
  * delay           - hours from episode start to the first flag
  * false alarms    - flags per area per week outside any episode (+12 h grace after it ends)

  * coverage      - share of each episode's hours (after its first 6 h) during which the area is
                    flagged; an operator needs the flag to stay up while the problem lasts

Choice rule: highest mean of recall and coverage with false alarms <= 0.5 per area-week, then
shortest delay.
The scan is vectorised (hourly count matrix + cumulative sums) and reproduces detect_spikes()
exactly; tests/test_core.py checks that equivalence.

    python -m app.detection.tune
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd

from app import city
from app.detection.spikes import _TUNED_PATH, crowd_anomalies, pvalues
from app.detection.spikes import hourly_counts as _hc
from app.simulator.scenarios import generate_history_full

AREAS = [a.id for a in city.AREAS]
MAX_FA = 0.5  # false alarms per area-week we are willing to accept


def hourly_counts(df, start, hours):
    return _hc(df, start, hours, AREAS)


def truth(scenarios, start: pd.Timestamp, hours: int, lead: int = 0):
    """active[t, area] and the episode list (area index, start hour, end hour)."""
    act = np.zeros((hours + 1, len(AREAS)), bool)
    eps = []
    for s in scenarios:
        a = AREAS.index(s.area_id)
        h0 = int((pd.Timestamp(s.start) - start) / pd.Timedelta(hours=1)) - lead
        h1 = int((pd.Timestamp(s.end) - start) / pd.Timedelta(hours=1))
        if h1 <= 0 or h0 >= hours:
            continue
        act[max(0, h0):min(hours, h1) + 1, a] = True
        eps.append((a, h0, min(h1, hours)))
    return act, eps


def evaluate(fire: np.ndarray, act: np.ndarray, eps: list, t0: int) -> dict:
    grace = np.zeros_like(act)
    for a, h0, h1 in eps:
        grace[max(0, h0):min(len(act), h1 + 13), a] = True
    fire = fire.copy()
    fire[:t0] = False
    fa = (fire & ~grace).sum()
    weeks = (len(act) - t0) / (24 * 7) * len(AREAS)
    hit, delays, cov = 0, [], []
    scored = [(a, h0, h1) for a, h0, h1 in eps if h0 >= t0]
    for a, h0, h1 in scored:
        f = np.where(fire[h0:h1 + 1, a])[0]
        if len(f):
            hit += 1
            delays.append(int(f[0]))
        if h1 - h0 > 6:
            cov.append(float(fire[h0 + 6:h1 + 1, a].mean()))  # share of the episode (after 6 h) spent flagged
    return {"episodes": len(scored), "recall": hit / max(1, len(scored)), "delay_h": float(np.median(delays)) if delays else None,
            "coverage": float(np.mean(cov)) if cov else 0.0, "false_alarms_per_area_week": fa / weeks}


def main() -> None:
    from app.nlp.classifier import NewsClassifier

    seeds = [1, 2, 3, 4]
    days = 56
    grid = {"windows": [[6], [12], [24], [6, 24], [6, 12, 24]], "baseline_days": [7, 14, 21],
            "p_threshold": [1e-2, 5e-3, 1e-3, 1e-4], "min_count": [3, 4, 6]}
    clf = NewsClassifier(model_dir="/tmp/tune_models")
    cities = []
    for sd in seeds:
        h = generate_history_full(days, pd.Timestamp("2026-06-01T00:00Z").to_pydatetime(), seed=sd)
        start = pd.Timestamp(h["now"]) - pd.Timedelta(days=days)
        H = days * 24
        inc = pd.DataFrame(h["incidents"])
        news = pd.DataFrame(h["news"])
        news["label"] = [r["label"] for r in clf.predict(news.text.tolist())]
        sig = news[news.label.isin(["unrest", "crime_concern"])]
        cities.append({"start": start, "H": H, "m": hourly_counts(inc, start, H), "news_m": hourly_counts(sig, start, H),
                       "scen": h["scenarios"], "crowd": pd.DataFrame(h["crowd"])})
        print(f"seed {sd}: {len(inc)} incidents, {len(news)} posts, {len(h['scenarios'])} episodes")

    # ---- incident spike detector ----
    cache: dict = {}
    results = []
    for wins, bd, pt, mc in itertools.product(*grid.values()):
        agg = []
        for ci, c in enumerate(cities):
            act, eps = truth(c["scen"], c["start"], c["H"])
            fire = np.zeros_like(act)
            for w in wins:
                key = (ci, w, bd)
                if key not in cache:
                    cache[key] = pvalues(c["m"], w, bd)
                p, obs = cache[key]
                fire |= (p < pt) & (obs >= mc)
            agg.append(evaluate(fire, act, eps, t0=24 * (bd + 2)))
        r = {"windows": wins, "baseline_days": bd, "p_threshold": pt, "min_count": mc,
             "recall": float(np.mean([a["recall"] for a in agg])),
             "delay_h": float(np.nanmean([a["delay_h"] if a["delay_h"] is not None else np.nan for a in agg])),
             "coverage": float(np.mean([a["coverage"] for a in agg])),
             "false_alarms_per_area_week": float(np.mean([a["false_alarms_per_area_week"] for a in agg]))}
        r["score"] = (r["recall"] + r["coverage"]) / 2
        results.append(r)
    if os.getenv("SHOW_TABLE"):
        for r in sorted(results, key=lambda r: (-r["score"]))[:200]:
            if r["false_alarms_per_area_week"] <= 1.0:
                print("CFG", r["windows"], r["baseline_days"], r["p_threshold"], r["min_count"], round(r["recall"], 3), round(r["coverage"], 3),
                      round(r["delay_h"], 1), round(r["false_alarms_per_area_week"], 2))
    ok = [r for r in results if r["false_alarms_per_area_week"] <= MAX_FA]
    best = sorted(ok, key=lambda r: (-round(r["score"], 3), r["delay_h"], r["false_alarms_per_area_week"]))[0]
    default = next(r for r in results if r["windows"] == [6, 24] and r["baseline_days"] == 14 and r["p_threshold"] == 5e-3 and r["min_count"] == 4)

    # ---- tension detector (same test on unrest + crime-concern posts): lead time over incidents ----
    leads, trec = [], []
    for c in cities:
        act, eps = truth(c["scen"], c["start"], c["H"])
        fi = np.zeros_like(act)
        fn = np.zeros_like(act)
        for w in best["windows"]:
            p, obs = pvalues(c["m"], w, best["baseline_days"])
            fi |= (p < best["p_threshold"]) & (obs >= best["min_count"])
        for w in (6, 12):
            p, obs = pvalues(c["news_m"], w, best["baseline_days"])
            fn |= (p < best["p_threshold"]) & (obs >= 3)
        t0 = 24 * (best["baseline_days"] + 2)
        for a, h0, h1 in eps:
            if h0 < t0:
                continue
            lo = max(0, h0 - 12)
            n_hit = np.where(fn[lo:h1 + 1, a])[0]
            i_hit = np.where(fi[h0:h1 + 1, a])[0]
            trec.append(len(n_hit) > 0)
            if len(n_hit) and len(i_hit):
                leads.append(int(i_hit[0] + h0) - int(n_hit[0] + lo))
    tension = {"episode_recall": round(float(np.mean(trec)), 3),
               "median_lead_over_incident_detector_h": float(np.median(leads)) if leads else None}

    # ---- crowd detector z threshold ----
    crowd_rows = []
    for z in [2.0, 2.5, 3.0, 3.5, 4.0]:
        tp = fp = fn_ = 0
        for c in cities:
            cr = crowd_anomalies(c["crowd"], z_threshold=z)
            ev_cells = [(tuple(s.event["cell"]), pd.Timestamp(s.start), pd.Timestamp(s.end)) for s in c["scen"] if s.event]
            cam_cell = {k: v for k, v in city.CAMERAS.items()}
            y = np.zeros(len(cr), bool)
            for cell, s0, s1 in ev_cells:
                cams = [k for k, v in cam_cell.items() if v == cell]
                y |= (cr.camera_id.isin(cams) & (cr.ts >= s0) & (cr.ts < s1)).to_numpy()
            pred = cr.is_anomaly.to_numpy()
            scored = (cr.ts > cr.ts.min() + pd.Timedelta(days=3)).to_numpy()
            tp += int((pred & y & scored).sum()); fp += int((pred & ~y & scored).sum()); fn_ += int((~pred & y & scored).sum())
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn_)
        crowd_rows.append({"z": z, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3)})
    crowd_best = max(crowd_rows, key=lambda r: r["f1"])

    out = {
        "params": {"windows": best["windows"], "baseline_days": best["baseline_days"], "p_threshold": best["p_threshold"],
                   "min_count": best["min_count"], "crowd_z": crowd_best["z"]},
        "incident_detector": {"tuned": best, "previous_default": default, "configs_tried": len(results)},
        "tension_detector": tension,
        "crowd_detector": {"tuned": crowd_best, "sweep": crowd_rows},
        "evaluation": f"{len(seeds)} simulated cities x {days} days, hourly replay; max {MAX_FA} false alarms per area-week",
    }
    with open(_TUNED_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    os.makedirs("/tmp/tune_models", exist_ok=True)
    main()
