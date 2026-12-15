"""Tune the crowd monitor's anomaly settings on your own labelled footage.

Detection (YOLO) is the slow part, so it runs once per video and caches per-frame metrics. The
anomaly settings (z threshold, EWMA alpha, warm-up) are then swept over the cache in seconds.

Label file (CSV), one row per abnormal interval, in seconds of video:
    video,start_s,end_s
    street1.mp4,62,80
    station.mp4,130,155

    python tune_monitor.py --videos street1.mp4 station.mp4 --labels anomalies.csv --model yolov8s.pt

Scoring is event-based, which matches how operators experience alerts:
  * recall       - share of labelled intervals with at least one flagged frame inside (+-2 s)
  * false alarms - flagged frames outside every interval, per 10 minutes of footage
  * delay        - seconds from interval start to first flag
The best setting maximises recall with <= 1 false alarm per 10 minutes. It is written to
monitor_tuned.json, which crowd_monitor.py reads automatically.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os

import cv2
import numpy as np

from crowd_monitor import EWStat, flow_metrics

TUNED_PATH = os.path.join(os.path.dirname(__file__), "monitor_tuned.json")


def extract(path: str, model, fps: float, conf: float) -> np.ndarray:
    """Rows of (t_seconds, person_count, flow_mag) for frames sampled at `fps`."""
    cache = path + f".metrics_{fps}_{conf}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(vfps / fps)))
    rows, prev, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w * 360 // h, 360)) if h > 360 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        res = model.predict(frame, classes=[0], conf=conf, verbose=False, max_det=1000)[0]
        n = 0 if res.boxes is None else len(res.boxes)
        fm, _ = flow_metrics(prev, gray) if prev is not None else (0.0, 0.0)
        prev = gray
        rows.append((i / vfps, n, fm))
    arr = np.array(rows, dtype=float)
    np.save(cache, arr)
    return arr


def replay(m: np.ndarray, z: float, alpha: float, warmup: int) -> np.ndarray:
    """Same logic as crowd_monitor.main(), on cached metrics."""
    c, f = EWStat(alpha=alpha), EWStat(alpha=alpha)
    flags = np.zeros(len(m), bool)
    for k, (_, n, fm) in enumerate(m):
        score = max(c.z(n, 2.0), f.z(fm, 0.3)) if c.n >= warmup else 0.0
        flags[k] = score >= z
        if not flags[k]:
            c.update(n)
            f.update(fm)
    return flags


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-fa", type=float, default=1.0, help="false alarms per 10 min allowed")
    a = ap.parse_args()

    labels: dict[str, list[tuple[float, float]]] = {}
    with open(a.labels) as f:
        for r in csv.DictReader(f):
            labels.setdefault(os.path.basename(r["video"]), []).append((float(r["start_s"]), float(r["end_s"])))
    model = YOLO(a.model)
    data = {v: extract(v, model, a.fps, a.conf) for v in a.videos}

    results = []
    for z, alpha, warm in itertools.product([2.0, 2.5, 3.0, 3.5, 4.0, 5.0], [0.005, 0.01, 0.02, 0.05], [10, 20, 40]):
        hits = total = fa = 0
        minutes = 0.0
        delays = []
        for v, m in data.items():
            ivs = labels.get(os.path.basename(v), [])
            fl = replay(m, z, alpha, warm)
            t = m[:, 0]
            minutes += (t[-1] - t[0]) / 60 if len(t) else 0
            inside = np.zeros(len(t), bool)
            for s, e in ivs:
                win = (t >= s - 2) & (t <= e + 2)
                inside |= win
                total += 1
                if (fl & win).any():
                    hits += 1
                    delays.append(float(t[np.argmax(fl & win)] - s))
            fa += int((fl & ~inside).sum())
        results.append({"z": z, "alpha": alpha, "warmup": warm, "recall": hits / max(1, total),
                        "false_alarms_per_10min": fa / max(1e-9, minutes) * 10,
                        "median_delay_s": float(np.median(delays)) if delays else None})
    ok = [r for r in results if r["false_alarms_per_10min"] <= a.max_fa] or results
    best = sorted(ok, key=lambda r: (-r["recall"], r["false_alarms_per_10min"], r["median_delay_s"] or 1e9))[0]
    with open(TUNED_PATH, "w") as f:
        json.dump({"params": {"z": best["z"], "alpha": best["alpha"], "warmup": best["warmup"]}, "best": best,
                   "model": a.model, "videos": a.videos}, f, indent=2)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
