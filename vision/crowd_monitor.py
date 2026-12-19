"""Crowd anomaly detection on CCTV-style video with YOLOv8 + OpenCV.

Per sampled frame:
  * person_count  - YOLOv8 'person' detections
  * density       - share of the frame covered by person boxes
  * flow_mag      - mean optical-flow magnitude (Farneback) over moving pixels: how fast people move
  * flow_entropy  - entropy of flow directions in [0,1]: low = everyone moving the same way (march,
                    queue), high = chaotic. A sudden jump in speed AND entropy is the classic
                    signature of a crowd scattering.

Anomaly: each metric is compared with its own exponentially weighted baseline for this camera;
a z-score >= threshold on count or speed (after warm-up) flags the frame.

Usage
  python crowd_monitor.py --video sample.mp4 --camera CAM-M               # print JSON lines
  python crowd_monitor.py --video sample.mp4 --camera CAM-M --kafka localhost:9094
  python crowd_monitor.py --video 0 --camera CAM-L --show                  # webcam, live window
  python crowd_monitor.py --video sample.mp4 --camera CAM-M --out annotated.mp4
  python crowd_monitor.py --model runs/crowd/yolov8s-crowdhuman/weights/best.pt ...   # fine-tuned weights

Anomaly settings default to monitor_tuned.json (written by tune_monitor.py) when present.

Any public pedestrian video works (e.g. a street-crossing clip). Cameras are mapped to city
cells in CAMERAS below, matching backend/app/city.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

# camera -> (area_id, cell_id, lat, lon); keep in sync with backend/app/city.py
CAMERAS = {
    "CAM-A": ("A", "r1c1", 18.630, 73.750),  # Punawale
    "CAM-B": ("B", "r0c2", 18.650, 73.770),  # Akurdi station
    "CAM-C": ("C", "r1c3", 18.630, 73.790),  # Chinchwad station
    "CAM-D": ("D", "r1c4", 18.630, 73.810),  # Pimpri chowk
    "CAM-E": ("E", "r1c6", 18.630, 73.850),  # Bhosari MIDC
    "CAM-F": ("F", "r3c1", 18.590, 73.750),  # Hinjewadi Phase 1
    "CAM-G": ("G", "r3c4", 18.590, 73.810),  # Pimple Saudagar
    "CAM-H": ("H", "r5c4", 18.550, 73.810),  # Aundh
    "CAM-I": ("I", "r5c8", 18.550, 73.890),  # Yerwada
    "CAM-J": ("J", "r7c4", 18.510, 73.810),  # Kothrud depot
    "CAM-K": ("K", "r6c6", 18.530, 73.850),  # Shivajinagar
    "CAM-L": ("L", "r7c6", 18.510, 73.850),  # Laxmi Road
    "CAM-M": ("M", "r6c7", 18.530, 73.870),  # Pune Station
    "CAM-N": ("N", "r7c8", 18.510, 73.890),  # MG Road, Camp
}


@dataclass
class EWStat:
    """Exponentially weighted mean/variance: an adaptive 'normal' for one metric."""
    alpha: float = 0.02
    mean: float | None = None
    var: float = 0.0
    n: int = 0

    def z(self, x: float, min_sd: float) -> float:
        if self.mean is None:
            return 0.0
        return (x - self.mean) / max(math.sqrt(self.var), min_sd)

    def update(self, x: float) -> None:
        self.n += 1
        if self.mean is None:
            self.mean = x
            return
        d = x - self.mean
        self.mean += self.alpha * d
        self.var = (1 - self.alpha) * (self.var + self.alpha * d * d)


@dataclass
class CrowdState:
    count: EWStat = field(default_factory=EWStat)
    flow: EWStat = field(default_factory=EWStat)
    prev_gray: np.ndarray | None = None


def flow_metrics(prev: np.ndarray, gray: np.ndarray) -> tuple[float, float]:
    f = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    moving = mag > 0.5
    if moving.sum() < 50:
        return 0.0, 0.0
    m = float(mag[moving].mean())
    hist, _ = np.histogram(ang[moving], bins=12, range=(0, 2 * np.pi))
    p = hist / hist.sum()
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(12))
    return m, ent


def tuned_defaults() -> dict:
    """Anomaly settings from tune_monitor.py if it has been run, else sensible defaults."""
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor_tuned.json")
    d = {"z": 3.5, "alpha": 0.02, "warmup": 20}
    if os.path.exists(p):
        with open(p) as f:
            d.update(json.load(f)["params"])
    return d


def main() -> None:
    td = tuned_defaults()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path/URL to video, or webcam index like 0")
    ap.add_argument("--camera", default="CAM-L", choices=list(CAMERAS))
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--fps", type=float, default=2.0, help="frames analysed per second of video")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--z", type=float, default=td["z"], help="z-score threshold for an anomaly")
    ap.add_argument("--alpha", type=float, default=td["alpha"], help="EWMA adaptation rate of the baseline")
    ap.add_argument("--warmup", type=int, default=td["warmup"], help="frames before anomalies can fire")
    ap.add_argument("--kafka", default=None, help="bootstrap servers; omit to print JSON lines")
    ap.add_argument("--publish-every", type=float, default=5.0, help="seconds of video per published reading")
    ap.add_argument("--out", default=None, help="write annotated video here")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO  # imported late so --help works without torch

    model = YOLO(args.model)
    src = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open video {args.video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(vfps / args.fps)))
    area_id, cell_id, lat, lon = CAMERAS[args.camera]

    producer = None
    if args.kafka:
        from confluent_kafka import Producer
        producer = Producer({"bootstrap.servers": args.kafka})

    writer = None
    st = CrowdState(count=EWStat(alpha=args.alpha), flow=EWStat(alpha=args.alpha))
    window: list[dict] = []
    last_pub = 0.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        t_video = idx / vfps
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w * 360 // h, 360)) if h > 360 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        res = model.predict(frame, classes=[0], conf=args.conf, verbose=False, max_det=1000)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        count = len(boxes)
        cover = float(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).sum() / (w * h)) if count else 0.0
        fm, fe = flow_metrics(st.prev_gray, gray) if st.prev_gray is not None else (0.0, 0.0)
        st.prev_gray = gray

        cz, fz = st.count.z(count, min_sd=2.0), st.flow.z(fm, min_sd=0.3)
        warm = st.count.n >= args.warmup
        score = max(cz, fz) if warm else 0.0
        anomaly = warm and score >= args.z
        reason = ("crowd surge" if cz >= fz else "sudden movement / dispersal") if anomaly else ""
        # don't let an ongoing anomaly redefine normal
        if not anomaly:
            st.count.update(count)
            st.flow.update(fm)

        rec = {"t_video": round(t_video, 2), "person_count": count, "density": round(cover, 4),
               "flow_mag": round(fm, 3), "flow_entropy": round(fe, 3), "count_z": round(cz, 2),
               "flow_z": round(fz, 2), "is_anomaly": anomaly, "reason": reason}
        window.append(rec)

        if t_video - last_pub >= args.publish_every:
            peak = max(window, key=lambda r: r["person_count"])
            msg = {
                "ts": datetime.now(timezone.utc).isoformat(), "camera_id": args.camera, "area_id": area_id,
                "cell_id": cell_id, "lat": lat, "lon": lon, "person_count": peak["person_count"],
                "density": peak["density"], "flow_mag": max(r["flow_mag"] for r in window),
                "flow_entropy": round(float(np.mean([r["flow_entropy"] for r in window])), 3), "source": "vision",
                "anomaly": any(r["is_anomaly"] for r in window),
                "reason": next((r["reason"] for r in window if r["is_anomaly"]), ""),
            }
            if producer:
                producer.produce("city.crowd", key=args.camera, value=json.dumps(msg))
                producer.poll(0)
            print(json.dumps(msg), flush=True)
            window, last_pub = [], t_video

        if args.out or args.show:
            vis = frame.copy()
            for x1, y1, x2, y2 in boxes.astype(int):
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255) if anomaly else (0, 200, 0), 2)
            label = f"{args.camera}  people {count}  speed {fm:.2f}  z {score:.1f}"
            cv2.rectangle(vis, (0, 0), (w, 36), (0, 0, 0), -1)
            cv2.putText(vis, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if anomaly:
                cv2.putText(vis, f"ANOMALY: {reason}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            if args.out:
                if writer is None:
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                writer.write(vis)
            if args.show:
                cv2.imshow("crowd monitor", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if isinstance(src, int):
            time.sleep(0)  # live source: no throttling needed, the camera sets the pace
    cap.release()
    if writer:
        writer.release()
    if producer:
        producer.flush()


if __name__ == "__main__":
    main()
