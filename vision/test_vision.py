"""Offline tests for the crowd monitor's motion and anomaly logic (no YOLO weights needed).
    cd vision && pytest -q test_vision.py"""
import numpy as np

from crowd_monitor import EWStat, flow_metrics
from tune_monitor import replay


def frames(speed: float, n: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    img = (rng.random((360, 480)) * 255).astype(np.uint8)
    import cv2
    img = cv2.GaussianBlur(img, (0, 0), 3)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return [np.roll(img, int(round(i * speed)), axis=1) for i in range(n)]


def test_flow_speed_increases_with_motion():
    slow = flow_metrics(*frames(1.0))[0]
    fast = flow_metrics(*frames(5.0))[0]
    assert fast > 2 * slow > 0


def test_uniform_motion_has_low_direction_entropy():
    _, ent = flow_metrics(*frames(4.0))
    assert ent < 0.4


def test_ewstat_tracks_mean():
    s = EWStat(alpha=0.1)
    for x in [10.0] * 200:
        s.update(x)
    assert abs(s.mean - 10) < 1e-6 and s.z(10, 1.0) == 0


def test_replay_flags_surge_not_noise():
    rng = np.random.default_rng(1)
    t = np.arange(400) / 2.0
    count = rng.normal(30, 3, 400)
    count[300:330] += 40  # a sudden surge
    m = np.c_[t, count, rng.normal(1.0, 0.1, 400)]
    fl = replay(m, z=3.5, alpha=0.02, warmup=20)
    assert fl[300:330].mean() > 0.8
    assert fl[30:300].mean() < 0.02
