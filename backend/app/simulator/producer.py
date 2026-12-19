"""Publishes the simulated city to Kafka.

1. Backfills N days of history (so detectors and the model have a baseline).
2. Then streams live at real-time rates (--speed to accelerate), timestamped at real "now".

Run:  python -m app.simulator.producer --backfill-days 56 --tick 20
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from app.config import TOPIC_CROWD, TOPIC_EVENTS, TOPIC_INCIDENTS, TOPIC_NEWS, settings
from app.simulator.news import generate_news_hour
from app.simulator.scenarios import default_scenarios, generate_crowd, generate_history_full, generate_hour

log = logging.getLogger("simulator")


def ensure_topics() -> None:
    admin = AdminClient({"bootstrap.servers": settings.kafka})
    for _ in range(30):
        try:
            existing = admin.list_topics(timeout=5).topics
            new = [NewTopic(t, num_partitions=3, replication_factor=1) for t in (TOPIC_INCIDENTS, TOPIC_EVENTS, TOPIC_CROWD, TOPIC_NEWS) if t not in existing]
            for f in admin.create_topics(new).values() if new else []:
                f.result()
            return
        except Exception as e:  # noqa: BLE001
            log.info("waiting for kafka (%s)", e)
            time.sleep(3)
    raise RuntimeError("Kafka not reachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill-days", type=int, default=90)
    ap.add_argument("--tick", type=float, default=20.0, help="seconds between live emissions")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="live event-rate multiplier; 1 = realistic. >1 compresses time (demo) and will trigger spikes")
    ap.add_argument("--seed", type=int, default=None, help="fix to reproduce a run; default rotates which localities get the planted episodes")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    ensure_topics()
    p = Producer({"bootstrap.servers": settings.kafka, "linger.ms": 50})
    send = lambda topic, key, msg: p.produce(topic, key=key, value=json.dumps(msg, default=str))  # noqa: E731

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    if args.backfill_days:
        h = generate_history_full(args.backfill_days, now, args.seed)
        incidents, events, crowd, news = h["incidents"], h["events"], h["crowd"], h["news"]
        for e in events:
            send(TOPIC_EVENTS, e["id"], e)
        for i, inc in enumerate(incidents):
            send(TOPIC_INCIDENTS, inc["area_id"], inc)
            if i % 1000 == 0:
                p.poll(0)
        for o in crowd:
            send(TOPIC_CROWD, o["camera_id"], o)
        for i, n in enumerate(news):
            send(TOPIC_NEWS, n["area_id"], n)
            if i % 1000 == 0:
                p.poll(0)
        p.flush()
        log.info("backfilled %d incidents, %d events, %d crowd readings, %d posts", len(incidents), len(events), len(crowd), len(news))

    h_scen = h["scenarios"] if args.backfill_days else None
    rng = np.random.default_rng(None if args.seed is None else args.seed + 1)
    scen = [x for x in (h_scen or default_scenarios(now, rng)) if x.end > now]  # keep the same live episodes as the backfill
    for s in scen:
        if s.event:
            send(TOPIC_EVENTS, s.event["id"], s.event)
    # Live mode runs at REAL-TIME rates: each tick covers `tick` real seconds, so we keep each
    # incident/post of a simulated hour with probability tick/3600 * speed. (Emitting a whole
    # hour every tick would cram days of incidents into minutes and make every area "spike".)
    frac = min(1.0, args.tick / 3600 * args.speed)
    crowd_every = max(1, int(300 / args.tick))  # one crowd reading per camera every ~5 min
    n = 0
    while True:
        t = datetime.now(timezone.utc)
        batch = [i for i in generate_hour(t, rng, scen) if rng.random() < frac]
        posts = [x for x in generate_news_hour(t, rng, scen) if rng.random() < frac]
        for inc in batch:
            inc["ts"] = t.isoformat()
            send(TOPIC_INCIDENTS, inc["area_id"], inc)
        for x in posts:
            x["ts"] = t.isoformat()
            send(TOPIC_NEWS, x["area_id"], x)
        if n % crowd_every == 0:
            for o in generate_crowd(t, rng, scen):
                send(TOPIC_CROWD, o["camera_id"], o)
        p.flush()
        if batch or posts:
            log.info("live: %d incidents, %d posts", len(batch), len(posts))
        n += 1
        time.sleep(args.tick)


if __name__ == "__main__":
    main()
