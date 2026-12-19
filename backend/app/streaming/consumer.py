"""Kafka consumer: fans each message out to PostGIS (facts) and Neo4j (relationships).
News/social posts are classified (label, tension) on the way in.

Run:  python -m app.streaming.consumer
"""
from __future__ import annotations

import json
import logging
import time

from confluent_kafka import Consumer, KafkaException

from app import db
from app.config import TOPIC_CROWD, TOPIC_EVENTS, TOPIC_INCIDENTS, TOPIC_NEWS, settings
from app.graph import store

log = logging.getLogger("consumer")
_clf = None


def classifier():
    """Shared classifier; reloaded when POST /admin/train-nlp writes a new model file."""
    global _clf
    import os
    path = os.path.join(settings.model_dir, "news_tfidf.joblib")
    if _clf is not None and os.path.exists(path) and os.path.getmtime(path) > _clf.loaded_mtime:
        log.info("news model updated on disk: reloading")
        _clf = None
    if _clf is None:
        from app.nlp.classifier import NewsClassifier
        _clf = NewsClassifier()
        log.info("news classifier backend: %s", _clf.backend)
    return _clf


def handle(topic: str, msg: dict) -> None:
    if topic == TOPIC_INCIDENTS:
        db.insert_incident(msg)
        store.upsert_incident(msg)
    elif topic == TOPIC_EVENTS:
        db.insert_event(msg)
        store.upsert_event(msg)
    elif topic == TOPIC_CROWD:
        db.insert_crowd(msg)
    elif topic == TOPIC_NEWS:
        db.insert_news(msg, classifier().predict([msg["text"]])[0])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for attempt in range(30):  # wait for Postgres / Neo4j to come up
        try:
            db.seed_areas()
            store.init_schema()
            break
        except Exception as e:  # noqa: BLE001
            log.info("waiting for databases (%s)", e.__class__.__name__)
            time.sleep(3)
    c = Consumer({
        "bootstrap.servers": settings.kafka,
        "group.id": "city-intel-ingest",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
    })
    c.subscribe([TOPIC_INCIDENTS, TOPIC_EVENTS, TOPIC_CROWD, TOPIC_NEWS])
    n = 0
    try:
        while True:
            m = c.poll(1.0)
            if m is None:
                continue
            if m.error():
                if m.error().retriable() or "UNKNOWN_TOPIC" in str(m.error()):
                    continue
                raise KafkaException(m.error())
            try:
                handle(m.topic(), json.loads(m.value()))
            except Exception:  # noqa: BLE001 - keep consuming; one bad record shouldn't stop ingestion
                log.exception("failed to ingest message from %s", m.topic())
            n += 1
            if n % 500 == 0:
                log.info("ingested %d messages", n)
    finally:
        c.close()


if __name__ == "__main__":
    main()
