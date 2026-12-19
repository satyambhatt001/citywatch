"""Real-news ingest service: RSS -> locality -> Kafka (city.news, real=True).

    python -m app.news.ingest

Each poll fetches every feed, keeps items from the last NEWS_MAX_AGE_H hours (default 72) that
it hasn't seen, maps each to a locality (or none, for city-wide stories), and publishes them.
The consumer classifies them like any post. Feed health is written to the news_feeds table, so
the dashboard can show which feeds are working.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import httpx
from confluent_kafka import Producer

from app import db
from app.config import TOPIC_NEWS, settings
from app.news.feeds import feed_urls, fetch
from app.news.geo import locate

log = logging.getLogger("news")


def to_message(item: dict) -> dict:
    area, phrase = locate(f"{item['title']} {item['summary']}")
    return {
        "id": item["id"], "ts": item["published"].isoformat(), "source": "news", "area_id": area,
        "text": item["title"], "summary": item["summary"], "link": item["link"], "outlet": item["outlet"],
        "matched": phrase, "real": True,
    }


def record_feed(url: str, ok: bool, n: int, err: str | None) -> None:
    try:
        db.execute(
            """INSERT INTO news_feeds (url, ok, items, last_error, checked_at, last_ok_at)
               VALUES (%(u)s, %(ok)s, %(n)s, %(e)s, now(), CASE WHEN %(ok)s THEN now() END)
               ON CONFLICT (url) DO UPDATE SET ok = EXCLUDED.ok, items = EXCLUDED.items, last_error = EXCLUDED.last_error,
                 checked_at = now(), last_ok_at = COALESCE(EXCLUDED.last_ok_at, news_feeds.last_ok_at)""",
            {"u": url, "ok": ok, "n": n, "e": err},
        )
    except Exception:  # noqa: BLE001
        log.warning("could not record feed status", exc_info=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    poll = int(os.getenv("NEWS_POLL_S", "600"))
    max_age = timedelta(hours=int(os.getenv("NEWS_MAX_AGE_H", "72")))
    p = Producer({"bootstrap.servers": settings.kafka})
    seen: set[str] = set()
    with httpx.Client() as client:
        while True:
            cutoff = datetime.now(timezone.utc) - max_age
            total = mapped = 0
            for url in feed_urls():
                try:
                    items = fetch(url, client)
                    record_feed(url, True, len(items), None)
                except Exception as e:  # noqa: BLE001 - one bad feed must not stop the others
                    log.warning("feed failed: %s (%s)", url, e)
                    record_feed(url, False, 0, str(e)[:300])
                    continue
                for it in items:
                    if it["id"] in seen or it["published"] < cutoff:
                        continue
                    seen.add(it["id"])
                    msg = to_message(it)
                    p.produce(TOPIC_NEWS, key=msg["area_id"] or "city", value=json.dumps(msg))
                    total += 1
                    mapped += msg["area_id"] is not None
            p.flush()
            log.info("poll: %d new headlines, %d mapped to a locality", total, mapped)
            time.sleep(poll)


if __name__ == "__main__":
    main()
