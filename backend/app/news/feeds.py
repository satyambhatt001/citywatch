"""Fetch real Pune news from public RSS feeds.

Only headlines, a short summary (<= 280 chars) and the link are kept; articles are never
scraped, and the dashboard links out to the publisher. Feeds are polled every NEWS_POLL_S
seconds (default 10 min) with an identifying User-Agent. Edit the list with NEWS_FEEDS
(comma-separated URLs).
"""
from __future__ import annotations

import hashlib
import html
import os
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import feedparser
import httpx

DEFAULT_FEEDS = [
    "https://www.hindustantimes.com/feeds/rss/cities/pune-news/rssfeed.xml",
    "https://indianexpress.com/section/cities/pune/feed/",
    "https://timesofindia.indiatimes.com/rssfeeds/-2128821991.cms",
    "https://www.punekarnews.in/feed/",
    "https://news.google.com/rss/search?q=Pune+OR+Pimpri+OR+Chinchwad+OR+Hinjewadi&hl=en-IN&gl=IN&ceid=IN:en",
]
UA = "CitywatchResearchBot/0.1 (student portfolio project; polls RSS every 10 min)"


def feed_urls() -> list[str]:
    env = os.getenv("NEWS_FEEDS", "").strip()
    return [u.strip() for u in env.split(",") if u.strip()] if env else DEFAULT_FEEDS


def _clean(s: str, n: int) -> str:
    s = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + "…"


def _when(e) -> datetime:
    for key in ("published_parsed", "updated_parsed"):
        v = e.get(key)
        if v:
            return datetime(*v[:6], tzinfo=timezone.utc)
    for key in ("published", "updated"):
        try:
            return parsedate_to_datetime(e[key]).astimezone(timezone.utc)
        except Exception:  # noqa: BLE001
            pass
    return datetime.now(timezone.utc)


def parse(content: bytes, url: str) -> list[dict]:
    d = feedparser.parse(content)
    outlet = _clean(d.feed.get("title", ""), 60) or urlparse(url).netloc.replace("www.", "")
    items = []
    for e in d.entries:
        title = _clean(e.get("title", ""), 220)
        if not title:
            continue
        src = e.get("source", {}).get("title") if isinstance(e.get("source"), dict) else None
        if src and title.endswith(f" - {src}"):  # Google News appends " - Outlet"
            title = title[: -len(src) - 3]
        link = e.get("link", "")
        items.append({
            "id": "RN-" + hashlib.sha1((link or title).encode()).hexdigest()[:16],
            "title": title,
            "summary": _clean(e.get("summary", ""), 280),
            "link": link,
            "outlet": src or outlet,
            "published": _when(e),
        })
    return items


def fetch(url: str, client: httpx.Client) -> list[dict]:
    r = client.get(url, headers={"User-Agent": UA, "Accept": "application/rss+xml, application/xml, text/xml, */*"},
                   timeout=20, follow_redirects=True)
    r.raise_for_status()
    return parse(r.content, url)
