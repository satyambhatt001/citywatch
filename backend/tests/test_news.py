"""Tests for the real-news module (no network: feeds are parsed from fixtures)."""
from datetime import datetime, timedelta, timezone

from app import city
from app.news.feeds import parse
from app.news.geo import locate
from app.news.ingest import to_message
from app.nlp.classifier import evaluate_on_human, train_tfidf

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Pune News - Example Times</title>
<item><title>Chain snatching cases rise in Kothrud, residents seek more patrolling</title>
<link>https://example.com/a</link><description>&lt;p&gt;Residents of &lt;b&gt;Karve Nagar&lt;/b&gt; met police.&lt;/p&gt;</description>
<pubDate>Wed, 16 Dec 2026 08:30:00 +0530</pubDate></item>
<item><title>PCMC to repair 40 km of roads before monsoon</title><link>https://example.com/b</link>
<pubDate>Wed, 16 Dec 2026 10:00:00 +0530</pubDate></item>
<item><title></title><link>https://example.com/empty</link></item>
</channel></rss>"""

GNEWS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>"Pune" - Google News</title>
<item><title>Traffic jam at Hinjawadi Phase 1 as IT staff return - Pune Mirror</title>
<link>https://news.google.com/x</link><source url="https://punemirror.com">Pune Mirror</source>
<pubDate>Wed, 16 Dec 2026 04:00:00 GMT</pubDate></item></channel></rss>"""


def test_locate_real_headlines():
    cases = {
        "Chain snatching cases rise in Kothrud": "Kothrud",
        "Water cut in Pimple Saudagar, Rahatani on Friday": "Pimple Saudagar",  # longest phrase beats 'pimpri'
        "Traffic diverted near Swargate for metro work": "Peth Area",
        "Fire at Bhosari MIDC unit, no injuries": "Bhosari",
        "Hinjawadi IT park roads waterlogged": "Hinjewadi-Wakad",  # alternate spelling
        "Shops in Budhwar Peth shut for festival": "Peth Area",
    }
    for text, name in cases.items():
        aid, _ = locate(text)
        assert aid and city.AREA_BY_ID[aid].name == name, (text, aid)


def test_locate_avoids_false_positives():
    for text in [
        "Pimpri-Chinchwad Municipal Corporation passes budget",   # city-wide, not the Pimpri locality
        "PCMC announces property tax relief",
        "Relief camp set up for flood-affected families",           # 'camp' as a common word
        "Pune weather: cold wave to continue",
        "Campaign against plastic launched across Pune",
    ]:
        assert locate(text) == (None, None), text


def test_parse_rss_cleans_and_dedupes_fields():
    items = parse(RSS, "https://example.com/feed")
    assert len(items) == 2, "untitled items are dropped"
    a = items[0]
    assert a["outlet"] == "Pune News - Example Times"
    assert "<" not in a["summary"] and "Karve Nagar" in a["summary"]
    assert a["published"] == datetime(2026, 12, 16, 3, 0, tzinfo=timezone.utc)
    assert a["id"].startswith("RN-") and a["id"] != items[1]["id"]
    assert parse(RSS, "u")[0]["id"] == a["id"], "ids are stable across polls"


def test_google_news_outlet_and_title_suffix():
    (it,) = parse(GNEWS, "https://news.google.com/rss")
    assert it["outlet"] == "Pune Mirror"
    assert it["title"] == "Traffic jam at Hinjawadi Phase 1 as IT staff return"


def test_to_message_maps_locality_and_marks_real():
    it = parse(RSS, "u")[0]
    m = to_message(it)
    assert m["real"] is True and m["area_id"] == "J" and m["matched"] in ("kothrud", "karve nagar")
    m2 = to_message(parse(RSS, "u")[1])
    assert m2["area_id"] is None, "PCMC story is city-wide"


def test_human_labels_are_learned(tmp_path):
    # real-world phrasing the synthetic templates never use
    X = ["Two held for snatching phone of jogger near Kothrud depot", "Bike stolen from society parking in Wakad",
         "Cops bust gang behind ATM card cloning in Pimpri", "Woman's purse snatched at Swargate bus stand",
         "Burglars decamp with jewellery from Baner flat", "Thieves target parked cars in Aundh lanes",
         "Residents oppose garbage depot plan in Moshi", "Potholes return on Paud Road weeks after repair",
         "No water supply in parts of Chinchwad for two days", "Streetlights out on Nashik Phata flyover",
         "Hawkers block footpaths on Laxmi Road, shoppers complain", "Sewage leak near Wanowrie market irks locals"]
    y = ["crime_concern"] * 6 + ["civic_complaint"] * 6
    m = train_tfidf(str(tmp_path / "m.joblib"), human=(X, y))
    assert list(m.predict(["Gang snatches gold chain near Aundh"])) == ["crime_concern"]
    rep = evaluate_on_human(X, y, folds=3)
    assert rep["n"] == 12 and "with_human_labels_cv" in rep
