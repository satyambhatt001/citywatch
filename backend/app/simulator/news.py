"""Synthetic local news and social posts.

The stream is mostly mundane: traffic, weather, civic complaints, events. Scenarios add signal
with realistic timing:
  * unrest      - mobilisation posts start ~10 h BEFORE the protest begins, so social signals
                  lead the incident data. This is what makes the module useful for prediction.
  * crime wave  - resident complaints build ~4 h AFTER thefts start, then persist.
  * events      - announcements before and during.

Posts are built from sentence frames x topic vocabulary. Frames are split into 'train' and
'heldout'; the classifier is evaluated only on held-out frames, which measures generalisation to
unseen phrasing instead of memorised sentences.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

import numpy as np

from app import city

LABELS = ["neutral", "civic_complaint", "event_info", "crime_concern", "unrest"]

PLACES = {
    "A": ["Punawale", "Ravet", "Tathawade", "the Ravet BRTS stop"],
    "B": ["Akurdi station", "Nigdi", "Pradhikaran", "Bhakti Shakti chowk"],
    "C": ["Chinchwad station", "Chapekar chowk", "Thergaon", "Chinchwad gaon"],
    "D": ["Pimpri chowk", "Pimpri market", "Sant Tukaram Nagar", "Pimpri bus stop"],
    "E": ["Bhosari MIDC", "Dighi", "Landewadi", "Moshi"],
    "F": ["Hinjewadi Phase 1", "Wakad", "Bhumkar chowk", "Shivaji chowk Hinjewadi"],
    "G": ["Pimple Saudagar", "Kasarwadi", "Rahatani", "Kunal Icon road"],
    "H": ["Aundh", "Baner", "Pashan", "ITI Road"],
    "I": ["Yerwada", "Vishrantwadi", "Airport Road", "Kalyani Nagar"],
    "J": ["Kothrud", "Karve Nagar", "Bavdhan", "Warje", "Paud Road"],
    "K": ["Shivajinagar", "Model Colony", "FC Road", "JM Road", "Sangamwadi"],
    "L": ["Mandai", "Tulsi Baug", "Laxmi Road", "Swargate", "Kasba Peth", "Dagdusheth temple"],
    "M": ["Pune Station", "Koregaon Park", "Bund Garden", "Dhole Patil Road"],
    "N": ["Camp", "MG Road", "East Street", "Wanowrie"],
}
ROADS = ["FC Road", "JM Road", "Karve Road", "Satara Road", "Nagar Road", "Tilak Road", "Ganeshkhind Road", "Paud Road",
         "the old Mumbai-Pune highway", "Aundh-Ravet BRTS road", "Nashik Phata", "Hinjewadi-Wakad road", "Telco Road"]

# Each label = sentence frames x topic vocabulary. Frames carry the phrasing, {x} carries the topic.
# The held-out split is over FRAMES, so test posts share topic words with training data but are
# phrased in ways the model never saw, which is roughly the situation with real posts.
V = {
    "neutral": ["a new cafe", "the book fair", "a cricket match", "the morning walkers' club", "metro construction",
                "the weather", "a school science exhibition", "the weekend farmers' market", "a yoga camp",
                "the library's new reading room", "a blood donation drive", "road resurfacing work"],
    "civic_complaint": ["potholes", "uncollected garbage", "broken streetlights", "the delayed water tanker",
                        "blocked drainage", "sewage overflow", "a broken footpath", "late-night construction noise",
                        "low water pressure", "stray cattle on the road", "the open manhole"],
    "event_info": ["the night market", "the Ganeshotsav pandal", "Sawai Gandharva", "the Pune Marathon", "a concert",
                   "the Diwali shopping rush", "the street food fair", "Pune Festival"],
    "crime_concern": ["phone snatching", "chain snatching", "bike theft", "pickpocketing", "bag lifting",
                      "a house break-in", "car battery theft", "an ATM skimming scam", "eve teasing", "a fake QR code scam"],
    "unrest": ["the bus fare hike protest", "a road blockade", "the Pune bandh call", "the agitation", "a protest march",
               "the rasta roko", "clashes between protesters and traders", "the dharna"],
}
F = {
    "neutral": ["Good to see {x} near {place} this week", "{x} at {place} draws a big crowd of families",
                "Update on {x}: everything on schedule in {area}", "Lovely morning in {area}, {x} was great",
                "{area} residents praise {x}", "Photos: {x} near {place}", "kal {place} pe {x} tha, maza aaya",
                "Officials say {x} in {area} will continue next month", "{x} returns to {place} after two years"],
    "civic_complaint": ["{x} on {road} ignored for weeks, residents say", "Again {x} near {place}. Who is responsible?",
                        "Complaint filed about {x} in {area} for the third time", "{x} near {place} is a hazard for senior citizens",
                        "bhai {x} ka kya hoga, {road} pe roz problem", "Why is nobody fixing {x} at {place}?",
                        "{area} residents frustrated with {x}", "Civic body yet to act on {x} near {place}"],
    "event_info": ["{x} at {place} this weekend: stalls, music and food", "Huge turnout expected for {x} in {area}",
                   "Traffic diversions around {place} for {x}", "Tickets for {x} sold out, entry from {place}",
                   "{x} extended till 2 am at {place}", "Volunteers needed for {x} in {area}",
                   "Parking advisory issued ahead of {x}", "Organisers expect thousands at {x} near {place}"],
    "crime_concern": ["Another case of {x} near {place}, people scared to go out at night",
                      "{x} cases rising in {area}, police must act", "Be careful at {place}, {x} reported again",
                      "Residents of {area} demand more patrolling after {x}", "Third {x} this week near {place}",
                      "{area} mein {x} bahut badh gaya hai, safe nahi lagta", "Shopkeepers near {place} worried about {x}",
                      "My neighbour was a victim of {x} at {place} last night", "Is anyone else seeing {x} around {road}?"],
    "unrest": ["Call to join {x} at {place} tomorrow, thousands expected", "Groups announce {x} on {road}",
               "Tension near {place} as {x} escalates", "Police deploy extra force at {place} ahead of {x}",
               "Shops shut early in {area} because of {x}", "sab log kal {place} pe milo, {x} hai",
               "Buses diverted from {road} due to {x}", "Organisers share route for {x} starting at {place}",
               "Stones thrown near {road} during {x}, situation tense"],
}
EVENTS = ["the night festival", "the food carnival", "the music fest", "the book fair", "the trade expo"]
PREFIX = ["", "", "", "BREAKING: ", "Update: ", "Local: ", "PSA: "]
SUFFIX = ["", "", "", " #Pune", " #PuneNews", " #{tag}", " (photos)", " - via residents' group"]

# rate of background posts per area per hour, and its label mix
BASE_RATE = 0.7
BASE_MIX = {"neutral": 0.62, "civic_complaint": 0.26, "event_info": 0.07, "crime_concern": 0.04, "unrest": 0.01}


def split(templates: list[str], heldout: bool) -> list[str]:
    """Deterministic split: every 3rd frame is held out for testing generalisation."""
    return [t for i, t in enumerate(templates) if (i % 3 == 2) == heldout]


def render(label: str, area_id: str, rng: np.random.Generator, heldout: bool = False, event: str | None = None,
           with_template: bool = False):
    tpls = split(F[label], heldout)
    k = int(rng.integers(len(tpls)))
    tpl = tpls[k]
    x = event if (event and label == "event_info") else str(rng.choice(V[label]))
    a = city.AREA_BY_ID[area_id]
    text = tpl.format(place=str(rng.choice(PLACES[area_id])), road=str(rng.choice(ROADS)), area=a.name, x=x)
    text = text[0].upper() + text[1:]
    text = str(rng.choice(PREFIX)) + text + str(rng.choice(SUFFIX)).format(tag=a.name.replace(" ", ""))
    if rng.random() < 0.3:
        text = text.lower()
    return (text, f"{label}:{k}") if with_template else text


def _scenario_news(s, ts: datetime) -> dict[str, float]:
    """Extra posts per hour, by label, that a scenario generates at time ts."""
    out: dict[str, float] = {}
    boost = s.type_boost
    unrest = "disturbance" in boost
    crime = any(k in boost for k in ("theft", "vehicle_theft", "burglary", "fraud"))
    if unrest and s.start - timedelta(hours=10) <= ts < s.end:
        out["unrest"] = 1.2 if ts < s.start else 2.0  # mobilisation leads the protest
    if crime and s.start + timedelta(hours=4) <= ts < s.end + timedelta(hours=6):
        out["crime_concern"] = 1.0
    if s.event and s.start - timedelta(hours=12) <= ts < s.end:
        out["event_info"] = 0.6
    return out


def generate_news_hour(ts: datetime, rng: np.random.Generator, scenarios: list, heldout: bool = False,
                       with_truth: bool = False) -> list[dict]:
    posts = []
    labels, probs = list(BASE_MIX), np.array(list(BASE_MIX.values()))
    for area in city.AREAS:
        counts = dict(zip(labels, rng.multinomial(rng.poisson(BASE_RATE), probs)))
        ev_name = None
        for s in scenarios:
            if s.area_id != area.id:
                continue
            for lab, rate in _scenario_news(s, ts).items():
                counts[lab] = counts.get(lab, 0) + rng.poisson(rate)
            if s.event:
                ev_name = s.event["name"]
        for lab, n in counts.items():
            for _ in range(int(n)):
                t = ts + timedelta(minutes=float(rng.uniform(0, 60)))
                text = render(lab, area.id, rng, heldout, ev_name)
                pid = "NEWS-" + hashlib.sha1(f"{t.isoformat()}{text}{rng.random()}".encode()).hexdigest()[:12]
                post = {"id": pid, "ts": t.isoformat(), "source": "social" if rng.random() < 0.65 else "news",
                        "area_id": area.id, "text": text}
                if with_truth:
                    post["_label"] = lab
                posts.append(post)
    return posts


def labelled_corpus(n: int, seed: int = 0, heldout: bool = False, noise: float = 0.03, return_groups: bool = False):
    """Balanced labelled corpus for training/evaluating the classifier (with a little label noise,
    as real annotation has)."""
    rng = np.random.default_rng(seed)
    X, y, g = [], [], []
    for i in range(n):
        lab = LABELS[i % len(LABELS)]
        area = city.AREAS[int(rng.integers(len(city.AREAS)))].id
        text, tid = render(lab, area, rng, heldout, with_template=True)
        X.append(text)
        g.append(tid)
        y.append(str(rng.choice(LABELS)) if rng.random() < noise else lab)
    return (X, y, g) if return_groups else (X, y)
