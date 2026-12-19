"""Synthetic city data generator.

Produces realistic-looking incident, event and crowd streams with *planted* patterns so the
platform has something real to find:

* An organised theft spike in a commercial locality, tied to a night market, with a handful of
  recurring vehicles and one group showing up across many incidents (graph should surface them).
* A bus-fare protest at a transit or university locality that raises disturbances and crowd density.
Which localities get these episodes rotates with the seed. All names of people, groups and
vehicles are invented; no real organisation is named in any episode.

All entity IDs are pseudonymous. There is no real person data anywhere in this project.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from app import city


@dataclass
class Scenario:
    name: str
    area_id: str
    start: datetime
    end: datetime
    rate_mult: float  # multiplier on the area's incident rate
    type_boost: dict[str, float]  # extra weight per incident type during the scenario
    recurring_entities: list[dict] = field(default_factory=list)
    entity_prob: float = 0.0  # chance a scenario incident involves a recurring entity
    event: dict | None = None
    crowd_mult: float = 1.0

    def active(self, ts: datetime) -> bool:
        return self.start <= ts < self.end


def default_scenarios(now: datetime, rng: np.random.Generator | None = None) -> list[Scenario]:
    """The two 'live' episodes. WHERE they happen rotates with the seed, so no real locality is
    permanently cast as the trouble spot, and the system has to find the episode rather than
    relying on a hard-coded answer."""
    rng = rng or np.random.default_rng()
    pick = lambda profiles: city.AREAS[int(rng.choice([i for i, a in enumerate(city.AREAS) if a.profile in profiles]))]  # noqa: E731
    market = pick({"commercial"})
    protest = pick({"transit", "university"})
    market_start = now - timedelta(hours=36)
    protest_start = now - timedelta(hours=5)
    return [
        Scenario(
            name="organised-theft-night-market",
            area_id=market.id,
            start=market_start,
            end=now + timedelta(days=3),
            rate_mult=3.2,
            type_boost={"theft": 4.0, "vehicle_theft": 2.0},
            recurring_entities=[
                {"id": "VEH-0042", "kind": "vehicle"},
                {"id": "VEH-0107", "kind": "vehicle"},
                {"id": "GRP-07", "kind": "group"},
            ],
            entity_prob=0.55,
            event={
                "id": "EVT-NIGHTMARKET",
                "name": f"{market.landmark} night market",
                "kind": "festival",
                "area_id": market.id,
                "cell": market.cam,
                "start": market_start.isoformat(),
                "end": (now + timedelta(days=3)).isoformat(),
                "expected_crowd": 8000,
            },
            crowd_mult=1.8,
        ),
        Scenario(
            name="fare-protest",
            area_id=protest.id,
            start=protest_start,
            end=now + timedelta(hours=10),
            rate_mult=3.0,
            type_boost={"disturbance": 5.0, "vandalism": 2.0},
            recurring_entities=[{"id": "GRP-12", "kind": "group"}],
            entity_prob=0.35,
            event={
                "id": "EVT-PROTEST",
                "name": f"Bus fare protest, {protest.landmark}",
                "kind": "protest",
                "area_id": protest.id,
                "cell": protest.cam,
                "start": protest_start.isoformat(),
                "end": (now + timedelta(hours=10)).isoformat(),
                "expected_crowd": 3000,
            },
            crowd_mult=2.5,
        ),
    ]


_BACKGROUND_VEHICLES = [f"VEH-{i:04d}" for i in range(200, 2200)]
_BACKGROUND_VENUES = [f"VEN-{i:03d}" for i in range(1, 120)]

DESCRIPTIONS = {
    "theft": ["Phone snatched near stall", "Wallet stolen in crowd", "Bag lifted from two-wheeler"],
    "assault": ["Altercation outside shop", "Fight reported near junction"],
    "vandalism": ["Shop shutter damaged", "Bus stop glass broken", "Graffiti on wall"],
    "burglary": ["House break-in reported", "Office entered overnight"],
    "vehicle_theft": ["Two-wheeler stolen from parking", "Car reported missing"],
    "disturbance": ["Loud crowd gathering", "Road blocked by group", "Public nuisance complaint"],
    "fraud": ["Online payment scam reported", "Fake QR code at stall"],
}


def _incident(ts: datetime, r: int, c: int, itype: str, rng: np.random.Generator, entities: list[dict], event_id: str | None) -> dict:
    lat0, lon0 = city.cell_origin(r, c)
    lat = lat0 + rng.random() * city.CELL_DEG
    lon = lon0 + rng.random() * city.CELL_DEG
    return {
        "id": f"INC-{uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63))).hex[:12]}",
        "ts": ts.isoformat(),
        "type": itype,
        "area_id": city.area_of_cell(r, c).id,
        "cell_id": city.cell_id(r, c),
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "severity": int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]) + (1 if itype == "assault" else 0)),
        "description": str(rng.choice(DESCRIPTIONS[itype])),
        "entities": entities,
        "event_id": event_id,
    }


def generate_hour(ts: datetime, rng: np.random.Generator, scenarios: list[Scenario]) -> list[dict]:
    """All incidents for the one-hour slot starting at ts."""
    out: list[dict] = []
    weekend = 1.15 if ts.weekday() >= 5 else 1.0
    for area in city.AREAS:
        active = [s for s in scenarios if s.area_id == area.id and s.active(ts)]
        mult = city.hour_multiplier(area.profile, ts.hour) * weekend
        weights = np.array(city.TYPE_WEIGHTS[area.profile], dtype=float)
        for s in active:
            mult *= s.rate_mult
            for t, b in s.type_boost.items():
                weights[city.INCIDENT_TYPES.index(t)] *= b
        weights /= weights.sum()
        for r, c in area.cells:
            n = rng.poisson(area.base_rate * mult)
            for _ in range(n):
                itype = str(rng.choice(city.INCIDENT_TYPES, p=weights))
                t = ts + timedelta(minutes=float(rng.uniform(0, 60)))
                entities: list[dict] = []
                event_id = None
                scen = active[0] if active else None
                if scen and rng.random() < scen.entity_prob:
                    k = 1 + int(rng.random() < 0.3)
                    idx = rng.choice(len(scen.recurring_entities), size=min(k, len(scen.recurring_entities)), replace=False)
                    entities += [scen.recurring_entities[i] for i in idx]
                if scen and scen.event:
                    event_id = scen.event["id"]
                if itype in ("vehicle_theft", "theft") and rng.random() < 0.25:
                    entities.append({"id": str(rng.choice(_BACKGROUND_VEHICLES)), "kind": "vehicle"})
                if rng.random() < 0.2:
                    entities.append({"id": str(rng.choice(_BACKGROUND_VENUES)), "kind": "venue"})
                out.append(_incident(t, r, c, itype, rng, entities, event_id))
    return out


def generate_crowd(ts: datetime, rng: np.random.Generator, scenarios: list[Scenario]) -> list[dict]:
    """Simulated per-camera crowd metrics (what the vision module would emit)."""
    out = []
    for cam, (r, c) in city.CAMERAS.items():
        area = city.area_of_cell(r, c)
        base = 40 * city.hour_multiplier(area.profile, ts.hour)
        mult = 1.0
        for s in scenarios:
            if s.area_id == area.id and s.active(ts) and s.event and tuple(s.event["cell"]) == (r, c):
                mult *= s.crowd_mult
        count = max(0, int(rng.normal(base * mult, 6 + base * 0.1)))
        flow = max(0.0, float(rng.normal(1.0 * (1 + 0.6 * (mult - 1)), 0.15)))
        entropy = float(np.clip(rng.normal(0.45 + 0.15 * (mult - 1), 0.05), 0, 1))
        lat, lon = city.cell_center(r, c)
        out.append({
            "ts": ts.isoformat(), "camera_id": cam, "area_id": area.id, "cell_id": city.cell_id(r, c),
            "lat": lat, "lon": lon, "person_count": count, "density": round(count / 100, 3),
            "flow_mag": round(flow, 3), "flow_entropy": round(entropy, 3), "source": "simulated",
        })
    return out


def historic_scenarios(now: datetime, days: int, rng: np.random.Generator) -> list[Scenario]:
    """Past episodes (spikes, events) scattered through the backfill so the risk model has
    examples of what precedes an elevated period. Each episode has its own recurring actors."""
    out = []
    if days < 6:  # too short for past episodes
        return out
    kinds = [
        ("theft-ring", {"theft": 3.0, "vehicle_theft": 2.0}, "festival"),
        ("unrest", {"disturbance": 4.0, "vandalism": 2.0}, "protest"),
        ("burglary-wave", {"burglary": 4.0}, None),
        ("scam-wave", {"fraud": 4.0}, None),
    ]
    n = max(2, days // 3)
    for k in range(n):
        area = city.AREAS[int(rng.integers(len(city.AREAS)))]
        name, boost, ev_kind = kinds[int(rng.integers(len(kinds)))]
        start = now - timedelta(days=float(rng.uniform(3, days - 1)))
        start = start.replace(minute=0, second=0, microsecond=0)
        dur = timedelta(hours=int(rng.integers(12, 40)))
        ents = [{"id": f"VEH-H{k:02d}{j}", "kind": "vehicle"} for j in range(2)] + [{"id": f"GRP-H{k:02d}", "kind": "group"}]
        event = None
        if ev_kind and rng.random() < 0.7:
            r, c = area.cam
            event = {"id": f"EVT-H{k:02d}", "name": f"{area.name} {ev_kind}", "kind": ev_kind, "area_id": area.id,
                     "cell": (r, c), "start": start.isoformat(), "end": (start + dur).isoformat(), "expected_crowd": int(rng.integers(1000, 6000))}
        out.append(Scenario(f"hist-{name}-{k}", area.id, start, start + dur, float(rng.uniform(2.0, 3.5)), boost,
                            ents, float(rng.uniform(0.3, 0.6)), event, float(rng.uniform(1.5, 2.5))))
    return out


def generate_history_full(days: int = 28, now: datetime | None = None, seed: int | None = 7, with_truth: bool = False) -> dict:
    """Backfill for the last `days` days ending at `now`: incidents, events, crowd readings, news
    posts and (for evaluation only) the scenarios that were planted."""
    from app.simulator.news import generate_news_hour

    now = (now or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    rng = np.random.default_rng(seed)
    news_rng = np.random.default_rng(None if seed is None else seed + 1000)  # separate stream: adding news doesn't change incidents
    scen = default_scenarios(now, rng) + historic_scenarios(now, days, rng)
    incidents, crowd, news = [], [], []
    t = now - timedelta(days=days)
    while t < now:
        incidents += generate_hour(t, rng, scen)
        crowd += generate_crowd(t, rng, scen)
        news += generate_news_hour(t, news_rng, scen, with_truth=with_truth)
        t += timedelta(hours=1)
    events = [s.event for s in scen if s.event and datetime.fromisoformat(s.event["start"]) <= now]
    return {"incidents": incidents, "events": events, "crowd": crowd, "news": news, "scenarios": scen, "now": now}


def generate_history(days: int = 28, now: datetime | None = None, seed: int = 7) -> tuple[list[dict], list[dict], list[dict]]:
    """Backfill: (incidents, events, crowd) for the last `days` days, ending at `now`."""
    h = generate_history_full(days, now, seed)
    return h["incidents"], h["events"], h["crowd"]
