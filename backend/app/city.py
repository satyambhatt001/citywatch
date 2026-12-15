"""Static model of the simulated city: a grid of cells grouped into named areas.

Everything (simulator, API, ML features, frontend GeoJSON) derives geometry from here,
so there is exactly one definition of where things are.
"""
from __future__ import annotations

from dataclasses import dataclass

CENTER_LAT, CENTER_LON = 18.52, 73.85  # fictional city laid over a real map for context
CELL_DEG = 0.01  # ~1.1 km
ROWS, COLS = 8, 10

INCIDENT_TYPES = ["theft", "assault", "vandalism", "burglary", "vehicle_theft", "disturbance", "fraud"]


@dataclass(frozen=True)
class Area:
    id: str
    name: str
    profile: str  # commercial | riverside | tech | university | transit | residential
    rows: tuple[int, int]  # inclusive row range
    cols: tuple[int, int]  # inclusive col range
    base_rate: float  # expected incidents per cell per hour (before time-of-day shaping)

    @property
    def cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.rows[0], self.rows[1] + 1) for c in range(self.cols[0], self.cols[1] + 1)]


AREAS: list[Area] = [
    Area("A", "Old Market", "commercial", (0, 3), (0, 3), 0.060),
    Area("B", "Riverside", "riverside", (0, 3), (4, 6), 0.040),
    Area("C", "Tech Park", "tech", (0, 3), (7, 9), 0.025),
    Area("D", "University", "university", (4, 7), (0, 3), 0.035),
    Area("E", "Station Road", "transit", (4, 7), (4, 6), 0.055),
    Area("F", "Hillview", "residential", (4, 7), (7, 9), 0.020),
]
AREA_BY_ID = {a.id: a for a in AREAS}

# Which incident types dominate each profile (relative weights, same order as INCIDENT_TYPES)
TYPE_WEIGHTS = {
    "commercial": [5, 1, 2, 1, 1, 2, 2],
    "riverside": [2, 2, 3, 1, 1, 2, 0.5],
    "tech": [2, 0.3, 1, 1, 2, 0.5, 3],
    "university": [3, 1, 2, 1, 1, 3, 1],
    "transit": [5, 2, 1, 0.5, 2, 3, 1],
    "residential": [1, 0.5, 1, 4, 2, 0.5, 1],
}

# CCTV cameras for the crowd-anomaly module, each pinned to a cell
CAMERAS = {
    "CAM-A1": (1, 1),
    "CAM-A2": (2, 3),
    "CAM-E1": (5, 5),
    "CAM-E2": (6, 4),
    "CAM-D1": (5, 1),
}


def cell_id(r: int, c: int) -> str:
    return f"r{r}c{c}"


def parse_cell(cid: str) -> tuple[int, int]:
    r, c = cid[1:].split("c")
    return int(r), int(c)


def area_of_cell(r: int, c: int) -> Area:
    for a in AREAS:
        if a.rows[0] <= r <= a.rows[1] and a.cols[0] <= c <= a.cols[1]:
            return a
    raise ValueError(f"cell {r},{c} outside city")


def cell_origin(r: int, c: int) -> tuple[float, float]:
    """South-west corner (lat, lon) of a cell. Row 0 is the northern edge."""
    lat = CENTER_LAT + (ROWS / 2 - r - 1) * CELL_DEG
    lon = CENTER_LON + (c - COLS / 2) * CELL_DEG
    return lat, lon


def cell_center(r: int, c: int) -> tuple[float, float]:
    lat, lon = cell_origin(r, c)
    return lat + CELL_DEG / 2, lon + CELL_DEG / 2


def area_polygon(a: Area) -> list[list[float]]:
    """GeoJSON ring ([lon, lat] pairs) of the area's bounding box."""
    south, west = cell_origin(a.rows[1], a.cols[0])
    north = cell_origin(a.rows[0], a.cols[0])[0] + CELL_DEG
    east = cell_origin(a.rows[0], a.cols[1])[1] + CELL_DEG
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


def hour_multiplier(profile: str, hour: int) -> float:
    """Time-of-day shaping of incident rates per area profile."""
    import math

    def bump(center: float, width: float) -> float:
        d = min(abs(hour - center), 24 - abs(hour - center))
        return math.exp(-(d**2) / (2 * width**2))

    if profile == "commercial":
        return 0.3 + 1.6 * bump(19, 3)
    if profile == "transit":
        return 0.3 + 1.2 * bump(8.5, 1.5) + 1.4 * bump(18.5, 2)
    if profile == "residential":
        return 0.4 + 1.3 * bump(13, 3) + 0.6 * bump(2, 2)
    if profile == "university":
        return 0.3 + 1.2 * bump(22, 3)
    if profile == "riverside":
        return 0.4 + 1.2 * bump(21, 3)
    return 0.4 + 1.0 * bump(14, 4)


def resolve_area(text: str) -> Area | None:
    """Find an area mentioned in free text: 'Area A', 'area e', or by name ('Old Market')."""
    import re

    t = text.lower()
    m = re.search(r"\barea\s+([a-z])\b", t)
    if m and m.group(1).upper() in AREA_BY_ID:
        return AREA_BY_ID[m.group(1).upper()]
    for a in AREAS:
        if a.name.lower() in t:
            return a
    return None
