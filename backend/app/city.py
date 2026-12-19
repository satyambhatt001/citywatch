"""Static model of the simulated city: a grid of cells grouped into named areas.

Everything (simulator, API, ML features, frontend GeoJSON) derives geometry from here,
so there is exactly one definition of where things are.
"""
from __future__ import annotations

from dataclasses import dataclass

CITY = "Pune"
# 9 x 9 grid of ~2.2 km cells covering 18.48-18.66 N, 73.72-73.90 E: Ravet/Akurdi in the
# north-west down to Kothrud/Camp in the south. Row 0 = north, col 0 = west.
CENTER_LAT, CENTER_LON = 18.57, 73.81
CELL_DEG = 0.02
ROWS, COLS = 9, 9

INCIDENT_TYPES = ["theft", "assault", "vandalism", "burglary", "vehicle_theft", "disturbance", "fraud"]


@dataclass(frozen=True)
class Area:
    id: str
    name: str
    profile: str  # commercial | riverside | tech | university | transit | residential | industrial
    rows: tuple[int, int]  # inclusive row range
    cols: tuple[int, int]  # inclusive col range
    base_rate: float  # expected incidents per cell per hour (before time-of-day shaping)
    landmark: str = ""
    cam: tuple[int, int] = (0, 0)  # cell of this area's CCTV camera (its busiest spot)

    @property
    def cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.rows[0], self.rows[1] + 1) for c in range(self.cols[0], self.cols[1] + 1)]


# 14 real Pune / Pimpri-Chinchwad localities, each placed where it actually lies on the grid.
#        c0 c1 | c2 c3 | c4 c5 | c6 c7 c8
#   r0   A  A  | B  B  | B  B  | E  E  E      A Ravet-Punawale   B Akurdi-Nigdi   E Bhosari
#   r1-2 A  A  | C  C  | D  D  | E  E  E      C Chinchwad        D Pimpri
#   r3   F  F  F  G  G  G     | I  I  I      F Hinjewadi-Wakad  G Pimple Saudagar I Yerwada
#   r4-5 F  F  F  H  H  H     | I  I  I      H Aundh-Baner
#   r6   J  J  J  J  J  K  K  | M  M          J Kothrud  K Shivajinagar  M Pune Station
#   r7-8 J  J  J  J  J  L  L  | N  N          L Peth Area  N Camp
AREAS: list[Area] = [
    Area("A", "Ravet-Punawale", "residential", (0, 2), (0, 1), 0.05, "Punawale", (1, 1)),
    Area("B", "Akurdi-Nigdi", "university", (0, 0), (2, 5), 0.09, "Akurdi station", (0, 2)),
    Area("C", "Chinchwad", "commercial", (1, 2), (2, 3), 0.15, "Chinchwad station", (1, 3)),
    Area("D", "Pimpri", "commercial", (1, 2), (4, 5), 0.15, "Pimpri chowk", (1, 4)),
    Area("E", "Bhosari", "industrial", (0, 2), (6, 8), 0.06, "Bhosari MIDC", (1, 6)),
    Area("F", "Hinjewadi-Wakad", "tech", (3, 5), (0, 2), 0.06, "Hinjewadi Phase 1", (3, 1)),
    Area("G", "Pimple Saudagar", "residential", (3, 3), (3, 5), 0.06, "Pimple Saudagar", (3, 4)),
    Area("H", "Aundh-Baner", "riverside", (4, 5), (3, 5), 0.07, "Aundh", (5, 4)),
    Area("I", "Yerwada", "transit", (3, 5), (6, 8), 0.07, "Yerwada", (5, 8)),
    Area("J", "Kothrud", "residential", (6, 8), (0, 4), 0.05, "Kothrud depot", (7, 4)),
    Area("K", "Shivajinagar", "university", (6, 6), (5, 6), 0.12, "Shivajinagar", (6, 6)),
    Area("L", "Peth Area", "commercial", (7, 8), (5, 6), 0.16, "Laxmi Road", (7, 6)),
    Area("M", "Pune Station", "transit", (6, 6), (7, 8), 0.16, "Pune Station", (6, 7)),
    Area("N", "Camp", "commercial", (7, 8), (7, 8), 0.12, "MG Road", (7, 8)),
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
    "industrial": [2, 1, 1, 2, 4, 1, 1],
}

# One CCTV camera per area, at its busiest spot
CAMERAS = {f"CAM-{a.id}": a.cam for a in AREAS}

# Landmarks the investigator understands ("why is Laxmi Road flagged?")
ALIASES = {
    "A": ["ravet", "punawale", "tathawade"],
    "B": ["akurdi", "nigdi", "pradhikaran", "bhakti shakti"],
    "C": ["chinchwad", "chapekar chowk", "thergaon"],
    "D": ["pimpri", "sant tukaram nagar", "ycm"],
    "E": ["bhosari", "dighi", "moshi", "landewadi"],
    "F": ["hinjewadi", "wakad", "bhumkar chowk", "maan"],
    "G": ["pimple saudagar", "kasarwadi", "rahatani"],
    "H": ["aundh", "baner", "pashan", "iti road"],
    "I": ["yerwada", "vishrantwadi", "airport road", "kalyani nagar"],
    "J": ["kothrud", "karve nagar", "bavdhan", "warje", "paud road"],
    "K": ["shivajinagar", "model colony", "fc road", "jm road", "sangamwadi"],
    "L": ["peth", "mandai", "laxmi road", "tulsi baug", "swargate", "kasba", "dagdusheth"],
    "M": ["pune station", "koregaon park", "bund garden", "dhole patil"],
    "N": ["camp", "mg road", "east street", "wanowrie"],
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
    if profile == "industrial":
        return 0.3 + 1.0 * bump(9, 2) + 1.0 * bump(19, 2) + 0.5 * bump(2, 2)  # shift changes
    if profile == "residential":
        return 0.4 + 1.3 * bump(13, 3) + 0.6 * bump(2, 2)
    if profile == "university":
        return 0.3 + 1.2 * bump(22, 3)
    if profile == "riverside":
        return 0.4 + 1.2 * bump(21, 3)
    return 0.4 + 1.0 * bump(14, 4)


def resolve_area(text: str) -> Area | None:
    """Find an area mentioned in free text: 'Area A', a name ('Kothrud') or a landmark ('Laxmi Road')."""
    import re

    t = text.lower()
    m = re.search(r"\barea\s+([a-z])\b", t)
    if m and m.group(1).upper() in AREA_BY_ID:
        return AREA_BY_ID[m.group(1).upper()]
    for a in AREAS:
        if a.name.lower() in t:
            return a
    pairs = sorted(((w, aid) for aid, ws in ALIASES.items() for w in ws), key=lambda p: -len(p[0]))
    for w, aid in pairs:  # longest landmark first, so "pimple saudagar" beats "pimpri"
        if re.search(rf"\b{re.escape(w)}\b", t):
            return AREA_BY_ID[aid]
    return None
