"""Map a real headline to a Pune locality.

Real text is messier than simulated text: "camp" appears in "relief camp", "Pimpri-Chinchwad"
names a whole city, and "MG Road" exists in every Indian city. So matching here is stricter than
the investigator's: word boundaries only, longest phrase first, generic city-wide phrases mapped
to no locality, and a few risky words dropped or required in a Pune context.
"""
from __future__ import annotations

import re

from app import city

# phrases that name a whole city or corporation, not a locality
CITYWIDE = [r"pimpri[\s-]*chinchwad", r"\bpcmc\b", r"\bpmc\b", r"pune municipal", r"pune city police",
            r"pimpri chinchwad police", r"\bpcpc\b"]
# aliases that are too generic in real news; replaced by safer phrases
UNSAFE = {"camp", "mg road", "maan", "station", "kp", "peth"}
EXTRA = {
    "N": ["pune camp", "camp area", "mg road, camp", "east street"],
    "L": ["budhwar peth", "kasba peth", "shukrawar peth", "sadashiv peth", "narayan peth", "raviwar peth"],
    "F": ["hinjawadi", "rajiv gandhi infotech park"],
    "E": ["bhosari midc"],
    "I": ["yerawada"],
}


def _phrases() -> list[tuple[str, str]]:
    out = []
    for a in city.AREAS:
        words = [w for w in city.ALIASES.get(a.id, []) if w not in UNSAFE] + EXTRA.get(a.id, [])
        if a.name.lower() not in UNSAFE:
            words.append(a.name.lower())
        out += [(w.lower(), a.id) for w in words]
    return sorted(set(out), key=lambda p: -len(p[0]))


_PHRASES = _phrases()
_CITYWIDE = re.compile("|".join(CITYWIDE), re.I)


def locate(text: str) -> tuple[str | None, str | None]:
    """(area_id, matched phrase) for the most specific locality in the text, else (None, None)."""
    t = text.lower()
    t_wo_city = _CITYWIDE.sub(" ", t)  # "Pimpri-Chinchwad police" must not count as Pimpri
    for phrase, aid in _PHRASES:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", t_wo_city):
            return aid, phrase
    return None, None
