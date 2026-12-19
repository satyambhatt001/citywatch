"""AI investigator: answers "why" questions with evidence, never with guesses.

Pipeline
  1. Resolve which area the question is about.
  2. Gather evidence from every subsystem, each item numbered [E1], [E2] ... and tagged with
     its source (risk model, spike detector, incident DB, knowledge graph, crowd cameras).
  3. Write the answer. With ANTHROPIC_API_KEY set, an LLM writes the narrative but is told to
     use only the evidence and cite it; otherwise a deterministic template does. Either way the
     raw evidence is returned so every claim can be checked.
"""
from __future__ import annotations

import json
import logging
from typing import Callable

import httpx

from app import city, db
from app.config import settings
from app.graph import store

log = logging.getLogger("investigator")


def _level(score: float, alert: bool | None = None) -> str:
    if score >= 0.6:
        return "high"
    return "elevated" if (alert if alert is not None else score >= 0.3) else "normal"


def gather_evidence(area: city.Area) -> list[dict]:
    ev: list[dict] = []

    def add(source: str, summary: str, data: dict | list | None = None) -> None:
        ev.append({"id": f"E{len(ev) + 1}", "source": source, "summary": summary, "data": data})

    # 1. Risk model
    r = db.query("SELECT score, contributions, scored_at FROM risk_scores WHERE area_id=%(a)s ORDER BY scored_at DESC LIMIT 1", {"a": area.id})
    if r:
        c = r[0]["contributions"]
        up = [x for x in c["contributions"] if x["contribution"] > 0.05][:3]
        down = [x for x in c["contributions"] if x["contribution"] < -0.05][:2]
        s = (f"Risk model: {c['score']:.0%} chance that Area {area.id} is flagged as abnormal within the next 12 hours "
             f"({_level(c['score'], c.get('alert'))}{', alert threshold crossed' if c.get('alert') else ''}).")
        if up:
            s += " Pushing it up: " + "; ".join(f"{x['label']} = {x['value']:g}" for x in up) + "."
        if down:
            s += " Holding it down: " + "; ".join(f"{x['label']} = {x['value']:g}" for x in down) + "."
        add("risk_model (XGBoost + Random Forest, TreeSHAP contributions)", s, c)

    # 2. Spike detector
    spikes = db.query(
        """SELECT DISTINCT ON (unit) unit, level, observed, expected, p_value, severity, details, window_end
           FROM anomalies WHERE kind='incident_spike' AND area_id=%(a)s AND window_end > now() - interval '24 hours'
           ORDER BY unit, window_end DESC, severity DESC""",
        {"a": area.id},
    )
    for sp in sorted(spikes, key=lambda x: (x["level"] != "area", -x["severity"]))[:3]:  # area-level first
        d = sp["details"]
        drv = ", ".join(f"{x['type']} {x['observed']} vs ~{x['expected']:g} usual" for x in d.get("drivers", [])[:3])
        where = f"Area {area.id}" if sp["level"] == "area" else f"cell {sp['unit']}"
        add("spike_detector (seasonal Poisson test)",
            f"{where}: {sp['observed']:.0f} incidents in the last {d.get('window_hours', 6)}h against a usual {sp['expected']:.1f} "
            f"(p = {sp['p_value']:.1e}). Driven by: {drv or 'mixed types'}.", sp)

    # 3. Incident mix change (DB)
    mix = db.query(
        """WITH recent AS (SELECT type, count(*) n FROM incidents WHERE area_id=%(a)s AND ts > now() - interval '24 hours' GROUP BY type),
                base AS (SELECT type, count(*)/14.0 n FROM incidents WHERE area_id=%(a)s
                         AND ts <= now() - interval '24 hours' AND ts > now() - interval '15 days' GROUP BY type)
           SELECT coalesce(r.type,b.type) AS type, coalesce(r.n,0) AS last_24h, round(coalesce(b.n,0)::numeric,1) AS daily_avg
           FROM recent r FULL JOIN base b USING (type) ORDER BY coalesce(r.n,0) - coalesce(b.n,0) DESC""",
        {"a": area.id},
    )
    if mix:
        tot = sum(m["last_24h"] for m in mix)
        base = sum(float(m["daily_avg"]) for m in mix)
        top = [m for m in mix if m["last_24h"] - float(m["daily_avg"]) >= 2][:3]
        s = f"{tot} incidents in the last 24h vs a 14-day daily average of {base:.1f}."
        if top:
            s += " Largest increases: " + ", ".join(f"{m['type']} ({m['last_24h']} vs {float(m['daily_avg']):.1f})" for m in top) + "."
        add("incident_db (PostGIS)", s, mix)

    # 4. Knowledge graph: recurring actors and events (SQL fallback if Neo4j is down)
    try:
        ents, evs, gsrc = store.recurring_entities(area.id, hours=72), store.area_events(area.id, hours=72), "knowledge_graph (Neo4j)"
    except Exception:  # noqa: BLE001
        log.warning("graph unavailable, using SQL fallback")
        ents, evs, gsrc = db.recurring_entities_sql(area.id, 72), db.area_events_sql(area.id, 72), "knowledge_graph (SQL fallback)"
    if ents:
        parts = []
        for e in ents[:4]:
            elsewhere = f", also seen in Area {', '.join(e['other_areas'])}" if e["other_areas"] else ""
            parts.append(f"{e['id']} ({e['kind']}) in {e['n']} incidents [{', '.join(e['types'])}]{elsewhere}")
        add(gsrc,
            f"{len(ents)} actor(s) recur across incidents in the last 72h, which suggests coordinated rather than random activity: "
            + "; ".join(parts) + ".", ents)
    for e in evs:
        add(gsrc,
            f"Event '{e['name']}' ({e['kind']}, ~{e['expected_crowd']} expected attendees, {e['start'][:16]} to {e['end'][:16]}) "
            f"is linked to {e['linked_incidents']} incidents.", e)

    # 5. News and social posts (simulated stream)
    news = db.query(
        """WITH recent AS (SELECT label, count(*) n, sum(tension) t FROM news_posts
                           WHERE NOT real AND area_id=%(a)s AND ts > now() - interval '12 hours' GROUP BY label),
                base AS (SELECT label, count(*)/28.0 n FROM news_posts WHERE NOT real AND area_id=%(a)s
                         AND ts <= now() - interval '12 hours' AND ts > now() - interval '15 days' GROUP BY label)
           SELECT r.label, r.n AS last_12h, round(coalesce(b.n,0)::numeric,1) AS usual_12h, round(r.t::numeric,1) AS tension
           FROM recent r LEFT JOIN base b USING (label)
           WHERE r.label IN ('unrest','crime_concern') ORDER BY r.t DESC""",
        {"a": area.id},
    )
    hot = [n for n in news if n["last_12h"] >= max(3, 2 * float(n["usual_12h"]))]
    if hot:
        samples = db.query(
            """SELECT text, label, confidence, source, ts FROM news_posts WHERE NOT real AND area_id=%(a)s AND label = ANY(%(l)s)
               AND ts > now() - interval '12 hours' ORDER BY tension DESC, ts DESC LIMIT 3""",
            {"a": area.id, "l": [n["label"] for n in hot]},
        )
        s = "; ".join(f"{n['last_12h']} posts classified as {n['label'].replace('_', ' ')} in the last 12h vs ~{float(n['usual_12h']):g} usual"
                      for n in hot)
        s += ". Examples: " + " | ".join(f"\"{x['text'][:90]}\" ({x['source']}, {x['confidence']:.0%})" for x in samples)
        add("news_social_nlp (classifier on local news and social posts)", s, {"counts": news, "samples": samples})
    surges = db.query(
        """SELECT observed, expected, p_value, details FROM anomalies WHERE kind='tension_surge' AND area_id=%(a)s
           AND window_end > now() - interval '12 hours' ORDER BY window_end DESC, severity DESC LIMIT 1""",
        {"a": area.id},
    )
    if surges:
        su = surges[0]
        add("tension_detector (seasonal Poisson test on classified posts)",
            f"Tension surge: {su['observed']:.0f} unrest or crime-concern posts in {su['details'].get('window_hours', 6)}h vs ~{su['expected']:.1f} usual "
            f"(p = {su['p_value']:.1e}). Social signals often run ahead of incident reports.", su)

    # 6. Real Pune news about this locality (RSS); kept separate from the simulated signals above
    real = db.query(
        """SELECT p.text, p.outlet, p.link, p.ts, coalesce(l.label, p.label) AS label, l.label IS NOT NULL AS human
           FROM news_posts p LEFT JOIN news_labels l ON l.post_id = p.id
           WHERE p.real AND p.area_id = %(a)s AND p.ts > now() - interval '72 hours'
           ORDER BY p.tension DESC, p.ts DESC LIMIT 3""",
        {"a": area.id},
    )
    if real:
        add("real_news (live Pune RSS, NOT simulated)",
            "Recent real headlines mentioning this locality: " + " | ".join(
                f"\"{r['text'][:110]}\" ({r['outlet']}, {r['label'].replace('_', ' ')}{', human-labelled' if r['human'] else ''})" for r in real)
            + ". These are context only; the scores above come from the simulated incident stream.", real)

    # 7. Crowd cameras
    crowd = db.query(
        """SELECT unit AS camera_id, max(severity) AS z, max(observed) AS peak_count, max(window_end) AS last_seen
           FROM anomalies WHERE kind='crowd_anomaly' AND area_id=%(a)s AND window_end > now() - interval '12 hours'
           GROUP BY unit ORDER BY z DESC""",
        {"a": area.id},
    )
    for cr in crowd:
        add("crowd_monitor (YOLOv8 + optical flow)",
            f"Camera {cr['camera_id']} flagged abnormal crowding: peak {cr['peak_count']:.0f} people, {cr['z']:.1f} standard deviations "
            f"above normal for that hour.", cr)
    return ev


def template_answer(question: str, area: city.Area, ev: list[dict]) -> str:
    if not ev:
        return f"I have no data for Area {area.id} ({area.name}) yet. Is the simulator running?"
    by = lambda src: [e for e in ev if e["source"].startswith(src)]  # noqa: E731
    risk, spikes, mix, graph, crowd = by("risk_model"), by("spike_detector"), by("incident_db"), by("knowledge_graph"), by("crowd_monitor")
    social = by("news_social_nlp") + by("tension_detector") + by("real_news")
    lines = []
    if risk:
        lines.append(f"**Assessment.** {risk[0]['summary']} [{risk[0]['id']}]")
    reasons = []
    if spikes:
        reasons.append(f"incident volume is statistically abnormal, not just busy: {spikes[0]['summary']} [{spikes[0]['id']}]")
    if mix:
        reasons.append(f"{mix[0]['summary']} [{mix[0]['id']}]")
    for g in graph:
        reasons.append(f"{g['summary']} [{g['id']}]")
    for c in crowd:
        reasons.append(f"{c['summary']} [{c['id']}]")
    for n in social:
        reasons.append(f"{n['summary']} [{n['id']}]")
    if reasons:
        lines.append("**Why.**\n" + "\n".join(f"{i + 1}. {r[0].upper() + r[1:]}" for i, r in enumerate(reasons)))
    if not spikes and not graph and not crowd and not social:
        lines.append("No detector has flagged this area. Any elevated score comes from normal time-of-day and recent-volume patterns.")
    lines.append("**Caveat.** The scores describe patterns in reported incidents for an area, not the behaviour of any individual, "
                 "and reporting levels vary between areas. Treat this as a prompt to look closer, not as a conclusion.")
    return "\n\n".join(lines)


def llm_answer(question: str, area: city.Area, ev: list[dict]) -> str | None:
    if not settings.anthropic_key:
        return None
    system = (
        "You are an analyst for a city operations team. Answer the question using ONLY the evidence provided. "
        "Cite evidence ids in square brackets like [E2] after each claim. If the evidence does not support an answer, say so. "
        "Do not speculate about individuals; the data describes areas and pseudonymous entities. "
        "End with one sentence on uncertainty or data limitations. Be concise: under 200 words, short paragraphs or a numbered list."
    )
    user = f"Question: {question}\nArea: {area.id} ({area.name})\nEvidence:\n" + json.dumps(
        [{k: e[k] for k in ("id", "source", "summary")} for e in ev], indent=1)
    try:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": settings.anthropic_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": settings.llm_model, "max_tokens": 600, "system": system, "messages": [{"role": "user", "content": user}]},
            timeout=30,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    except Exception:  # noqa: BLE001
        log.warning("LLM call failed; falling back to template", exc_info=True)
        return None


def investigate(question: str, gather: Callable[[city.Area], list[dict]] = gather_evidence) -> dict:
    area = city.resolve_area(question)
    if area is None:
        top = db.query("""SELECT DISTINCT ON (area_id) area_id, score FROM risk_scores ORDER BY area_id, scored_at DESC""")
        top = sorted(top, key=lambda r: -r["score"])
        if not top:
            return {"area": None, "answer": "Which area do you mean? Try: 'Why is Area A showing elevated risk?'", "evidence": []}
        area = city.AREA_BY_ID[top[0]["area_id"]]
        prefix = f"You didn't name an area, so I looked at the highest-risk one: Area {area.id} ({area.name}).\n\n"
    else:
        prefix = ""
    ev = gather(area)
    text = llm_answer(question, area, ev)
    return {
        "area": {"id": area.id, "name": area.name},
        "answer": prefix + (text or template_answer(question, area, ev)),
        "mode": "llm" if text else "template",
        "evidence": ev,
    }
