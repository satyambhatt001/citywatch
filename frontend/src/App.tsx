import { useCallback, useEffect, useRef, useState } from "react";
import { api, riskColor, type CityInfo, type Anomaly, type AreaProps, type Camera, type FC, type IncidentProps, type ModelInfo, type Risk } from "./api";
import CityGrid from "./components/CityGrid";
import CityMap from "./components/CityMap";
import GraphPanel from "./components/GraphPanel";
import Investigator from "./components/Investigator";
import NewsPanel from "./components/NewsPanel";

const REFRESH_MS = 15000;
const t24 = (s: string | Date) => new Date(s).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
const KIND: Record<string, string> = { incident_spike: "SPIKE", crowd_anomaly: "CROWD", tension_surge: "SOCIAL" };
const PANELS = ["p1", "p2", "p3", "p4", "p5", "p6"];

export default function App() {
  const [areas, setAreas] = useState<FC<AreaProps> | null>(null);
  const [incidents, setIncidents] = useState<FC<IncidentProps> | null>(null);
  const [anoms, setAnoms] = useState<Anomaly[]>([]);
  const [risk, setRisk] = useState<Risk[]>([]);
  const [cams, setCams] = useState<Camera[]>([]);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [city, setCity] = useState<CityInfo | null>(null);
  const [view, setView] = useState<"grid" | "map">("grid");
  const [err, setErr] = useState(false);
  const [now, setNow] = useState(new Date());
  const [updated, setUpdated] = useState<Date | null>(null);
  const [cmd, setCmd] = useState("");
  const [msg, setMsg] = useState("PUNE + PCMC · TYPE AN AREA (A-N OR A NAME, E.G. PIMPRI) OR A QUESTION, THEN <GO>.  KEYS 1-6 JUMP TO PANELS.");
  const [ask, setAsk] = useState<{ q: string; n: number }>({ q: "", n: 0 });
  const [busy, setBusy] = useState("");
  const cmdRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      const [a, i, an, r, c, m] = await Promise.all([api.areas(), api.incidents(24), api.anomalies(24), api.risk(), api.crowd(), api.model()]);
      setAreas(a); setIncidents(i); setAnoms(an); setRisk(r); setCams(c); setModel(m); setErr(false); setUpdated(new Date());
      setSel((s) => s ?? r[0]?.area_id ?? "A");
    } catch { setErr(true); }
  }, []);
  useEffect(() => { load(); const t = setInterval(load, REFRESH_MS); return () => clearInterval(t); }, [load]);
  useEffect(() => { api.city().then(setCity).catch(() => {}); }, []);
  useEffect(() => { const t = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(t); }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement).tagName === "INPUT";
      if (!typing && /^[1-6]$/.test(e.key)) {
        const el = document.getElementById(PANELS[+e.key - 1]);
        el?.scrollIntoView({ behavior: "smooth", block: "start" }); el?.classList.add("flash");
        setTimeout(() => el?.classList.remove("flash"), 700);
      }
      if (!typing && e.key === "/") { e.preventDefault(); cmdRef.current?.focus(); }
    };
    addEventListener("keydown", onKey); return () => removeEventListener("keydown", onKey);
  }, []);

  const run = async (raw: string) => {
    const c = raw.trim();
    if (!c) return;
    const u = c.toUpperCase();
    const byName = areas?.features.find((f) => f.properties.name.toUpperCase() === u || f.properties.name.toUpperCase().split("-").includes(u));
    if (/^[A-N]$/.test(u) || byName) { const id = byName?.properties.id ?? u; setSel(id); setMsg(`AREA ${id} ${name(id).toUpperCase()} LOADED`); }
    else if (u === "SCAN") { setBusy("SCAN"); try { const r = await api.scan(); setMsg(`SCAN COMPLETE: ${r.spikes} SPIKES, ${r.crowd_anomalies} CROWD, ${r.tension_surges} SOCIAL`); load(); } catch { setMsg("SCAN FAILED"); } setBusy(""); }
    else if (u === "TRAIN NLP" || u === "TRAINNLP") {
      setBusy("NLP"); setMsg("RETRAINING NEWS CLASSIFIER ON YOUR LABELS…");
      try {
        const r = await api.trainNlp();
        const cv = r.with_human_labels_cv;
        setMsg(`NLP RETRAINED ON ${r.n} LABELS · SYNTHETIC-ONLY F1 ${r.synthetic_only.macro_f1}${cv ? ` → WITH YOUR LABELS ${cv.macro_f1} (CV)` : " · LABEL ≥2 PER CLASS FOR CV"} · ${r.relabelled} HEADLINES RELABELLED`);
        load();
      } catch (e) { setMsg(`NLP TRAIN: ${String((e as Error).message).toUpperCase()}`); }
      setBusy("");
    }
    else if (u === "TRAIN") { setBusy("TRAIN"); setMsg("RETRAINING MODEL…"); try { const r = await api.train(); setMsg(`MODEL ${r.version} TRAINED · AUC ${r.metrics.ensemble.auc}`); load(); } catch { setMsg("TRAIN FAILED"); } setBusy(""); }
    else { setAsk((a) => ({ q: c, n: a.n + 1 })); setMsg(`QUERY SENT TO INVESTIGATOR <4>`); document.getElementById("p4")?.scrollIntoView({ behavior: "smooth" }); }
    setCmd("");
  };

  const count = (k: string) => anoms.filter((a) => a.kind === k).length;
  const name = (id: string) => areas?.features.find((f) => f.properties.id === id)?.properties.name ?? "";
  const inc24 = (id: string) => areas?.features.find((f) => f.properties.id === id)?.properties.incidents_24h ?? 0;
  const selRisk = risk.find((r) => r.area_id === sel);
  const alertsFor = (id: string) => anoms.filter((a) => a.area_id === id).length;

  return (
    <div className="term">
      <header className="cmdbar">
        <span className="logo">CITYWATCH · PUNE</span><span className="simtag" title="All incidents, posts, groups and vehicles are invented">SIMULATED DATA</span>
        <form onSubmit={(e) => { e.preventDefault(); run(cmd); }}>
          <span className="prompt">{sel ?? "-"} &gt;</span>
          <input ref={cmdRef} value={cmd} onChange={(e) => setCmd(e.target.value)} spellCheck={false} aria-label="Command"
            placeholder="PIMPRI <GO> · SCAN · TRAIN · TRAIN NLP · or ask: why is Laxmi Road flagged?" />
          <button className="go" disabled={!!busy}>{busy || "<GO>"}</button>
        </form>
        <span className="clk">{now.toLocaleTimeString([], { hour12: false })} IST</span>
      </header>
      <div className="msgline">{msg}</div>

      <nav className="fkeys">
        {["SECTORS", "RISK", "ALERTS", "ASK", "NEWS", "LINK"].map((l, i) => (
          <button key={l} onClick={() => document.getElementById(PANELS[i])?.scrollIntoView({ behavior: "smooth" })}><b>{i + 1}</b>{l}</button>
        ))}
        <span className="stat">
          <span className={err ? "dn" : "up"}>{err ? "FEED DOWN" : "FEED OK"}</span>
          INC24 <b>{incidents?.features.length ?? "-"}</b>
          SPK <b className={count("incident_spike") ? "hot" : ""}>{count("incident_spike")}</b>
          CRD <b className={count("crowd_anomaly") ? "hot" : ""}>{count("crowd_anomaly")}</b>
          SOC <b className={count("tension_surge") ? "hot" : ""}>{count("tension_surge")}</b>
          AUC <b>{model?.metrics?.ensemble?.auc?.toFixed(3) ?? "-"}</b>
        </span>
      </nav>

      <main className="tiles">
        <section className="panel p-map" id="p1">
          <h2><span className="fk">1</span>SECTORS · city grid
            <span className="seg">
              <button className={view === "grid" ? "on" : ""} onClick={() => setView("grid")}>GRID</button>
              <button className={view === "map" ? "on" : ""} onClick={() => setView("map")}>MAP</button>
            </span>
          </h2>
          {view === "grid"
            ? <CityGrid city={city} areas={areas} incidents={incidents} cameras={cams} anomalies={anoms} selected={sel} onSelect={setSel} />
            : <CityMap areas={areas} incidents={incidents} cameras={cams} anomalies={anoms} selected={sel} onSelect={setSel} />}
          <div className="foot">SHADE=INC 24H · RED BOX=FLAGGED CELL · ●=CAMERA · ~2.2 KM CELLS · CLICK SECTOR TO LOAD</div>
        </section>

        <section className="panel p-risk" id="p2">
          <h2><span className="fk">2</span>RISK · alert probability next 12h</h2>
          <table className="mon">
            <thead><tr><th>AREA</th><th>NAME</th><th className="r">P(ALERT)</th><th></th><th className="r">INC 24H</th><th className="r">ALRT</th></tr></thead>
            <tbody>
              {risk.map((r) => (
                <tr key={r.area_id} className={sel === r.area_id ? "on" : ""} onClick={() => setSel(r.area_id)}>
                  <td className="w">{r.area_id}</td>
                  <td>{name(r.area_id).toUpperCase()}</td>
                  <td className="r" style={{ color: riskColor(r.score) }}>{(r.score * 100).toFixed(1)}</td>
                  <td className="spark"><i style={{ width: `${r.score * 100}%`, background: riskColor(r.score) }} /></td>
                  <td className="r w">{inc24(r.area_id)}</td>
                  <td className="r">{alertsFor(r.area_id) || ""}</td>
                </tr>
              ))}
              {risk.length === 0 && <tr><td colSpan={6} className="dim">MODEL TRAINING… (≈1 MIN AFTER START)</td></tr>}
            </tbody>
          </table>
          {selRisk && (
            <div className="drv">
              <div className="sub">AREA {selRisk.area_id} · DRIVERS (TreeSHAP)</div>
              {selRisk.contributions.contributions.slice(0, 5).map((c) => (
                <div key={c.feature} className="drow">
                  <span className={c.contribution > 0 ? "neg" : "pos"}>{c.contribution > 0 ? "+" : "-"}{Math.abs(c.contribution).toFixed(2)}</span>
                  <span>{c.label.toUpperCase()}</span>
                  <span className="r w">{Number.isInteger(c.value) ? c.value : c.value.toFixed(1)}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="panel p-alerts" id="p3">
          <h2><span className="fk">3</span>ALERTS · last 24h</h2>
          <table className="mon">
            <thead><tr><th>TIME</th><th>TYPE</th><th>WHERE</th><th className="r">OBS</th><th className="r">EXP</th><th className="r">SEV</th></tr></thead>
            <tbody>
              {anoms.slice(0, 16).map((a) => (
                <tr key={a.id} onClick={() => setSel(a.area_id)}>
                  <td className="dim">{t24(a.window_end)}</td>
                  <td className={`k-${a.kind}`}>{KIND[a.kind]}</td>
                  <td className="w">{a.kind === "crowd_anomaly" ? a.unit : a.level === "cell" ? `${a.area_id}/${a.unit.toUpperCase()}` : `AREA ${a.area_id}`}</td>
                  <td className="r">{a.observed ?? "-"}</td>
                  <td className="r dim">{a.expected ?? "-"}</td>
                  <td className="r" style={{ color: a.severity >= 6 ? "#ff4d4d" : "#ffb000" }}>{a.severity.toFixed(1)}</td>
                </tr>
              ))}
              {anoms.length === 0 && <tr><td colSpan={6} className="dim">NO ANOMALIES</td></tr>}
            </tbody>
          </table>
        </section>

        <Investigator onArea={setSel} command={ask} />
        <NewsPanel area={sel} refreshKey={updated?.getTime() ?? 0} />
        <GraphPanel area={sel} />
      </main>
      <footer>SIMULATED DATA OVER REAL PUNE LOCALITIES · NO REAL INCIDENTS, PEOPLE OR ORGANISATIONS · SCORES DESCRIBE AREAS, NOT INDIVIDUALS · LAST REFRESH {updated ? t24(updated) : "--:--"}</footer>
    </div>
  );
}
