import { useCallback, useEffect, useState } from "react";
import { api, riskColor, riskLabel, type Anomaly, type AreaProps, type Camera, type FC, type IncidentProps, type ModelInfo, type Risk } from "./api";
import CityMap from "./components/CityMap";
import GraphPanel from "./components/GraphPanel";
import Investigator from "./components/Investigator";
import NewsPanel from "./components/NewsPanel";

const REFRESH_MS = 15000;

export default function App() {
  const [areas, setAreas] = useState<FC<AreaProps> | null>(null);
  const [incidents, setIncidents] = useState<FC<IncidentProps> | null>(null);
  const [anoms, setAnoms] = useState<Anomaly[]>([]);
  const [risk, setRisk] = useState<Risk[]>([]);
  const [cams, setCams] = useState<Camera[]>([]);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState("");
  const [updated, setUpdated] = useState<Date | null>(null);

  const load = useCallback(async () => {
    try {
      const [a, i, an, r, c, m] = await Promise.all([api.areas(), api.incidents(24), api.anomalies(24), api.risk(), api.crowd(), api.model()]);
      setAreas(a); setIncidents(i); setAnoms(an); setRisk(r); setCams(c); setModel(m); setErr(""); setUpdated(new Date());
      setSel((s) => s ?? r[0]?.area_id ?? "A");
    } catch (e) {
      setErr("Can't reach the API yet. If you just ran docker compose up, the services may still be starting.");
    }
  }, []);

  useEffect(() => { load(); const t = setInterval(load, REFRESH_MS); return () => clearInterval(t); }, [load]);

  const total = incidents?.features.length ?? 0;
  const spikes = anoms.filter((a) => a.kind === "incident_spike");
  const crowd = anoms.filter((a) => a.kind === "crowd_anomaly");
  const tension = anoms.filter((a) => a.kind === "tension_surge");
  const top = risk[0];
  const auc = model?.metrics?.ensemble?.auc;

  return (
    <div className="app">
      <header>
        <div>
          <h1>City intelligence</h1>
          <p className="muted">Simulated city · live from Kafka · {updated ? `updated ${updated.toLocaleTimeString()}` : "connecting…"}</p>
        </div>
        <div className="kpis">
          <div><b>{total}</b><span>incidents, 24 h</span></div>
          <div className={spikes.length ? "hot" : ""}><b>{spikes.length}</b><span>spikes detected</span></div>
          <div className={crowd.length ? "hot" : ""}><b>{crowd.length}</b><span>crowd alerts</span></div>
          <div className={tension.length ? "hot" : ""}><b>{tension.length}</b><span>social tension surges</span></div>
          <div><b style={{ color: riskColor(top?.score) }}>{top ? `Area ${top.area_id}` : "–"}</b><span>highest risk{top ? ` · ${top.score.toFixed(2)}` : ""}</span></div>
          <div><b>{auc != null ? auc.toFixed(2) : model?.trained === false ? "training" : "–"}</b><span>model AUC (test)</span></div>
        </div>
      </header>
      {err && <p className="banner">{err}</p>}

      <main>
        <div className="left">
          <CityMap areas={areas} incidents={incidents} cameras={cams} anomalies={anoms} selected={sel} onSelect={setSel} />
          <GraphPanel area={sel} />
        </div>

        <div className="right">
          <section className="panel">
            <h2>Chance of an alert, next 12 h</h2>
            <p className="muted">Probability the spike detector flags the area. Calibrated: 0.30 means about a 30% chance.</p>
            {risk.length === 0 && <p className="muted">The model trains automatically once enough history has been ingested (about a minute after startup).</p>}
            {risk.map((r) => (
              <button key={r.area_id} className={`riskrow ${sel === r.area_id ? "on" : ""}`} onClick={() => setSel(r.area_id)}>
                <span className="rname">Area {r.area_id} <small>{areas?.features.find((f) => f.properties.id === r.area_id)?.properties.name}</small></span>
                <span className="track"><i style={{ width: `${r.score * 100}%`, background: riskColor(r.score) }} /></span>
                <b style={{ color: riskColor(r.score) }}>{r.score.toFixed(2)}</b>
                {sel === r.area_id && (
                  <span className="drivers">
                    {r.contributions.alert ? "alert" : riskLabel(r.score)} · top factors:{" "}
                    {r.contributions.contributions.slice(0, 3).map((c) => (
                      <em key={c.feature} className={c.contribution > 0 ? "up" : "down"}>{c.contribution > 0 ? "▲" : "▼"} {c.label} ({c.value})</em>
                    ))}
                  </span>
                )}
              </button>
            ))}
          </section>

          <Investigator onArea={setSel} />

          <NewsPanel area={sel} refreshKey={updated?.getTime() ?? 0} />

          <section className="panel">
            <h2>Alerts, last 24 h</h2>
            {anoms.length === 0 && <p className="muted">No anomalies yet.</p>}
            <ul className="alerts">
              {anoms.slice(0, 12).map((a) => (
                <li key={a.id} onClick={() => setSel(a.area_id)}>
                  <span className={`sev s${Math.min(3, Math.ceil(a.severity / 3))}`}>{a.severity.toFixed(1)}</span>
                  <div>
                    <b>{a.kind === "incident_spike" ? `Incident spike · ${a.level === "area" ? `Area ${a.unit}` : `cell ${a.unit} (Area ${a.area_id})`}`
                      : a.kind === "tension_surge" ? `Social tension surge · Area ${a.area_id}` : `Crowd anomaly · ${a.unit}`}</b>
                    <small>
                      {a.kind !== "crowd_anomaly"
                        ? `${a.observed} vs ~${a.expected} usual in ${a.details.window_hours ?? 6} h${a.details.drivers?.length ? ` · ${a.details.drivers.slice(0, 2).map((d) => d.type.replace("_", " ")).join(", ")}` : ""}`
                        : `${a.details.person_count} people · ${a.details.count_z} σ above normal`}
                      {" · "}{new Date(a.window_end).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                    </small>
                  </div>
                </li>
              ))}
            </ul>
          </section>
        </div>
      </main>
      <footer className="muted">All data is simulated. Scores describe patterns in reported incidents for areas, not individuals.</footer>
    </div>
  );
}
