import { useEffect, useState } from "react";
import { api, type Feed, type LabelStats, type Post, type RealPost } from "../api";

const LABEL: Record<string, string> = { unrest: "UNREST", crime_concern: "CRIME", civic_complaint: "CIVIC", event_info: "EVENT", neutral: "NEUTRAL" };
const KEYS: [string, string][] = [["N", "neutral"], ["C", "civic_complaint"], ["E", "event_info"], ["K", "crime_concern"], ["U", "unrest"]];
const hhmm = (s: string) => new Date(s).toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });

/** Panel 5. SIM: simulated posts behind the risk model. REAL: live Pune headlines (RSS) that
 *  you label with one click; the labels retrain the classifier (TRAIN NLP in the command bar). */
export default function NewsPanel({ area, refreshKey }: { area: string | null; refreshKey: number }) {
  const [tab, setTab] = useState<"real" | "sim">("real");
  const [scope, setScope] = useState<"all" | "area">("all");
  const [todo, setTodo] = useState(false);
  const [posts, setPosts] = useState<Post[]>([]);
  const [real, setReal] = useState<RealPost[]>([]);
  const [feeds, setFeeds] = useState<Feed[]>([]);
  const [stats, setStats] = useState<LabelStats | null>(null);

  useEffect(() => {
    if (tab === "sim") { if (area) api.news(area).then(setPosts).catch(() => setPosts([])); return; }
    api.realNews(scope === "area" ? area : null, todo).then(setReal).catch(() => setReal([]));
    api.feeds().then(setFeeds).catch(() => {});
    api.labelStats().then(setStats).catch(() => {});
  }, [tab, scope, todo, area, refreshKey]);

  const label = async (p: RealPost, l: string) => {
    setReal((rs) => (todo ? rs.filter((r) => r.id !== p.id) : rs.map((r) => (r.id === p.id ? { ...r, human_label: l } : r))));
    try { setStats(await api.label(p.id, l)); } catch { /* keep UI responsive; next refresh shows truth */ }
  };
  const okFeeds = feeds.filter((f) => f.ok).length;

  return (
    <section className="panel p-social" id="p5">
      <h2><span className="fk">5</span>NEWS
        <span className="seg">
          <button className={tab === "real" ? "on" : ""} onClick={() => setTab("real")}>REAL</button>
          <button className={tab === "sim" ? "on" : ""} onClick={() => setTab("sim")}>SIM</button>
        </span>
      </h2>

      {tab === "real" ? (
        <>
          <div className="newsbar">
            <span className="seg">
              <button className={scope === "all" ? "on" : ""} onClick={() => setScope("all")}>ALL PUNE</button>
              <button className={scope === "area" ? "on" : ""} onClick={() => setScope("area")}>AREA {area ?? "-"}</button>
            </span>
            <span className="seg"><button className={todo ? "on" : ""} onClick={() => setTodo((t) => !t)}>UNLABELLED ONLY</button></span>
            <span className="dim">FEEDS {okFeeds}/{feeds.length} OK · LABELLED {stats?.labelled ?? 0}/{stats?.real_headlines ?? 0}</span>
          </div>
          {real.length === 0 && <p className="muted">{feeds.length === 0 ? "WAITING FOR THE FIRST RSS POLL (NEWS SERVICE)…" : "NO HEADLINES IN THIS VIEW."}</p>}
          <ul className="real">
            {real.slice(0, 40).map((p) => (
              <li key={p.id}>
                <div className="rh">
                  <span className="nt">{hhmm(p.ts)}</span>
                  <a className="nx" href={p.link} target="_blank" rel="noreferrer" title={p.summary ?? ""}>{p.text}</a>
                </div>
                <div className="rm">
                  <span className="dim">{p.outlet}{p.area_id ? ` · AREA ${p.area_id}${p.matched ? ` (${p.matched})` : ""}` : " · CITY-WIDE"}</span>
                  <span className={`tag t-${p.human_label ?? p.predicted}`}>{p.human_label ? "✓ " : ""}{LABEL[p.human_label ?? p.predicted]}{p.human_label ? "" : ` ${(p.confidence * 100).toFixed(0)}`}</span>
                  <span className="lbl">
                    {KEYS.map(([k, l]) => (
                      <button key={k} className={p.human_label === l ? "on" : ""} title={LABEL[l]} onClick={() => label(p, l)}>{k}</button>
                    ))}
                  </span>
                </div>
              </li>
            ))}
          </ul>
          <div className="foot">REAL HEADLINES VIA PUBLIC RSS · LINKS OPEN THE PUBLISHER · N=NEUTRAL C=CIVIC E=EVENT K=CRIME U=UNREST · TYPE "TRAIN NLP" TO RETRAIN</div>
        </>
      ) : (
        <>
          {posts.length === 0 && <p className="muted">No tense simulated posts in this area.</p>}
          <ul className="posts">
            {posts.slice(0, 8).map((p) => (
              <li key={p.id}>
                <span className="nt">{new Date(p.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false })}</span>
                <span className={`tag t-${p.label}`}>{LABEL[p.label] ?? p.label}</span>
                <span className="nx">{p.text}</span>
                <span className="nc">{p.source === "news" ? "NWS" : "SOC"} {(p.confidence * 100).toFixed(0)}</span>
              </li>
            ))}
          </ul>
          <div className="foot">SIMULATED POSTS · THESE FEED THE RISK MODEL; REAL HEADLINES NEVER DO</div>
        </>
      )}
    </section>
  );
}
