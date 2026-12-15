import { useState } from "react";
import { api, type Investigation } from "../api";

const SUGGESTIONS = ["Why is Area A showing elevated risk?", "What is happening at Station Road?", "Is Hillview at risk tonight?"];

/** Renders **bold** and [E3] citations; citations jump to the evidence card. */
function Rich({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|\[E\d+\])/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") ? <b key={i}>{p.slice(2, -2)}</b>
        : /^\[E\d+\]$/.test(p) ? <a key={i} className="cite" href={`#ev-${p.slice(1, -1)}`}>{p.slice(1, -1)}</a>
        : <span key={i}>{p}</span>)}
    </>
  );
}

export default function Investigator({ onArea }: { onArea: (id: string) => void }) {
  const [q, setQ] = useState(SUGGESTIONS[0]);
  const [res, setRes] = useState<Investigation | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const ask = async (question: string) => {
    setBusy(true); setErr(""); setQ(question);
    try {
      const r = await api.investigate(question);
      setRes(r);
      if (r.area) onArea(r.area.id);
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  return (
    <section className="panel inv">
      <h2>AI investigator</h2>
      <form onSubmit={(e) => { e.preventDefault(); if (q.trim()) ask(q); }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask why an area is flagged…" aria-label="Question" />
        <button disabled={busy}>{busy ? "Investigating…" : "Ask"}</button>
      </form>
      <div className="chips">{SUGGESTIONS.map((s) => <button key={s} onClick={() => ask(s)}>{s}</button>)}</div>
      {err && <p className="err">{err}</p>}
      {res && (
        <>
          <div className="answer">{res.answer.split(/\n\n+/).map((para, i) => <p key={i}><Rich text={para} /></p>)}</div>
          <h3>Evidence <small>{res.evidence.length} items · {res.mode === "llm" ? "LLM narrative" : "template narrative"}</small></h3>
          <ol className="evidence">
            {res.evidence.map((e) => (
              <li key={e.id} id={`ev-${e.id}`}>
                <span className="eid">{e.id}</span>
                <div><small>{e.source}</small><p>{e.summary}</p></div>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}
