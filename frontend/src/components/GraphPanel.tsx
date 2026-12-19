import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { api, type GraphData } from "../api";

const COLORS: Record<string, string> = { area: "#ffffff", incident: "#5a4a2a", entity: "#ff4d4d", event: "#ffb000" };

export default function GraphPanel({ area }: { area: string | null }) {
  const [data, setData] = useState<GraphData | null>(null);
  const [hours, setHours] = useState(48);
  const wrap = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);

  useEffect(() => {
    if (!area) return;
    api.graph(area, hours).then(setData).catch(() => setData(null));
  }, [area, hours]);

  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    if (wrap.current) ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);

  const top = useMemo(
    () => (data?.nodes ?? []).filter((n) => n.group === "entity" && n.degree >= 2).sort((a, b) => b.degree - a.degree).slice(0, 6),
    [data],
  );

  return (
    <section className="panel p-graph" id="p6">
      <div className="ph">
        <h2><span className="fk">6</span>LINK · relationship map {area && <span>AREA {area}</span>}</h2>
        <select value={hours} onChange={(e) => setHours(+e.target.value)} aria-label="Time window">
          <option value={24}>24 h</option><option value={48}>48 h</option><option value={72}>72 h</option>
        </select>
      </div>
      <p className="muted">Incidents (grey) linked to vehicles and groups (red) and events (orange). Large red nodes are actors that recur across incidents.</p>
      {top.length > 0 && (
        <p className="recurring">Recurring: {top.map((n) => <b key={n.id}>{n.label} ×{n.degree}</b>)}</p>
      )}
      <div ref={wrap} className="graphbox">
        {!area ? <p className="muted">Select an area on the map.</p>
          : data && data.nodes.length ? (
            <ForceGraph2D
              graphData={data as any}
              width={w}
              height={380}
              nodeRelSize={4}
              nodeVal={(n: any) => (n.group === "incident" ? 1 : n.group === "area" ? 6 : 1 + n.degree * 1.5)}
              nodeColor={(n: any) => COLORS[n.group] ?? "#888"}
              nodeLabel={(n: any) => `${n.group}: ${n.label}${n.kind ? ` (${n.kind})` : ""}${n.degree ? ` · ${n.degree} links` : ""}`}
              linkColor={() => "rgba(255,176,0,0.18)"}
              cooldownTicks={120}
              nodeCanvasObjectMode={() => "after"}
              nodeCanvasObject={(n: any, ctx, scale) => {
                if (n.group === "incident" || (n.group === "entity" && n.degree < 3)) return;
                ctx.font = `${11 / scale}px "IBM Plex Mono", monospace`;
                ctx.fillStyle = "#ffb000";
                ctx.fillText(n.group === "area" ? `Area ${n.id}` : n.label, n.x + 6 / scale, n.y + 4 / scale);
              }}
            />
          ) : <p className="muted">No incidents in this window yet.</p>}
      </div>
    </section>
  );
}
