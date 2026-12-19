import type { Anomaly, AreaProps, Camera, CityInfo, FC, IncidentProps } from "../api";
import { riskColor } from "../api";

const S = 60;

type Props = {
  city: CityInfo | null; areas: FC<AreaProps> | null; incidents: FC<IncidentProps> | null; cameras: Camera[];
  anomalies: Anomaly[]; selected: string | null; onSelect: (id: string) => void;
};

/** Sector view: the city's cell grid, drawn from /city and /areas (no map tiles needed). */
export default function CityGrid({ city, areas, incidents, anomalies, selected, onSelect }: Props) {
  if (!city || !areas) return <p className="dim" style={{ padding: 8 }}>LOADING GRID…</p>;
  const ROWS = city.rows, COLS = city.cols;
  const counts = new Map<string, number>();
  for (const f of incidents?.features ?? []) {
    const c = (f.properties as any).cell_id as string;
    counts.set(c, (counts.get(c) ?? 0) + 1);
  }
  const max = Math.max(1, ...counts.values());
  const hotCells = new Set(anomalies.filter((a) => a.kind === "incident_spike" && a.level === "cell").map((a) => a.unit));
  const alertCams = new Set(anomalies.filter((a) => a.kind === "crowd_anomaly").map((a) => a.unit));

  return (
    <svg className="citygrid" viewBox={`-2 -2 ${COLS * S + 4} ${ROWS * S + 4}`} role="img" aria-label={`Sector map of ${city.name}`}>
      {Array.from({ length: ROWS * COLS }, (_, i) => {
        const r = Math.floor(i / COLS), c = i % COLS, id = `r${r}c${c}`, n = counts.get(id) ?? 0;
        return (
          <g key={id}>
            <rect x={c * S + 1} y={r * S + 1} width={S - 2} height={S - 2} className="cell" style={{ fillOpacity: 0.03 + 0.6 * Math.sqrt(n / max) }} />
            {hotCells.has(id) && <rect x={c * S + 3} y={r * S + 3} width={S - 6} height={S - 6} className="hotcell" />}
            {n > 0 && <text x={c * S + S - 5} y={r * S + S - 6} className="cnt">{n}</text>}
          </g>
        );
      })}
      {areas.features.map(({ properties: p }) => {
        const x = p.cols[0] * S, y = p.rows[0] * S;
        const w = (p.cols[1] - p.cols[0] + 1) * S, h = (p.rows[1] - p.rows[0] + 1) * S;
        const col = riskColor(p.risk);
        return (
          <g key={p.id} className={`area ${selected === p.id ? "on" : ""}`} onClick={() => onSelect(p.id)}>
            <title>{p.name} · {p.landmark}</title>
            <rect x={x} y={y} width={w} height={h} style={{ stroke: col }} className="abox" />
            <rect x={x + 4} y={y + 4} width={Math.min(w - 8, 9 + 6.6 * (p.name.length + 2))} height={30} className="alabel" />
            <text x={x + 9} y={y + 16} className="aname">{p.id} {p.name}</text>
            <text x={x + 9} y={y + 29} className="ascore">{p.risk != null ? `${Math.round(p.risk * 100)}%` : "n/a"}</text>
          </g>
        );
      })}
      {Object.entries(city.cameras).map(([id, [r, c]]) => (
        <g key={id} className={`cam ${alertCams.has(id) ? "alert" : ""}`}>
          <circle cx={c * S + S / 2} cy={r * S + S / 2 + 8} r={5} />
          {alertCams.has(id) && <circle cx={c * S + S / 2} cy={r * S + S / 2 + 8} r={5} className="pulse" />}
          <title>{id}{alertCams.has(id) ? " · crowd anomaly" : ""}</title>
        </g>
      ))}
    </svg>
  );
}
