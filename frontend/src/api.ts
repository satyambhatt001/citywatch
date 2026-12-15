export type FC<P> = { type: "FeatureCollection"; features: { type: "Feature"; geometry: any; properties: P }[] };

export type AreaProps = { id: string; name: string; profile: string; risk: number | null; incidents_24h: number };
export type IncidentProps = { id: string; ts: string; type: string; area_id: string; severity: number; description: string };

export type Anomaly = {
  id: number; kind: "incident_spike" | "crowd_anomaly" | "tension_surge"; level: string; unit: string; area_id: string;
  window_end: string; observed: number | null; expected: number | null; p_value: number | null; severity: number;
  details: { drivers?: { type: string; observed: number; expected: number }[]; window_hours?: number; count_z?: number; person_count?: number };
};

export type Contribution = { feature: string; label: string; value: number; contribution: number };
export type Risk = { area_id: string; score: number; scored_at: string; contributions: { contributions: Contribution[]; xgb_score: number; rf_score: number; alert?: boolean } };

export type Evidence = { id: string; source: string; summary: string; data: unknown };
export type Investigation = { area: { id: string; name: string } | null; answer: string; mode?: string; evidence: Evidence[] };

export type GraphData = { nodes: { id: string; group: string; label: string; kind?: string; degree: number }[]; links: { source: string; target: string }[] };
export type Camera = { camera_id: string; area_id: string; person_count: number; lon: number; lat: number; source: string };
export type Post = { id: string; ts: string; source: string; area_id: string; text: string; label: string; confidence: number; tension: number };
export type ModelInfo = { trained: boolean; version?: string; metrics?: Record<string, { auc: number | null; avg_precision: number | null }> };

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`/api${path}`);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

export const api = {
  areas: () => get<FC<AreaProps>>("/areas"),
  incidents: (hours = 24) => get<FC<IncidentProps>>(`/incidents?hours=${hours}`),
  anomalies: (hours = 24) => get<Anomaly[]>(`/anomalies?hours=${hours}`),
  risk: () => get<Risk[]>("/risk"),
  crowd: () => get<Camera[]>("/crowd"),
  model: () => get<ModelInfo>("/model"),
  news: (area: string, hours = 12) => get<Post[]>(`/news?area=${area}&hours=${hours}&min_tension=0.3`),
  graph: (area: string, hours = 48) => get<GraphData>(`/graph/area/${area}?hours=${hours}`),
  investigate: async (question: string): Promise<Investigation> => {
    const r = await fetch("/api/investigate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    if (!r.ok) throw new Error(`investigate: ${r.status}`);
    return r.json();
  },
};

// thresholds match the tuned alert threshold (app/ml/tuned.json: 0.30)
export const riskColor = (s: number | null | undefined) =>
  s == null ? "#9a9a9a" : s >= 0.6 ? "#e4002b" : s >= 0.3 ? "#f28c28" : "#2f7d4f";

export const riskLabel = (s: number | null | undefined) =>
  s == null ? "no score" : s >= 0.6 ? "high" : s >= 0.3 ? "elevated" : "normal";
