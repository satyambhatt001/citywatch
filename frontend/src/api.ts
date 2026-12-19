export type FC<P> = { type: "FeatureCollection"; features: { type: "Feature"; geometry: any; properties: P }[] };

export type AreaProps = { id: string; name: string; profile: string; risk: number | null; incidents_24h: number; rows: [number, number]; cols: [number, number]; landmark: string };
export type CityInfo = { name: string; rows: number; cols: number; center: [number, number]; cameras: Record<string, [number, number]>; simulated: boolean };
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
export type RealPost = { id: string; ts: string; area_id: string | null; text: string; summary: string | null; link: string; outlet: string;
  matched: string | null; predicted: string; confidence: number; tension: number; human_label: string | null };
export type Feed = { url: string; ok: boolean; items: number; last_error: string | null; checked_at: string };
export type LabelStats = { labelled: number; real_headlines: number; by_label: Record<string, number> };
export type ModelInfo = { trained: boolean; version?: string; metrics?: Record<string, { auc: number | null; avg_precision: number | null }> };

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`/api${path}`);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

export const api = {
  city: () => get<CityInfo>("/city"),
  areas: () => get<FC<AreaProps>>("/areas"),
  incidents: (hours = 24) => get<FC<IncidentProps>>(`/incidents?hours=${hours}`),
  anomalies: (hours = 24) => get<Anomaly[]>(`/anomalies?hours=${hours}`),
  risk: () => get<Risk[]>("/risk"),
  crowd: () => get<Camera[]>("/crowd"),
  model: () => get<ModelInfo>("/model"),
  news: (area: string, hours = 12) => get<Post[]>(`/news?area=${area}&hours=${hours}&min_tension=0.3`),
  realNews: (area?: string | null, unlabeled = false) =>
    get<RealPost[]>(`/news/real?hours=168&limit=80${area ? `&area=${area}` : ""}${unlabeled ? "&unlabeled=true" : ""}`),
  feeds: () => get<Feed[]>("/news/feeds"),
  labelStats: () => get<LabelStats>("/news/labels"),
  label: async (id: string, label: string): Promise<LabelStats> => {
    const r = await fetch(`/api/news/${id}/label`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }) });
    if (!r.ok) throw new Error("label failed"); return r.json();
  },
  trainNlp: async () => { const r = await fetch("/api/admin/train-nlp", { method: "POST" }); const j = await r.json(); if (!r.ok) throw new Error(j.detail ?? "train failed"); return j; },
  graph: (area: string, hours = 48) => get<GraphData>(`/graph/area/${area}?hours=${hours}`),
  scan: async () => { const r = await fetch("/api/admin/scan", { method: "POST" }); if (!r.ok) throw new Error("scan failed"); return r.json(); },
  train: async () => { const r = await fetch("/api/admin/train", { method: "POST" }); if (!r.ok) throw new Error("train failed"); return r.json(); },
  investigate: async (question: string): Promise<Investigation> => {
    const r = await fetch("/api/investigate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    if (!r.ok) throw new Error(`investigate: ${r.status}`);
    return r.json();
  },
};

// thresholds match the tuned alert threshold (app/ml/tuned.json: 0.30)
export const riskColor = (s: number | null | undefined) =>
  s == null ? "#9a9a9a" : s >= 0.6 ? "#ff4d4d" : s >= 0.3 ? "#ffb000" : "#4af626";

export const riskLabel = (s: number | null | undefined) =>
  s == null ? "no score" : s >= 0.6 ? "high" : s >= 0.3 ? "elevated" : "normal";
