import { useEffect, useRef } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import type { AreaProps, Camera, FC, IncidentProps, Anomaly } from "../api";

const TOKEN = import.meta.env.VITE_MAPBOX_TOKEN as string | undefined;

type Props = {
  areas: FC<AreaProps> | null;
  incidents: FC<IncidentProps> | null;
  cameras: Camera[];
  anomalies: Anomaly[];
  selected: string | null;
  onSelect: (areaId: string) => void;
};

const empty = { type: "FeatureCollection", features: [] } as const;

export default function CityMap({ areas, incidents, cameras, anomalies, selected, onSelect }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<mapboxgl.Map | null>(null);
  const ready = useRef(false);
  const selectRef = useRef(onSelect);
  selectRef.current = onSelect;

  useEffect(() => {
    if (!TOKEN || !box.current) return;
    mapboxgl.accessToken = TOKEN;
    const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const m = new mapboxgl.Map({
      container: box.current,
      style: dark ? "mapbox://styles/mapbox/dark-v11" : "mapbox://styles/mapbox/light-v11",
      center: [73.81, 18.57],
      zoom: 11.4,
    });
    map.current = m;
    m.addControl(new mapboxgl.NavigationControl({ showCompass: false }), "top-right");
    m.on("load", () => {
      m.addSource("areas", { type: "geojson", data: empty as any });
      m.addSource("incidents", { type: "geojson", data: empty as any });
      m.addSource("cameras", { type: "geojson", data: empty as any });
      m.addLayer({ id: "area-fill", type: "fill", source: "areas",
        paint: { "fill-color": ["get", "color"], "fill-opacity": ["case", ["get", "selected"], 0.35, 0.18] } });
      m.addLayer({ id: "area-line", type: "line", source: "areas",
        paint: { "line-color": ["get", "color"], "line-width": ["case", ["get", "selected"], 4, 1.5] } });
      m.addLayer({ id: "heat", type: "heatmap", source: "incidents", maxzoom: 15,
        paint: {
          "heatmap-weight": ["get", "severity"], "heatmap-radius": 22, "heatmap-opacity": 0.6,
          "heatmap-color": ["interpolate", ["linear"], ["heatmap-density"], 0, "rgba(0,0,0,0)", 0.3, "#f6c177", 0.7, "#f28c28", 1, "#e4002b"],
        } });
      m.addLayer({ id: "incident-pts", type: "circle", source: "incidents", minzoom: 13,
        paint: { "circle-radius": 4, "circle-color": "#e4002b", "circle-stroke-color": "#fff", "circle-stroke-width": 1 } });
      m.addLayer({ id: "cams", type: "circle", source: "cameras",
        paint: { "circle-radius": 8, "circle-color": ["case", ["get", "alert"], "#e4002b", "#111"], "circle-stroke-color": "#fff", "circle-stroke-width": 2 } });
      m.addLayer({ id: "area-label", type: "symbol", source: "areas",
        layout: { "text-field": ["concat", "Area ", ["get", "id"], "\n", ["get", "name"]], "text-size": 13, "text-font": ["DIN Pro Medium", "Arial Unicode MS Regular"] },
        paint: { "text-color": dark ? "#fff" : "#111", "text-halo-color": dark ? "#000" : "#fff", "text-halo-width": 1.5 } });
      m.on("click", "area-fill", (e) => { const id = (e.features?.[0] as any)?.properties?.id; if (id) selectRef.current(id); });
      m.on("mouseenter", "area-fill", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "area-fill", () => (m.getCanvas().style.cursor = ""));
      m.on("click", "incident-pts", (e) => {
        const p = (e.features?.[0] as any)?.properties;
        if (p) new mapboxgl.Popup().setLngLat(e.lngLat).setHTML(`<b>${p.type}</b><br>${p.description}<br><small>${new Date(p.ts).toLocaleString()}</small>`).addTo(m);
      });
      ready.current = true;
      m.fire("data-refresh" as any);
    });
    return () => { m.remove(); map.current = null; ready.current = false; };
  }, []);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    const apply = () => {
      if (!ready.current) return;
      if (areas) {
        (m.getSource("areas") as mapboxgl.GeoJSONSource).setData({
          ...areas,
          features: areas.features.map((f) => ({ ...f, properties: { ...f.properties, color: colorFor(f.properties.risk), selected: f.properties.id === selected } })),
        } as any);
      }
      if (incidents) (m.getSource("incidents") as mapboxgl.GeoJSONSource).setData(incidents as any);
      const alertCams = new Set(anomalies.filter((a) => a.kind === "crowd_anomaly").map((a) => a.unit));
      (m.getSource("cameras") as mapboxgl.GeoJSONSource).setData({
        type: "FeatureCollection",
        features: cameras.map((c) => ({ type: "Feature", geometry: { type: "Point", coordinates: [c.lon, c.lat] }, properties: { ...c, alert: alertCams.has(c.camera_id) } })),
      } as any);
    };
    apply();
    m.on("data-refresh" as any, apply);
    return () => { m.off("data-refresh" as any, apply); };
  }, [areas, incidents, cameras, anomalies, selected]);

  if (!TOKEN)
    return (
      <div className="map nomap">
        <p><b>Map needs a Mapbox token.</b> Get a free one at account.mapbox.com, put it in <code>.env</code> as <code>MAPBOX_TOKEN</code>, and restart the frontend. Everything else on the dashboard works without it.</p>
        <div className="areagrid">
          {areas?.features.map((f) => (
            <button key={f.properties.id} onClick={() => onSelect(f.properties.id)} className={f.properties.id === selected ? "on" : ""}
              style={{ borderColor: colorFor(f.properties.risk) }}>
              <b>Area {f.properties.id}</b> {f.properties.name}<small>{f.properties.incidents_24h} incidents / 24h</small>
            </button>
          ))}
        </div>
      </div>
    );
  return <div ref={box} className="map" />;
}

function colorFor(s: number | null) {
  return s == null ? "#9a9a9a" : s >= 0.6 ? "#e4002b" : s >= 0.3 ? "#f28c28" : "#2f7d4f";
}
