import { useEffect, useState } from "react";
import { api, type Post } from "../api";

const LABEL: Record<string, string> = { unrest: "Unrest", crime_concern: "Crime concern", civic_complaint: "Civic", event_info: "Event", neutral: "Neutral" };

/** Highest-tension classified posts for the selected area. */
export default function NewsPanel({ area, refreshKey }: { area: string | null; refreshKey: number }) {
  const [posts, setPosts] = useState<Post[]>([]);
  useEffect(() => {
    if (!area) return;
    api.news(area).then(setPosts).catch(() => setPosts([]));
  }, [area, refreshKey]);

  return (
    <section className="panel">
      <h2>Social signals {area && <span className="muted">· Area {area}, 12 h</span>}</h2>
      {posts.length === 0 && <p className="muted">No tense posts in this area.</p>}
      <ul className="posts">
        {posts.slice(0, 8).map((p) => (
          <li key={p.id}>
            <span className={`tag t-${p.label}`}>{LABEL[p.label] ?? p.label}</span>
            <p>{p.text}</p>
            <small>{p.source} · {new Date(p.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} · {(p.confidence * 100).toFixed(0)}% confident</small>
          </li>
        ))}
      </ul>
    </section>
  );
}
