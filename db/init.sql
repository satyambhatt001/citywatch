CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS areas (
    id      text PRIMARY KEY,
    name    text NOT NULL,
    profile text NOT NULL,
    geom    geometry(Polygon, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id             text PRIMARY KEY,
    name           text NOT NULL,
    kind           text NOT NULL,
    area_id        text REFERENCES areas(id),
    start_ts       timestamptz NOT NULL,
    end_ts         timestamptz NOT NULL,
    expected_crowd int,
    geom           geometry(Point, 4326)
);

CREATE TABLE IF NOT EXISTS incidents (
    id          text PRIMARY KEY,
    ts          timestamptz NOT NULL,
    type        text NOT NULL,
    area_id     text REFERENCES areas(id),
    cell_id     text NOT NULL,
    severity    int NOT NULL,
    description text,
    entities    jsonb NOT NULL DEFAULT '[]',
    event_id    text,
    geom        geometry(Point, 4326) NOT NULL
);
CREATE INDEX IF NOT EXISTS incidents_geom_idx ON incidents USING gist (geom);
CREATE INDEX IF NOT EXISTS incidents_area_ts_idx ON incidents (area_id, ts);
CREATE INDEX IF NOT EXISTS incidents_ts_idx ON incidents (ts);

CREATE TABLE IF NOT EXISTS crowd_observations (
    id           bigserial PRIMARY KEY,
    ts           timestamptz NOT NULL,
    camera_id    text NOT NULL,
    area_id      text REFERENCES areas(id),
    cell_id      text,
    person_count int NOT NULL,
    density      real,
    flow_mag     real,
    flow_entropy real,
    source       text NOT NULL DEFAULT 'vision',  -- 'vision' (YOLOv8) or 'simulated'
    geom         geometry(Point, 4326)
);
CREATE INDEX IF NOT EXISTS crowd_cam_ts_idx ON crowd_observations (camera_id, ts);

-- Output of the detectors. One row per (kind, unit, window_end) so re-scans are idempotent.
CREATE TABLE IF NOT EXISTS anomalies (
    id           bigserial PRIMARY KEY,
    detected_at  timestamptz NOT NULL DEFAULT now(),
    kind         text NOT NULL,          -- incident_spike | crowd_anomaly
    level        text NOT NULL,          -- area | cell | camera
    unit         text NOT NULL,          -- area id, cell id or camera id
    area_id      text REFERENCES areas(id),
    window_start timestamptz,
    window_end   timestamptz NOT NULL,
    observed     real,
    expected     real,
    p_value      double precision,
    severity     real NOT NULL,
    details      jsonb NOT NULL DEFAULT '{}',
    UNIQUE (kind, unit, window_end)
);
CREATE INDEX IF NOT EXISTS anomalies_area_idx ON anomalies (area_id, window_end DESC);

CREATE TABLE IF NOT EXISTS risk_scores (
    id            bigserial PRIMARY KEY,
    scored_at     timestamptz NOT NULL DEFAULT now(),
    area_id       text REFERENCES areas(id),
    score         real NOT NULL,
    contributions jsonb NOT NULL,
    model_version text
);
CREATE INDEX IF NOT EXISTS risk_area_idx ON risk_scores (area_id, scored_at DESC);

-- Local news and social posts, classified on ingest (label/tension from app.nlp.classifier)
CREATE TABLE IF NOT EXISTS news_posts (
    id         text PRIMARY KEY,
    ts         timestamptz NOT NULL,
    source     text NOT NULL,           -- news | social
    area_id    text REFERENCES areas(id),
    text       text NOT NULL,
    label      text NOT NULL,           -- neutral | civic_complaint | event_info | crime_concern | unrest
    confidence real NOT NULL,
    tension    real NOT NULL,           -- expected tension weight under the class probabilities
    probs      jsonb NOT NULL,
    real       boolean NOT NULL DEFAULT false, -- true = real headline from an RSS feed; false = simulated post
    link       text,                    -- real only: publisher URL (we keep headlines, never articles)
    outlet     text,
    summary    text,                    -- real only: feed summary, <= 280 chars
    matched    text                     -- real only: the locality phrase that placed it (NULL area = city-wide)
);
CREATE INDEX IF NOT EXISTS news_area_ts_idx ON news_posts (area_id, ts);
CREATE INDEX IF NOT EXISTS news_real_ts_idx ON news_posts (real, ts DESC);

-- Human labels on real headlines: training data for the classifier (see POST /admin/train-nlp)
CREATE TABLE IF NOT EXISTS news_labels (
    post_id    text PRIMARY KEY REFERENCES news_posts(id),
    label      text NOT NULL,
    labeled_at timestamptz NOT NULL DEFAULT now()
);

-- Health of each RSS feed, written by the news ingest service
CREATE TABLE IF NOT EXISTS news_feeds (
    url        text PRIMARY KEY,
    ok         boolean NOT NULL,
    items      int NOT NULL DEFAULT 0,
    last_error text,
    checked_at timestamptz NOT NULL,
    last_ok_at timestamptz
);
