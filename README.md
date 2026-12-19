# Citywatch: City Intelligence Platform (Pune)

A real-time system that watches a simulated city's data streams, detects unusual patterns, predicts which areas are likely to see elevated incident levels, and explains *why* with evidence you can check.

It is not a chatbot or a CRUD app. Data flows through Kafka into PostGIS and Neo4j, statistical detectors and an ML model run continuously, and an investigator gathers evidence from every subsystem to answer questions such as *"Why is Area A showing elevated risk?"*

Every model and detector is **tuned against planted ground truth and evaluated on simulated cities it never saw**. The full results are in [Tuning results](#tuning-results).

```
 Simulator ─┐                       ┌─► PostGIS (incidents, events, crowd, news, anomalies, risk)
 (incidents,├─► Kafka ─► Consumer ──┤        ▲ news posts classified on ingest (TF-IDF or BERT)
  events,   │   topics              └─► Neo4j (Incident–Entity–Event–Area graph)
  news)     │   city.incidents                         │
 YOLOv8 ────┘   city.events                            ▼
 crowd monitor  city.crowd           FastAPI ── analysis loop (every 60 s)
                city.news              │        • spike detector (seasonal Poisson test)
                                       │        • social tension detector (same test on classified posts)
                                       │        • crowd anomaly detector (per-camera z-scores)
                                       │        • risk model (XGBoost + RF, calibrated, TreeSHAP)
                                       │        • AI investigator (evidence → cited answer)
                                       ▼
                         React + TypeScript + Mapbox dashboard
```

## Modules

| Module | What it does | How |
|---|---|---|
| **Crime spike detection** | Flags areas and 1 km cells where reported incidents are abnormally high, and says which incident types drive it | Compares the last 6 h and 24 h with the **same clock hours** over the previous 14 days. The baseline uses the median, so an ongoing spike doesn't inflate "normal". Poisson tail probability gives a p-value; severity = −log₁₀ p |
| **Risk prediction** | Calibrated probability that the spike detector will flag each area within the **next 12 hours** | 24 features per area per 6 h block: lags, seasonal baseline and ratio, trend, incident mix, severity, **recurring entities**, active events, crowd anomaly score, **news/social tension**. Uses a tuned XGBoost + Random Forest ensemble (weight 0.9/0.1), calibrated (Platt or isotonic depending on data size), with an alert at ≥ 0.30. Per-feature contributions come from XGBoost TreeSHAP |
| **News & social NLP** | Classifies local posts as neutral, civic complaint, event, crime concern or unrest, and detects surges in tension, often before incidents rise | TF-IDF (word + character n-grams, robust to Hinglish and typos) with logistic regression, tuned with Optuna. Works offline. Fine-tune BERT with `app/nlp/finetune_bert.py` and the platform switches to it automatically. A seasonal Poisson test on unrest and crime-concern posts gives "tension surge" alerts |
| **Knowledge graph** | Links incidents to locations, vehicles, groups and events. Surfaces actors that recur across incidents and whether they also appear in other areas | Neo4j: `(:Incident)-[:AT]->(:Cell)-[:IN]->(:Area)`, `(:Incident)-[:INVOLVES]->(:Entity)`, `(:Incident)-[:DURING]->(:Event)` |
| **Crowd anomaly (CV)** | Detects crowd surges and sudden dispersal in CCTV-style video | YOLOv8n person detection, Farneback optical flow (speed + direction entropy), and an adaptive per-camera EWMA baseline. Publishes readings to Kafka |
| **AI investigator** | Answers "why" questions with numbered evidence [E1], [E2] … from the model, detectors, database, graph and cameras | Deterministic evidence gathering. The narrative comes from a template, or from an LLM (if `ANTHROPIC_API_KEY` is set) that is restricted to the evidence and must cite it |

### The city: Pune and Pimpri-Chinchwad

The grid covers about 18.48–18.66 N and 73.72–73.90 E in ~2.2 km cells. It holds 14 real localities, each placed where it actually is:

```
 Ravet-Punawale │ Akurdi-Nigdi ─────────────── │ Bhosari
                │ Chinchwad    │ Pimpri        │
 Hinjewadi-Wakad│ Pimple Saudagar ──────────── │ Yerwada
                │ Aundh-Baner                  │
 Kothrud ─────────────────── │ Shivajinagar    │ Pune Station / KP
                             │ Peth Area       │ Camp
```

Incident types and time-of-day patterns follow each locality's character: commercial (Peth Area, Pimpri, Chinchwad, Camp), transit (Pune Station, Yerwada), tech (Hinjewadi), industrial (Bhosari MIDC), university (Shivajinagar, Akurdi-Nigdi) and residential. Posts mention real landmarks and roads, like Laxmi Road, Bhumkar chowk and Nashik Phata. The investigator understands them too: *"why is Laxmi Road flagged?"* resolves to the Peth Area.

### Real Pune news (live)

The **news** service polls public RSS feeds (Hindustan Times Pune, Indian Express Pune, Times of India Pune, Punekar News, Google News for Pune and PCMC) every 10 minutes. It keeps only the headline, a short summary and the link, never the article. Each headline is:

1. **placed** in a locality by matching real place names (Kothrud, Hinjawadi, Budhwar Peth…). The matcher is stricter than for simulated text: "relief camp" is not Camp, and "Pimpri-Chinchwad Municipal Corporation" is city-wide, not the Pimpri locality;
2. **classified** by the news model (neutral, civic complaint, event, crime concern, unrest);
3. shown in the dashboard's **NEWS → REAL** tab, linking out to the publisher.

**The labelling loop.** The classifier starts out trained on synthetic posts. On real headlines, label any of them with one key (N, C, E, K, U), then type `TRAIN NLP` in the command bar. It retrains with your labels up-weighted and reports the **cross-validated** macro-F1 on *real* headlines next to the synthetic-only model's score, so you can see what your labels are worth. Then it relabels every real headline. A few hundred labels also make a ready dataset for the BERT fine-tune (`finetune_bert.py --csv`).

**Real and simulated signals are never mixed.** The risk model, spike detector and tension detector run only on the simulated stream. Real headlines appear as their own evidence in the investigator, marked *"live Pune RSS, NOT simulated"*. A model can't learn from real news without real incidents to line it up against, and no Indian city publishes incident-level data, so the project doesn't pretend otherwise.

**First results (19 Dec 2026).** 190 real headlines from all five feeds. 154 unique ones were labelled (36 cross-outlet duplicates were skipped so they couldn't leak between CV folds). The labels are in [`data/real_headline_labels.csv`](data/real_headline_labels.csv). **They were produced by an LLM annotator (Claude) following written rules, not by a person**, and the file's `annotator` column says so. Spot-checking and correcting them in the REAL tab is the next step.

| On real headlines (4-fold CV) | Accuracy | Macro-F1 |
|---|---|---|
| Always "neutral" (majority baseline) | 0.617 | ~0.15 |
| Classifier trained on synthetic posts only | 0.279 | 0.273 |
| **+ 154 labelled real headlines** | **0.701** | **0.413** |

What this shows: the synthetic training data transfers badly to real news (worse than always guessing "neutral"), and a few hundred real labels fix much of that. Macro-F1 is still limited by how rare protests (5) and events (4) are in a week of Pune news. Real Pune coverage is 62% neutral, 19% crime, 13% civic, which is itself a useful finding about the stream.

Feed status is in the panel header (`FEEDS 4/5 OK`) and at `GET /news/feeds`. Change the feed list with `NEWS_FEEDS` in `.env`.

### What the simulator plants (so you can verify the system finds it)

* **An organised theft wave** in a commercial locality, running for the last 36 h and tied to a night market, with vehicles `VEH-0042` and `VEH-0107` and group `GRP-07` recurring across incidents.
* **A bus-fare protest** at a transit or university locality from 5 h ago, with more disturbances and a crowd surge on that area's camera. Mobilisation posts ("sab log kal … pe milo") start about 10 h **before** it.
* About 18 past episodes scattered through history, which give the risk model examples to learn from.

**Which localities get the live episodes rotates on every run** (pass `--seed` to fix it). So no real area is permanently cast as the trouble spot, and the system has to *find* the episodes; there is no hard-coded answer. If it works, the two episode localities top the dashboard, and the investigator explains them with evidence.

> **Everything is simulated.** The localities are real, but every incident, post, group and vehicle is invented, and no real organisation is named in any episode. The dashboard carries a `SIMULATED` tag so screenshots can't be mistaken for real crime data.

## Run it

Requirements: Docker with about 4 GB of free RAM.

```bash
cp .env.example .env          # add a free Mapbox token (account.mapbox.com) for the map
docker compose up --build
```

| URL | |
|---|---|
| http://localhost:5173 | Dashboard |
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:7474 | Neo4j browser (neo4j / cityintel123) |

On startup the simulator backfills 90 days of history (~6k incidents, ~10k posts) through Kafka, then streams live (one simulated hour every 20 s). About a minute later the API trains the model automatically and starts scoring. To retrain manually: `curl -X POST localhost:8000/admin/train`.

### Crowd detection on real video

Put any pedestrian or street video in `vision/videos/`, then run:

```bash
docker compose --profile vision run --rm vision --video /videos/street.mp4 --camera CAM-M --kafka kafka:9092
# or on the host (faster with a GPU):
pip install -r vision/requirements.txt
python vision/crowd_monitor.py --video street.mp4 --camera CAM-M --kafka localhost:9094 --out annotated.mp4
```

Readings appear on the map as camera markers (red when anomalous) and feed the risk model and investigator.

### Tests

```bash
cd backend && pip install -r requirements.txt && pytest -q          # 9 offline tests, ~10 s
cd vision  && pytest -q test_vision.py                               # optical flow + anomaly logic
PG_DSN=postgresql://city:city@localhost:5432/city python backend/tests/integration_postgis.py
```

The offline tests check that:

- the planted spike is detected and quiet areas are not flagged
- the vectorised replay used for tuning matches the live detector exactly
- the classifier generalises to unseen phrasing (macro-F1 > 0.85)
- social signals lead the protest
- features have no future leakage
- the model beats persistence, doesn't collapse under calibration, and ranks a planted area first

The integration script runs real ingest handlers, the analysis cycle, every API endpoint and the investigator against a live PostGIS. Neo4j reads fall back to SQL, so it also runs without Neo4j.

## Tuning results

All numbers come from the tuning scripts in this repo and are stored next to the code (`app/*/tuned.json`), so they can be reproduced.

**Risk model** (`python -m app.ml.tune`). Tuned on 4 simulated cities with leave-one-city-out CV, tested on 6 different cities (5,868 rows, 311 positives):

| | AUC | Avg. precision | Brier | F1 at alert |
|---|---|---|---|---|
| Persistence ("flagged now → flagged next") | 0.720 | 0.322 | – | – |
| Untuned ensemble | 0.913 | 0.654 | 0.048 | 0.585 |
| **Tuned + calibrated** | **0.917** | **0.665** | **0.028** | **0.629** |
| Same, without news features | 0.894 | 0.655 | 0.068 | – |

- **Tuning:** +0.004 AUC (90% bootstrap CI 0.000 to 0.008). That's small; the main gains are calibration and F1.
- **News/social features:** +0.023 AUC (90% CI 0.014 to 0.034).
- **The biggest gain was redesigning the target.** The first version predicted "next 6 h will have ≥ 1.6× normal incidents". At these volumes that is mostly Poisson noise: an *oracle* that knows exactly when an episode is running only reaches AUC 0.60 on it. Predicting "the detector will flag the area within 12 h" (a statistically confirmed abnormal state) is learnable and is what an operator needs.

**Spike detector** (`python -m app.detection.tune`). Replayed hourly over 4 cities × 56 days with 80 planted episodes. The rule: maximise (recall + coverage)/2 with ≤ 0.5 false alarms per area-week.

| | Episode recall | Coverage | Delay | False alarms / area-week |
|---|---|---|---|---|
| Initial (6 h + 24 h, p < 0.005) | 0.82 | 0.66 | 5.5 h | 2.93 |
| **Tuned (12 h, p < 0.001, 14-day median baseline)** | **0.76** | **0.49** | **8 h** | **0.28** |

This trades some sensitivity for **10× fewer false alarms**, which is what decides whether operators keep trusting alerts.

**Social tension detector:** flags 100% of planted episodes, a median **2 h before** the incident detector.

**Crowd detector:** a z-threshold sweep gave F1 0.57 at 3.0σ and **0.92 at 3.5σ** (precision 0.94, recall 0.91).

**News classifier** (`python -m app.nlp.tune`). Optuna, 35 trials, with CV grouped by sentence frame. Tested on **phrasings never seen in training**:

| | Macro-F1, unseen phrasing |
|---|---|
| Default TF-IDF | 0.809 |
| **Tuned TF-IDF** | **0.923** (unrest 0.94, crime concern 0.88, civic 0.84) |

## Fine-tuning BERT and YOLOv8

These need a GPU and model downloads, so they run on your machine:

```bash
# BERT news classifier (~20 min on a T4; platform picks up ./models/news_bert automatically)
cd backend && pip install -r requirements-nlp.txt
python -m app.nlp.finetune_bert --base distilbert-base-uncased          # or bert-base-multilingual-cased for Hinglish
python -m app.nlp.finetune_bert --csv my_labelled_posts.csv             # add real annotated posts

# YOLOv8 on CrowdHuman (dense, occluded crowds), reports mAP before and after
cd vision && pip install -r requirements.txt
python finetune_yolo.py convert --root data/crowdhuman
python finetune_yolo.py train --root data/crowdhuman --base yolov8s.pt --epochs 50 --imgsz 960

# Tune the crowd monitor's anomaly settings on your own labelled footage
python tune_monitor.py --videos a.mp4 b.mp4 --labels anomalies.csv --model runs/crowd/yolov8s-crowdhuman/weights/best.pt
```

The BERT script evaluates on the same held-out phrasing test as the TF-IDF model, so the two scores are directly comparable.

## API

| Method | Path | |
|---|---|---|
| GET | `/areas` | Area polygons with latest risk (GeoJSON) |
| GET | `/incidents?hours=24` | Incident points (GeoJSON) |
| GET | `/anomalies?hours=24&kind=` | Spike and crowd anomalies |
| GET | `/risk` | Latest risk per area with feature contributions |
| GET | `/news?area=E&hours=12` | Classified posts, highest tension first |
| GET | `/news/summary` | Posts, tension, unrest and crime-concern counts per area (simulated) |
| GET | `/news/real?area=&unlabeled=` | Live Pune headlines with predicted and human labels |
| POST | `/news/{id}/label` | `{"label": "crime_concern"}`: label a real headline |
| POST | `/admin/train-nlp` | Retrain the classifier with your labels; returns real-headline CV scores |
| GET | `/news/feeds` | Health of each RSS feed |
| GET | `/graph/area/{id}` | Force-graph nodes/links for an area (SQL fallback if Neo4j is down) |
| GET | `/graph/area/{id}/recurring` | Recurring actors in an area |
| POST | `/investigate` | `{"question": "Why is Area A showing elevated risk?"}` |
| GET | `/model` | Model version, test AUC / average precision, feature importance |
| POST | `/admin/scan`, `/admin/train` | Run detectors now; retrain |

## Project layout

```
backend/app/
  city.py                 grid, areas, cameras (single source of geometry)
  simulator/              synthetic incidents, crowd, news (scenarios.py, news.py) + Kafka producer
  streaming/consumer.py   Kafka → PostGIS + Neo4j; classifies news on ingest
  detection/spikes.py     spike, tension + crowd detectors, vectorised replay
  detection/tune.py       detector tuning against planted ground truth
  nlp/                    news classifier, Optuna tuning, BERT fine-tuning
  ml/features.py          leakage-safe features + detector-based target
  ml/model.py             tuned ensemble, calibration, TreeSHAP explanations
  ml/tune.py              Optuna + leave-one-city-out CV + unseen-city test
  graph/store.py          Neo4j schema and queries
  investigator/engine.py  evidence gathering + cited answers
  pipeline.py             periodic analysis cycle
  main.py                 FastAPI
vision/crowd_monitor.py   YOLOv8 + optical flow crowd anomaly detection
vision/finetune_yolo.py   CrowdHuman conversion + YOLOv8 fine-tuning
vision/tune_monitor.py    tune anomaly settings on labelled footage
frontend/                 React + TypeScript + Mapbox + force graph
db/init.sql               PostGIS schema
```

## Deploying to AWS

The compose file maps directly to: **ECS Fargate** (api, consumer, simulator), **RDS for PostgreSQL** with the PostGIS extension, **Amazon MSK** (Kafka), **Neo4j AuraDB** or Neo4j on EC2, **S3 + CloudFront** for `npm run build` output, and a **GPU EC2 instance** (g4dn) for the vision module. Set the same environment variables as in `docker-compose.yml`.

## Limitations and responsible use

* **All metrics are on simulated data.** They show the pipeline works and that the tuning method is sound. They are not a claim about performance on a real city.
* **All data is synthetic.** Entity IDs are pseudonymous. Nothing here touches real people.
* Risk scores describe **patterns in reported incidents for areas**, not individuals. On real data, reported crime reflects where reporting and patrolling already happen. Predictive models trained on it can create feedback loops that concentrate attention on the same neighbourhoods. A real deployment would need bias audits across areas, human review of every alert, and clear limits on how scores are used.
* The investigator only states what the evidence supports and shows its sources. It still deserves the same scepticism as any model output.

## Roadmap

* Real news/social ingestion (RSS, public APIs) with a small human-labelled set for the BERT fine-tune
* H3 hexagonal cells instead of a square grid
* Model monitoring: drift on feature distributions, calibration plots
* Alert routing (webhooks) and analyst feedback to label false positives
