"""News/social post classifier.

Two interchangeable backends behind one interface:
  * BERT  - a fine-tuned transformer (see finetune_bert.py), used automatically if
            MODEL_DIR/news_bert exists and `transformers` is installed. Best on real text.
  * TF-IDF + logistic regression - word 1-2 grams plus character 3-5 grams (robust to typos and
            Hinglish), hyper-parameters tuned by tune.py. Trains in seconds with no downloads,
            so the platform always works offline.

Each post gets a label, a confidence and a 'tension' value: the expected tension weight under
the predicted probabilities, so an uncertain post counts for less.
"""
from __future__ import annotations

import json
import logging
import os

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from app.config import settings
from app.simulator.news import LABELS, labelled_corpus

log = logging.getLogger("nlp")

TENSION_WEIGHT = {"neutral": 0.0, "civic_complaint": 0.2, "event_info": 0.1, "crime_concern": 0.7, "unrest": 1.0}
TUNED_PATH = os.path.join(os.path.dirname(__file__), "tuned.json")


def tuned_params() -> dict:
    if os.path.exists(TUNED_PATH):
        with open(TUNED_PATH) as f:
            return json.load(f)["params"]
    return {"C": 4.0, "word_ngram_max": 2, "char_min": 3, "char_max": 5, "min_df": 1, "sublinear_tf": True}


def make_tfidf(p: dict) -> Pipeline:
    feats = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, p["word_ngram_max"]), min_df=p["min_df"], sublinear_tf=p["sublinear_tf"])),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(p["char_min"], p["char_max"]), min_df=p["min_df"], sublinear_tf=p["sublinear_tf"])),
    ])
    return Pipeline([("f", feats), ("clf", LogisticRegression(C=p["C"], max_iter=2000))])


def train_tfidf(path: str | None = None, n: int = 6000) -> Pipeline:
    X, y = labelled_corpus(n, seed=11)
    m = make_tfidf(tuned_params()).fit(X, y)
    path = path or os.path.join(settings.model_dir, "news_tfidf.joblib")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(m, path)
    return m


class NewsClassifier:
    def __init__(self, model_dir: str | None = None):
        self.model_dir = model_dir or settings.model_dir
        self.backend = None
        self._bert = None
        self._tfidf = None
        bert_dir = os.path.join(self.model_dir, "news_bert")
        if os.path.isdir(bert_dir):
            try:
                from transformers import pipeline as hf_pipeline
                self._bert = hf_pipeline("text-classification", model=bert_dir, tokenizer=bert_dir, top_k=None, truncation=True)
                self.backend = "bert"
            except Exception:  # noqa: BLE001
                log.warning("news_bert found but transformers unavailable; using TF-IDF", exc_info=True)
        if self.backend is None:
            p = os.path.join(self.model_dir, "news_tfidf.joblib")
            self._tfidf = joblib.load(p) if os.path.exists(p) else train_tfidf(p)
            self.backend = "tfidf"

    def predict(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        if self.backend == "bert":
            raw = self._bert(texts)
            probs = [{d["label"]: float(d["score"]) for d in r} for r in raw]
        else:
            P = self._tfidf.predict_proba(texts)
            cls = list(self._tfidf.classes_)
            probs = [{c: float(p[i]) for i, c in enumerate(cls)} for p in P]
        out = []
        for pr in probs:
            lab = max(pr, key=pr.get)
            out.append({
                "label": lab, "confidence": round(pr[lab], 3),
                "tension": round(sum(TENSION_WEIGHT.get(k, 0) * v for k, v in pr.items()), 3),
                "probs": {k: round(v, 3) for k, v in pr.items()},
            })
        return out


def evaluate(clf_predict, n: int = 2000) -> dict:
    """Accuracy and macro-F1 on posts built from HELD-OUT templates (unseen phrasing)."""
    from sklearn.metrics import classification_report, f1_score
    X, y = labelled_corpus(n, seed=99, heldout=True, noise=0.0)
    pred = clf_predict(X)
    return {
        "accuracy": round(float(np.mean([a == b for a, b in zip(pred, y)])), 3),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
        "report": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0),
    }
