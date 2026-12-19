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


HUMAN_WEIGHT = 5.0  # one human-labelled real headline counts as much as 5 synthetic posts


def train_tfidf(path: str | None = None, n: int = 6000, human: tuple[list[str], list[str]] | None = None) -> Pipeline:
    """Train on the synthetic corpus plus, when given, human-labelled real headlines (up-weighted)."""
    X, y = labelled_corpus(n, seed=11)
    w = [1.0] * len(X)
    if human and human[0]:
        X, y, w = X + list(human[0]), y + list(human[1]), w + [HUMAN_WEIGHT] * len(human[0])
    m = make_tfidf(tuned_params()).fit(X, y, clf__sample_weight=np.asarray(w))
    path = path or os.path.join(settings.model_dir, "news_tfidf.joblib")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(m, path)
    return m


class NewsClassifier:
    def __init__(self, model_dir: str | None = None):
        self.model_dir = model_dir or settings.model_dir
        p = os.path.join(self.model_dir, "news_tfidf.joblib")
        self.loaded_mtime = os.path.getmtime(p) if os.path.exists(p) else 0.0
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


def evaluate_on_human(texts: list[str], labels: list[str], folds: int = 5) -> dict:
    """How well does the classifier do on REAL headlines? Cross-validated: each fold's human
    labels are held out, the model trains on synthetic + the other folds. Compared with the
    synthetic-only model, this shows what the human labels are worth."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    X, y = np.array(texts, dtype=object), np.array(labels)
    base = make_tfidf(tuned_params()).fit(*labelled_corpus(6000, seed=11))
    out = {"n": int(len(y)), "synthetic_only": {
        "accuracy": round(float((base.predict(X) == y).mean()), 3),
        "macro_f1": round(float(f1_score(y, base.predict(X), average="macro")), 3)}}
    counts = np.unique(y, return_counts=True)[1]
    k = int(min(folds, counts.min())) if len(counts) > 1 else 0
    if k >= 2:
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=0).split(X, y):
            m = train_tfidf(path=os.path.join("/tmp", "nlp_cv.joblib"), human=(list(X[tr]), list(y[tr])))
            pred[te] = m.predict(X[te])
        out["with_human_labels_cv"] = {"accuracy": round(float((pred == y).mean()), 3),
                                       "macro_f1": round(float(f1_score(y, pred, average="macro")), 3), "folds": k}
    else:
        out["cv_skipped"] = "need at least 2 labels in every class to cross-validate"
    return out
