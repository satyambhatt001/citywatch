"""Train and serve the area risk model.

* XGBoost and Random Forest with hyper-parameters, ensemble weight and alert threshold chosen by
  app/ml/tune.py (stored in app/ml/tuned.json).
* Evaluated on a time-ordered split (the test set is the future). An isotonic calibrator is fitted
  on those held-out predictions, so a served score of 0.3 means about a 30% chance.
* Models are then refit on all data. XGBoost also explains every score with exact per-feature
  contributions (TreeSHAP, `pred_contribs=True`).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from app.ml.features import FEATURE_LABELS, FEATURES

class Calibrator:
    """Maps raw ensemble scores to probabilities. Isotonic when there are enough positives to
    estimate a step function; otherwise Platt scaling (logistic on the logit), which is smooth
    and keeps the ranking intact. With ~25 positives isotonic collapses to a few steps and
    gives every area the same score."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        from sklearn.linear_model import LogisticRegression
        self.kind = "isotonic" if y.sum() >= 150 else "platt"
        if self.kind == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        else:
            self.m = LogisticRegression(C=10).fit(self._z(p), y)
        return self

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, p):
        return self.m.predict(p) if self.kind == "isotonic" else self.m.predict_proba(self._z(p))[:, 1]


_TUNED = os.path.join(os.path.dirname(__file__), "tuned.json")


def tuned() -> dict:
    d = {"xgb": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9},
         "rf": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3},
         "ensemble_weight_xgb": 0.5, "alert_threshold": 0.5}
    if os.path.exists(_TUNED):
        with open(_TUNED) as f:
            d.update(json.load(f)["params"])
    return d


def _fit(X, y, p):
    pw = float((y == 0).sum() / max(1, (y == 1).sum()))
    xm = xgb.XGBClassifier(**p["xgb"], scale_pos_weight=pw, eval_metric="logloss", n_jobs=2, random_state=0).fit(X, y)
    rm = RandomForestClassifier(**p["rf"], class_weight="balanced", n_jobs=2, random_state=0).fit(X, y)
    return xm, rm


def train(feats: pd.DataFrame, model_dir: str, test_frac: float = 0.25) -> dict:
    data = feats.dropna(subset=["target", "seasonal_base", "lag4"]).sort_values("bucket")
    X, y = data[FEATURES].fillna(0).astype(float), data["target"].astype(int)
    cut = data.bucket.quantile(1 - test_frac)
    tr, te = (data.bucket <= cut).to_numpy(), (data.bucket > cut).to_numpy()
    if y[tr].nunique() < 2 or y[te].nunique() < 2:
        raise ValueError("Not enough positive and negative examples yet; generate more history.")
    p = tuned()
    w = float(p["ensemble_weight_xgb"])

    xm, rm = _fit(X[tr], y[tr], p)
    px, pr = xm.predict_proba(X[te])[:, 1], rm.predict_proba(X[te])[:, 1]
    pe = w * px + (1 - w) * pr
    iso = Calibrator().fit(pe, y[te].to_numpy())
    thr = float(p["alert_threshold"])
    metrics = {"xgboost": _score(y[te], px), "random_forest": _score(y[te], pr), "ensemble": _score(y[te], pe)}
    pc = iso.predict(pe)
    metrics["ensemble"]["f1_at_alert_threshold"] = round(float(f1_score(y[te], pc >= thr)), 3)
    metrics["persistence_baseline_auc"] = round(float(roc_auc_score(y[te], data.loc[te, "flagged_now"].astype(int))), 3) \
        if "flagged_now" in data else None

    xm, rm = _fit(X, y, p)  # final models on all data; calibrator from the held-out period
    os.makedirs(model_dir, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    joblib.dump({"xgb": xm, "rf": rm, "iso": iso, "w": w, "threshold": thr, "features": FEATURES, "version": version},
                os.path.join(model_dir, "risk_model.joblib"))
    meta = {
        "version": version, "target": "spike detector flags the area within the next 12 h",
        "trained_rows": int(len(data)), "test_rows": int(te.sum()), "positive_rate": round(float(y.mean()), 3),
        "alert_threshold": thr, "calibration": iso.kind, "metrics": metrics,
        "feature_importance": dict(sorted(zip(FEATURES, map(float, xm.feature_importances_)), key=lambda kv: -kv[1])),
    }
    with open(os.path.join(model_dir, "risk_model.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _score(y: pd.Series, p: np.ndarray) -> dict:
    if y.nunique() < 2:
        return {"auc": None, "avg_precision": None}
    return {"auc": round(float(roc_auc_score(y, p)), 3), "avg_precision": round(float(average_precision_score(y, p)), 3)}


class RiskModel:
    def __init__(self, model_dir: str):
        self.path = os.path.join(model_dir, "risk_model.joblib")
        self.bundle = joblib.load(self.path) if os.path.exists(self.path) else None

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    @property
    def version(self) -> str | None:
        return self.bundle["version"] if self.bundle else None

    def score_latest(self, feats: pd.DataFrame) -> list[dict]:
        """Score the most recent bucket of each area, with per-feature contributions."""
        if not self.ready:
            return []
        latest = feats.sort_values("bucket").groupby("area_id").tail(1)
        X = latest[FEATURES].fillna(0).astype(float)
        b = self.bundle
        px = b["xgb"].predict_proba(X)[:, 1]
        pr = b["rf"].predict_proba(X)[:, 1]
        pc = b["iso"].predict(b["w"] * px + (1 - b["w"]) * pr) if "iso" in b else (px + pr) / 2
        contribs = self.bundle["xgb"].get_booster().predict(xgb.DMatrix(X, feature_names=FEATURES), pred_contribs=True)
        out = []
        for i, (_, row) in enumerate(latest.iterrows()):
            c = contribs[i][:-1]  # last column is the bias term
            top = sorted(
                [{"feature": f, "label": FEATURE_LABELS[f], "value": round(float(row[f]) if pd.notna(row[f]) else 0.0, 3), "contribution": round(float(v), 3)}
                 for f, v in zip(FEATURES, c)],
                key=lambda d: -abs(d["contribution"]),
            )[:6]
            out.append({
                "area_id": row.area_id, "bucket": row.bucket.isoformat(),
                "score": round(float(pc[i]), 3), "alert": bool(pc[i] >= self.bundle.get("threshold", 0.5)),
                "xgb_score": round(float(px[i]), 3), "rf_score": round(float(pr[i]), 3),
                "contributions": top, "model_version": self.version,
            })
        return sorted(out, key=lambda d: -d["score"])
