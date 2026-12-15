"""Tune the risk model: hyper-parameters, ensemble weight, calibration and alert threshold.

Data: several independently simulated cities (each 56 days, with news classified by the real
classifier, so its mistakes propagate as they would live). Tuning uses leave-one-city-out CV
on the tuning cities; the final numbers come from cities never used for any choice.

    python -m app.ml.tune --trials 40
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from app.detection.spikes import crowd_anomalies
from app.ml.features import FEATURES, build_features
from app.simulator.scenarios import generate_history_full

TUNED_PATH = os.path.join(os.path.dirname(__file__), "tuned.json")
BASELINE_XGB = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9,
                "min_child_weight": 1.0, "reg_lambda": 1.0, "gamma": 0.0}
BASELINE_RF = {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "max_features": "sqrt"}


def city_dataset(seed: int, days: int = 56) -> pd.DataFrame:
    from app.nlp.classifier import NewsClassifier
    h = generate_history_full(days, pd.Timestamp("2026-06-01T00:00Z").to_pydatetime(), seed=seed)
    news = pd.DataFrame(h["news"])
    pred = NewsClassifier(model_dir="/tmp/tune_models").predict(news.text.tolist())
    news["label"] = [p["label"] for p in pred]
    news["tension"] = [p["tension"] for p in pred]
    f = build_features(pd.DataFrame(h["incidents"]), pd.DataFrame(h["events"]), crowd_anomalies(pd.DataFrame(h["crowd"])),
                       now=pd.Timestamp(h["now"]), news=news)
    f = f.dropna(subset=["target", "seasonal_base", "lag4"])
    f["city"] = seed
    return f


def fit_xgb(p, X, y):
    pw = float((y == 0).sum() / max(1, (y == 1).sum()))
    return xgb.XGBClassifier(**p, scale_pos_weight=pw, eval_metric="logloss", n_jobs=2, random_state=0).fit(X, y)


def fit_rf(p, X, y):
    return RandomForestClassifier(**p, class_weight="balanced", n_jobs=2, random_state=0).fit(X, y)


def loco(df: pd.DataFrame, fit, p) -> np.ndarray:
    """Leave-one-city-out out-of-fold predictions."""
    oof = np.zeros(len(df))
    for c in df.city.unique():
        tr, va = df.city != c, df.city == c
        m = fit(p, df.loc[tr, FEATURES].fillna(0), df.loc[tr, "target"].astype(int))
        oof[va.to_numpy()] = m.predict_proba(df.loc[va, FEATURES].fillna(0))[:, 1]
    return oof


def scores(y, raw, cal=None, thr=None) -> dict:
    """Ranking metrics on the raw score (isotonic steps create ties that distort AP);
    probability quality and alert metrics on the calibrated score when there is one."""
    cal = raw if cal is None else cal
    out = {"auc": round(float(roc_auc_score(y, raw)), 3), "avg_precision": round(float(average_precision_score(y, raw)), 3),
           "brier": round(float(brier_score_loss(y, cal)), 4)}
    if thr is not None:
        out["f1_at_threshold"] = round(float(f1_score(y, cal >= thr)), 3)
        out["alert_rate"] = round(float((cal >= thr).mean()), 3)
    return out


def boot_diff(y, a, b, n=500, seed=0) -> dict:
    """Bootstrap 90% interval for AUC(a) - AUC(b) on the same rows."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {"mean": round(float(np.mean(d)), 3), "ci90": [round(float(np.percentile(d, 5)), 3), round(float(np.percentile(d, 95)), 3)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-cities", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--test-cities", type=int, nargs="+", default=[5, 6, 7, 8, 9, 10])
    args = ap.parse_args()
    os.makedirs("/tmp/tune_models", exist_ok=True)

    tune = pd.concat([city_dataset(s) for s in args.tune_cities], ignore_index=True)
    test = pd.concat([city_dataset(s) for s in args.test_cities], ignore_index=True)
    y = tune.target.astype(int).to_numpy()
    print(f"tuning rows {len(tune)} (pos {y.mean():.2f}), test rows {len(test)}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def xgb_obj(t):
        p = {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
             "max_depth": t.suggest_int("max_depth", 2, 7),
             "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
             "subsample": t.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
             "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True),
             "reg_lambda": t.suggest_float("reg_lambda", 0.1, 20, log=True),
             "gamma": t.suggest_float("gamma", 0, 5)}
        return average_precision_score(y, loco(tune, fit_xgb, p))

    def rf_obj(t):
        p = {"n_estimators": t.suggest_int("n_estimators", 200, 600, step=100),
             "max_depth": t.suggest_int("max_depth", 4, 16),
             "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30),
             "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
        return average_precision_score(y, loco(tune, fit_rf, p))

    sx = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    sx.enqueue_trial(BASELINE_XGB)
    sx.optimize(xgb_obj, n_trials=args.trials)
    sr = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    sr.enqueue_trial(BASELINE_RF)
    sr.optimize(rf_obj, n_trials=max(10, args.trials // 2))
    px, pr = sx.best_params, sr.best_params

    # ensemble weight, calibration and threshold, all from out-of-fold predictions
    ox, orf = loco(tune, fit_xgb, px), loco(tune, fit_rf, pr)
    ws = np.linspace(0, 1, 11)
    w = float(ws[np.argmax([average_precision_score(y, wi * ox + (1 - wi) * orf) for wi in ws])])
    oe = w * ox + (1 - w) * orf
    iso = IsotonicRegression(out_of_bounds="clip").fit(oe, y)
    oc = iso.predict(oe)
    grid = np.linspace(0.05, 0.95, 91)
    thr = float(grid[np.argmax([f1_score(y, oc >= t) for t in grid])])

    # final: fit on all tuning cities, evaluate on unseen cities
    Xt, yt = tune[FEATURES].fillna(0), tune.target.astype(int)
    Xs, ys = test[FEATURES].fillna(0), test.target.astype(int).to_numpy()
    mx, mr = fit_xgb(px, Xt, yt), fit_rf(pr, Xt, yt)
    raw = w * mx.predict_proba(Xs)[:, 1] + (1 - w) * mr.predict_proba(Xs)[:, 1]
    pt = iso.predict(raw)
    bx, br = fit_xgb(BASELINE_XGB, Xt, yt), fit_rf(BASELINE_RF, Xt, yt)
    pb = (bx.predict_proba(Xs)[:, 1] + br.predict_proba(Xs)[:, 1]) / 2
    persist = test["flagged_now"].astype(float).to_numpy()

    imp = dict(sorted(zip(FEATURES, map(float, mx.feature_importances_)), key=lambda kv: -kv[1]))
    news_feats = ["news_tension", "news_tension_ratio", "unrest_posts", "crime_posts"]
    nf = [f for f in FEATURES if f not in news_feats]
    ablate = fit_xgb(px, tune[nf].fillna(0), yt).predict_proba(test[nf].fillna(0))[:, 1]

    out = {
        "params": {"xgb": px, "rf": pr, "ensemble_weight_xgb": w, "alert_threshold": round(thr, 3)},
        "test_unseen_cities": {"tuned_calibrated": scores(ys, raw, pt, thr), "baseline_untuned": scores(ys, pb, None, 0.5),
                               "xgb_without_news_features": scores(ys, ablate),
                               "persistence_baseline": scores(ys, persist),
                               "tuned_minus_baseline_auc": boot_diff(ys, raw, pb),
                               "news_features_auc_gain": boot_diff(ys, mx.predict_proba(Xs)[:, 1], ablate),
                               "rows": int(len(ys)), "positives": int(ys.sum())},
        "cv_avg_precision": {"xgb_tuned": round(sx.best_value, 3), "xgb_baseline": round(sx.trials[0].value, 3),
                             "rf_tuned": round(sr.best_value, 3), "rf_baseline": round(sr.trials[0].value, 3)},
        "feature_importance_top10": {k: round(v, 3) for k, v in list(imp.items())[:10]},
        "setup": f"tune cities {args.tune_cities} (leave-one-city-out CV), test cities {args.test_cities}; {args.trials} XGB trials",
    }
    with open(TUNED_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
