"""Tune the TF-IDF news classifier with Optuna.

Selection uses frame-grouped 3-fold CV: each fold holds out a third of the sentence frames of
every label, so validation posts use phrasings the model never saw in training. The final score is on the separate
held-out template set, which tuning never touches.

    python -m app.nlp.tune --trials 40
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import optuna
from sklearn.metrics import f1_score

from app.nlp.classifier import TUNED_PATH, evaluate, make_tfidf
from app.simulator.news import labelled_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    X, y, g = labelled_corpus(4000, seed=11, return_groups=True)
    X, y, g = np.array(X, dtype=object), np.array(y), np.array(g)

    def cv_score(p: dict) -> float:
        scores = []
        # each fold holds out every 3rd frame *of every label*, so all labels stay learnable
        k = np.array([int(x.split(":")[1]) for x in g])
        for f in range(3):
            tr, va = np.where(k % 3 != f)[0], np.where(k % 3 == f)[0]
            m = make_tfidf(p).fit(X[tr], y[tr])
            scores.append(f1_score(y[va], m.predict(X[va]), average="macro"))
        return float(np.mean(scores))

    baseline = {"C": 4.0, "word_ngram_max": 2, "char_min": 3, "char_max": 5, "min_df": 1, "sublinear_tf": True}

    def objective(trial: optuna.Trial) -> float:
        cmin = trial.suggest_int("char_min", 2, 4)
        p = {
            "C": trial.suggest_float("C", 0.01, 50, log=True),
            "word_ngram_max": trial.suggest_int("word_ngram_max", 1, 3),
            "char_min": cmin,
            "char_max": trial.suggest_int("char_max", cmin + 1, 6),
            "min_df": trial.suggest_int("min_df", 1, 3),
            "sublinear_tf": trial.suggest_categorical("sublinear_tf", [True, False]),
        }
        return cv_score(p)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial(baseline)
    study.optimize(objective, n_trials=args.trials)
    best = study.best_params

    def test(p):
        m = make_tfidf(p).fit(list(X), list(y))
        r = evaluate(lambda t: list(m.predict(t)))
        return {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                "per_class_f1": {k: round(v["f1-score"], 3) for k, v in r["report"].items() if k in set(y)}}

    out = {"params": best, "cv_macro_f1": round(study.best_value, 3),
           "baseline_cv_macro_f1": round(study.trials[0].value, 3),
           "heldout_test": test(best), "baseline_heldout_test": test(baseline), "trials": args.trials}
    with open(TUNED_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
