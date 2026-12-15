"""Development-only calibration and policy search."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from ..h1 import module
from ..h1_data import INPUT, OUTPUT, PACK, require
from ..h1_model import decide
from .text import OUT

official = module(PACK / "evaluate.py")


def predictions(frame, results):
    return pd.DataFrame(
        [
            (
                vid,
                r["priority"] or "ABSTAIN",
                r["department"] or "",
                ";".join(r["red_flags"]),
                r["confidence"],
            )
            for vid, r in zip(frame.visit_id, results)
        ],
        columns=OUTPUT,
    )


def scored(frame, pred, name):
    require(pred.visit_id.tolist() == frame.visit_id.tolist(), "Prediction ID mismatch")
    path = OUT / (name + ".csv")
    truth = OUT / (name + "-truth.csv")
    frame[official.TRUTH_COLS].to_csv(truth, index=False)
    pred.to_csv(path, index=False)
    sub, t = official.load_submission(path), official.load_truth(truth)
    return official.score(sub, t), sub, t


def replay(frame, model, probs):
    # Use identifiers solely to align precomputed outputs after rule/review filtering.
    index = {v: i for i, v in enumerate(frame.visit_id)}

    def matrix(rows, audits):
        ix = [index[r["visit_id"]] for r in rows]
        return tuple(p[ix] for p in probs)

    model.matrix = matrix
    try:
        return decide(frame[INPUT].to_dict("records"), lambda: model)
    finally:
        del model.matrix


def calibrate(p, y):
    z = logit(p.astype(float).clip(1e-7, 1 - 1e-7))
    cut = len(y) // 2

    def fit(x, t):
        temp = minimize_scalar(
            lambda s: log_loss(t, expit(x * s)), bounds=(0.05, 5), method="bounded"
        ).x
        lr = LogisticRegression().fit(x[:, None], t)
        return {
            "identity": (1.0, 0.0),
            "temperature": (temp, 0.0),
            "platt": (lr.coef_[0, 0], lr.intercept_[0]),
        }

    scores = {
        k: log_loss(y[cut:], expit(z[cut:] * s + b))
        for k, (s, b) in fit(z[:cut], y[:cut]).items()
        if s > 0
    }
    key = min(scores, key=scores.get)
    return fit(z, y)[key], key, scores


def tune(frame, model, probs):
    require(
        frame.arrival_ts.min() >= "2026-08-23"
        and frame.arrival_ts.max() < "2026-08-27",
        "Development only",
    )
    model.emergency_threshold = model.flag_threshold = 2
    base = replay(frame, model, probs)
    pending = np.array([r["source"] == "official_dataset_model" for r in base])
    y = frame.true_emergency.to_numpy().astype(bool)
    (s, b), method, scores = calibrate(probs[1][pending, 1], y[pending])
    p = expit(logit(probs[1][:, 1].astype(float).clip(1e-7, 1 - 1e-7)) * s + b)
    _, sub, truth = scored(frame, predictions(frame, base), "development")
    trials = []
    for ft in (0.2, 0.4, 0.6, 0.8):
        trial = sub.copy()
        flags = [
            list(np.asarray(model.codes)[v >= ft]) if use else orig
            for v, use, orig in zip(probs[3], pending, sub.p_flags)
        ]
        trial["p_flags"] = flags
        for et in (0.01, 0.025, 0.05, 0.1, 0.2, 0.4):
            escalate = pending & ((p >= et) | np.array(list(map(bool, flags))))
            trial["p_level"] = np.where(
                escalate, np.minimum(sub.p_level, 2), sub.p_level
            )
            trial["p_dept"] = np.where(escalate, "Emergency/Casualty", sub.p_dept)
            m = official.score(trial, truth)
            positive = trial.p_level.isin([1, 2]).to_numpy()
            trials.append(
                {
                    "emergency": et,
                    "flag": ft,
                    "primary": m["primary_score"],
                    "official": m["emergency_recall"],
                    "strict": positive[y].mean(),
                    "precision": y[positive].mean(),
                    "cost": m["team_cost"],
                }
            )
    best = max(
        trials,
        key=lambda t: (
            t["official"] >= 0.905882 and t["strict"] >= 0.847058,
            t["primary"],
            t["precision"],
        ),
    )
    model.emergency_threshold, model.flag_threshold = best["emergency"], best["flag"]
    probs = list(probs)
    probs[1] = np.column_stack([1 - p, p])
    results = replay(frame, model, probs)
    metrics, _, _ = scored(frame, predictions(frame, results), "development")
    require(metrics["primary_score"] == best["primary"], "Policy mismatch")
    return (
        [float(s), float(b), best["emergency"], best["flag"]],
        {"calibration": method, "log_loss": scores, "best": best, "trials": trials},
        results,
        probs,
    )
