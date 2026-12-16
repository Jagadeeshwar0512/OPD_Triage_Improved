"""Freeze all selection decisions before computing any historical predictions."""

import json

import joblib
import numpy as np
import psutil
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from ..emergency_study import components, enhanced_predictions, metrics
from .base import NAMES
from .checkpoints import DIR, cached, data, heads, split
from .folds import fold, window
from .inference import Blend, Hybrid


def quality(y, p):
    observed, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "reliability_mean_observed": list(zip(mean, observed)),
    }


def summary(m):
    return {
        k: m[k]
        for k in (
            "primary_score",
            "emergency_precision",
            "emergency_recall",
            "strict_recall",
            "team_cost",
            "false_positives",
            "red_flag_micro_f1",
        )
    }


def choose(f):
    report = {"folds": []}
    predictions = []
    for start, end in [(18, 21), (21, 23), (23, 27)]:
        (p, epochs, _), seconds = fold(f, start, end)
        predictions.append(p)
        report["folds"].append(
            {
                "start": start,
                "end_exclusive": end,
                "train": len(f[f.arrival_ts < f"2026-08-{start}"]),
                "predicted": len(p),
                "epochs": epochs,
                "seconds": seconds,
            }
        )
    oof = np.vstack(predictions[:2])
    y = window(f, 18, 23).true_emergency.to_numpy()
    cal = window(f, 23, 25)
    dev = window(f, 25, 27)
    c, p = np.split(predictions[2], [len(cal)])
    target = dev.true_emergency.to_numpy()
    model, report["shared_seconds"] = heads(f, 23)
    original, rows, pending, _ = components(dev, model)
    ref = summary(metrics(dev, original, "hybrid-dev"))
    report.update(
        reference=ref,
        calibration_count=len(c),
        selection_count=len(p),
        base_average_precision={
            n: average_precision_score(target, v) for n, v in zip(NAMES, p.T)
        },
        ablations={},
    )
    trials = []
    for ids, weighted in [
        ([0, 1], False),
        ([0, 1, 2], False),
        ([0, 1, 4], False),
        ([0, 1, 2, 3, 4], False),
        ([0, 1, 4], True),
    ]:
        names = [NAMES[i] for i in ids]
        name = ("weighted " if weighted else "stack ") + "+".join(names)
        blend = Blend(names, weighted).fit(
            oof[:, ids], y, c[:, ids], cal.true_emergency
        )
        risk = blend.predict(p[:, ids])
        ablation = {
            "raw": quality(target, blend.raw(p[:, ids])),
            "calibrated": quality(target, risk),
            "grid": [],
        }
        report["ablations"][name] = ablation
        scores = np.full(len(dev), np.nan)
        scores[pending] = risk[pending]
        for flag in (0.3, 0.4, 0.55):
            for threshold in (0.025, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6):
                pred = enhanced_predictions(
                    rows, scores, threshold, original, flag, True
                )
                row = dict(
                    name=name,
                    threshold=threshold,
                    flag=flag,
                    **summary(metrics(dev, pred, "hybrid-dev")),
                )
                ablation["grid"].append(row)
                safe = (
                    all(row[k] >= ref[k] for k in ("emergency_recall", "strict_recall"))
                    and row["team_cost"] <= ref["team_cost"]
                )
                rank = (
                    safe,
                    row["primary_score"],
                    row["emergency_precision"],
                    row["strict_recall"],
                    -row["team_cost"],
                    -len(ids),
                    ablation["calibrated"]["average_precision"],
                )
                trials.append((rank, row, blend))
        print(name, flush=True)
    rank, report["selected"], blend = max(trials, key=lambda t: t[0])
    report["development_guard_passed"] = bool(rank[0])
    return report, blend


def train():
    f = data()
    (report, blend), seconds = cached("selection", split(f, 27), lambda: choose(f))
    report["selection_wall_seconds_including_uncached_fits"] = seconds
    chosen = report["selected"]
    print(chosen, flush=True)
    (_, epochs, bases), seconds = fold(f, 27, 30)
    model = bases.encoder
    # Retain only selected estimators in the portable bundle.
    bases.trees = [
        m if n in blend.members else None for n, m in zip(NAMES[1:4], bases.trees)
    ]
    if "CNN" not in blend.members:
        bases.cnn = None
    model.hybrid = Hybrid(bases, blend, chosen["threshold"], chosen["flag"])
    joblib.dump(model, DIR / "candidate.joblib")
    report.update(
        final_fold_seconds=seconds,
        final_cnn_epochs=epochs,
        peak_working_set=getattr(psutil.Process().memory_info(), "peak_wset", None),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    (DIR / "development.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(3):
        train()
