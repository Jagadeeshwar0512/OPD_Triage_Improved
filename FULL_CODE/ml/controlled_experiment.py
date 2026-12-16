"""Run from FULL_CODE with python -m ml.controlled_experiment train|evaluate."""

import argparse
from collections import Counter
import json
from time import perf_counter
import joblib
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits
from .controlled_flags import configure, targets, train_network
from .ensemble.checkpoints import ROOT, data, heads, split
from .emergency_study import (
    components,
    enhanced_predictions,
    metrics,
    prepare_rows,
    partition,
)
from .h1 import predict, validate
from .h1_data import read, require

OUT = ROOT / "ml/saved_models/controlled"
REPORT = ROOT / "ml/controlled_results.json"


def network(frame, model):
    rows, audits = prepare_rows(frame)
    return train_network(
        model.matrix(rows, audits), targets(frame.red_flags, model.codes)
    )


def select(dev, model, detector):
    baseline, signals, pending, _ = components(dev, model)
    rows, audits = prepare_rows(dev.iloc[pending])
    x = model.matrix(rows, audits)
    lr = model.flags.predict_proba(x)
    nn = detector.neural_scores(x)
    y = targets(dev.iloc[pending].red_flags, model.codes)
    risk = np.full(len(dev), np.nan)
    risk[pending] = model.emergency.predict_proba(x)[:, 1]
    best = {}
    for weight in (0, 0.25, 0.5):
        p = (1 - weight) * lr + weight * nn
        for common in (0.3, 0.4, 0.55):
            cut = np.full(len(model.codes), common)
            for j in np.flatnonzero(y.sum(0) >= 10):

                def f1(t):
                    pos = p[:, j] >= t
                    return 2 * (pos & y[:, j]).sum() / (pos.sum() + y[:, j].sum())

                cut[j] = max((common, 0.25, 0.45, 0.65), key=f1)
            for i, s in zip(pending, p - cut):
                signals[i]["flag_scores"] = s
            for emergency in (0.12, 0.09, 0.15):
                pred = enhanced_predictions(signals, risk, emergency, baseline, 0, True)
                m = metrics(dev, pred, "controlled-dev")
                rank = (
                    m["primary_score"],
                    -m["team_cost"],
                    m["emergency_recall"],
                    -abs(emergency - 0.12),
                )
                key = "C" if weight else "B"
                if key not in best or rank > best[key][0]:
                    best[key] = (
                        rank,
                        dict(
                            weight=weight,
                            thresholds=cut.tolist(),
                            emergency=emergency,
                            development_primary=rank[0],
                        ),
                    )
    return {k: v[1] for k, v in best.items()}


def train():
    f = data()
    start = perf_counter()
    model, _ = heads(f, 23)
    dev = partition(f, "2026-08-23", "2026-08-27")
    policies = select(dev, model, network(split(f, 23), model))
    print(policies, flush=True)
    model, _ = heads(f, 27)
    detector = network(split(f, 27), model)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, policy in policies.items():
        joblib.dump(configure(model, detector, policy), OUT / (key + ".joblib"))
    (OUT / "policy.json").write_text(
        json.dumps(dict(policies=policies, training_seconds=perf_counter() - start))
    )


def evaluate():
    f = data()
    hold = partition(f, "2026-08-27", "2026-08-30")
    original, _ = heads(f, 27)
    report = json.loads((OUT / "policy.json").read_text())
    rows, audits = prepare_rows(hold)
    _, signals, _, _ = components(hold, original)
    for key in "ABC":
        model = original if key == "A" else joblib.load(OUT / (key + ".joblib"))
        start = perf_counter()
        pred = predict(hold, model)
        latency = (perf_counter() - start) * 1000 / len(hold)
        m = metrics(hold, pred, "controlled-" + key)
        m.pop("missed_emergency_examples", None)
        true = targets(hold.red_flags, model.codes)
        found = targets(pred.red_flags, model.codes)
        pr, re, f1, n = precision_recall_fscore_support(
            true, found, average=None, zero_division=0
        )
        m.update(
            ms_per_visit=latency,
            per_code={
                c: dict(
                    precision=p,
                    recall=r,
                    f1=v,
                    support=int(t),
                    fp=int((b & ~a).sum()),
                    fn=int((a & ~b).sum()),
                )
                for c, p, r, v, t, a, b in zip(
                    model.codes, pr, re, f1, n, true.T, found.T
                )
            },
            review_reasons=dict(
                Counter(
                    reason
                    for s in signals
                    if s["source"] == "manual_review"
                    for reason in s["reasons"]
                )
            ),
        )
        pos = pred.triage_level.isin([1, 2])
        mandatory = np.array([s["source"] == "emergency_rules" for s in signals])
        m["escalations"] = {
            k: dict(
                total=int((pos & mask).sum()),
                false=int((pos & mask & ~hold.true_emergency.astype(bool)).sum()),
            )
            for k, mask in [("mandatory", mandatory), ("model", ~mandatory)]
        }
        for cohort, mask in [
            (
                "missing_or_invalid_vital",
                [
                    any(
                        v["status"] in ("missing", "invalid", "suspicious")
                        for v in a.values()
                    )
                    for a in audits
                ],
            ),
            ("devanagari", hold.chief_complaint.str.contains(r"[\u0900-\u097f]")),
        ]:
            if np.any(mask):
                sub = metrics(hold.loc[mask], pred.loc[mask], "controlled-sub")
                m[cohort] = {
                    k: sub[k]
                    for k in [
                        "n_scored",
                        "primary_score",
                        "emergency_recall",
                        "red_flag_micro_f1",
                        "abstention_rate",
                    ]
                }
        report[key] = m
        print(key, m["primary_score"], flush=True)
    require(report["A"]["primary_score"] == 0.866704, "Benchmark reproduction failed")
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    # Validate the experimental CSV atomically with the organiser loader before publishing it locally.
    temp = OUT / "submission.tmp"
    predict(read("intake_test"), model).to_csv(temp, index=False)
    validate(temp)
    temp.replace(OUT / "candidate_submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "evaluate"])
    torch.set_num_threads(4)
    with threadpool_limits(3):
        {"train": train, "evaluate": evaluate}[parser.parse_args().command]()
