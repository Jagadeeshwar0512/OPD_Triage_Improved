"""Reproduce the original score and isolate the effect of training dates."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .emergency_study import components, metrics
from .h1_data import PACK, WORK, labelled, read
from .h1_model import Predictor

WINDOWS = {
    "original": ("2026-08-27", "2026-08-27", None),
    "matched": ("2026-08-18", "2026-08-27", None),
    "development_expanding": ("2026-08-21", "2026-08-21", "2026-08-25"),
    "development_early": ("2026-08-18", "2026-08-21", "2026-08-25"),
}


def diagnostics(frame, predictions, outputs):
    alerts = predictions.triage_level.astype(str).isin(["1", "2"])
    review = predictions.triage_level.eq("ABSTAIN")
    true = frame.true_emergency.eq(1)
    missed = true & ~alerts & ~review
    errors = frame.loc[missed]
    codes = Counter(
        code for value in errors.red_flags for code in value.split(";") if code
    )
    details = {
        "missed_reference_levels": errors.triage_level.value_counts().to_dict(),
        "missed_reference_codes": dict(codes),
        "missed_without_reference_code": int(errors.red_flags.eq("").sum()),
        "emergency_nurse_referrals": int((review & true).sum()),
        "false_negative_rows": {},
    }
    for index in errors.index:
        result = outputs[index]
        details["false_negative_rows"][frame.at[index, "visit_id"]] = {
            "reference_level": int(frame.at[index, "triage_level"]),
            "reference_flags": frame.at[index, "red_flags"],
            "assigned_level": result["priority"],
            "level_head": result.get("model_priority"),
            "emergency_probability": float(result["legacy_risk"])
            if "legacy_risk" in result
            else None,
            "max_red_flag_probability": float(np.max(result["flag_scores"]))
            if "flag_scores" in result
            else None,
        }
    return details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=WINDOWS)
    protocol = parser.parse_args().protocol
    cutoff, start, end = WINDOWS[protocol]
    frame = labelled()
    training = frame.loc[frame.arrival_ts < cutoff].reset_index(drop=True)
    WORK.mkdir(parents=True, exist_ok=True)
    start_clock = perf_counter()
    with threadpool_limits(limits=2):
        model = Predictor(read("red_flag_codes").code, "logistic").fit(training)
        fit_seconds = perf_counter() - start_clock
        model.emergency_threshold = 0.12
        model.flag_threshold = 0.40
    evaluate(protocol, cutoff, start, end, frame, training, model, fit_seconds)
    if protocol == "matched":
        evaluate(
            "development_early",
            cutoff,
            "2026-08-21",
            "2026-08-25",
            frame,
            training,
            model,
            fit_seconds,
        )


def evaluate(protocol, cutoff, start, end, frame, training, model, fit_seconds):
    evaluation = frame.loc[frame.arrival_ts >= start]
    if end:
        evaluation = evaluation.loc[evaluation.arrival_ts < end]
    evaluation = evaluation.reset_index(drop=True)
    prediction, outputs, _, attribution = components(evaluation, model)
    prefix = "regression-" + protocol
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "fit_exclusive_cutoff": cutoff,
        "fit_rows": len(training),
        "fit_emergencies": int(training.true_emergency.sum()),
        "eval_start": start,
        "eval_end_exclusive": end,
        "eval_rows": len(evaluation),
        "fit_seconds": fit_seconds,
        "package_versions": {
            k: version(k)
            for k in (
                "scikit-learn",
                "numpy",
                "scipy",
                "pandas",
                "joblib",
                "threadpoolctl",
            )
        },
        "files_sha256": {
            k: hashlib.sha256((PACK / k).read_bytes()).hexdigest()
            for k in (
                "evaluate.py",
                "data/intake_train.csv",
                "data/train_labels.csv",
                "data/red_flag_codes.csv",
            )
        },
        "metrics": metrics(evaluation, prediction, prefix),
        "false_positive_attribution": attribution,
        "errors": diagnostics(evaluation, prediction, outputs),
    }
    (WORK / (prefix + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(protocol, len(training), report["metrics"]["primary_score"], flush=True)


if __name__ == "__main__":
    main()
