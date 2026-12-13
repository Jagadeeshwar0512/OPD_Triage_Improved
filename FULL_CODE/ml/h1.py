"""Windows CLI for reproducible H1 training, scoring, validation and prediction."""

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import pandas as pd

from .h1_data import (
    MODEL,
    OUTPUT,
    PACK,
    ROOT,
    SUB,
    WORK,
    labelled,
    prepare,
    read,
    require,
)
from .h1_model import Predictor, decide

REPORT = ROOT / "ml/h1_results.json"


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def predict(frame, model):
    rows = frame.to_dict("records")
    results = []
    for start in range(0, len(rows), 256):
        results.extend(decide(rows[start : start + 256], lambda: model))
    return pd.DataFrame(
        [
            (
                r["visit_id"],
                p["priority"] or "ABSTAIN",
                p["department"] or "",
                ";".join(p["red_flags"]),
                p["confidence"],
            )
            for r, p in zip(rows, results)
        ],
        columns=OUTPUT,
    )


def score(frame, pred, name):
    scorer = module(PACK / "evaluate.py")
    path = WORK / (name + ".csv")
    truth = WORK / (name + "-truth.csv")
    frame[scorer.TRUTH_COLS].to_csv(truth, index=False)
    pred.to_csv(path, index=False)
    result = scorer.score(scorer.load_submission(path), scorer.load_truth(truth))
    pos = pred.triage_level.astype(str).isin(["1", "2"]).to_numpy()
    result["emergency_precision"] = (
        float(frame.true_emergency.to_numpy()[pos].mean()) if pos.any() else 0
    )
    result["abstention_rate"] = result["n_abstain"] / len(frame)
    result["exact_accuracy_all"] = float(
        (
            pred.triage_level.astype(str).to_numpy()
            == frame.triage_level.astype(str).to_numpy()
        ).mean()
    )
    return result


def baseline(frame):
    model = module(PACK / "baseline/baseline.py")
    return model.predict(frame.replace("", float("nan")).reset_index(drop=True))


def train():
    prepare()
    frame = labelled()
    early = frame.arrival_ts < "2026-08-23"
    before_holdout = frame.arrival_ts < "2026-08-27"
    dev, hold = frame[~early & before_holdout], frame[~before_holdout]
    codes = read("red_flag_codes").code
    scores = []
    for family in ("logistic", "sgd"):
        model = Predictor(codes, family).fit(frame[early])
        for emergency, flag in [(0.12, 0.40), (0.20, 0.55), (0.30, 0.70)]:
            model.emergency_threshold, model.flag_threshold = emergency, flag
            metrics = score(dev, predict(dev, model), "dev")
            scores.append(
                dict(
                    family=family,
                    emergency=emergency,
                    flag=flag,
                    primary=metrics["primary_score"],
                    abstention=metrics["abstention_rate"],
                )
            )
    best = max(scores, key=lambda option: option["primary"])
    model = Predictor(codes, best["family"]).fit(frame[before_holdout])
    model.emergency_threshold, model.flag_threshold = best["emergency"], best["flag"]
    start = perf_counter()
    pred = predict(hold, model)
    elapsed = perf_counter() - start
    metrics = score(hold, pred, "holdout")
    # The package has no language labels. Report observable script cohorts.
    devanagari = hold.chief_complaint.str.contains(r"[\u0900-\u097f]").to_numpy()
    scripts = {}
    for group, mask in (
        ("contains_devanagari", devanagari),
        ("other_text", ~devanagari),
    ):
        if mask.any():
            scripts[group] = score(hold[mask], pred[mask], "script-" + group)

    start = perf_counter()
    reference = baseline(hold)
    baseline_seconds = perf_counter() - start
    report = dict(
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        script_cohorts=scripts,
        tuning=scores,
        selected=best,
        validation=metrics,
        baseline=score(hold, reference, "baseline-holdout"),
        prediction_seconds=elapsed,
        baseline_seconds=baseline_seconds,
        holdout_dates=["2026-08-27", "2026-08-29"],
        source="TalentAP H1 synthetic labelled visits",
    )
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(best), metrics["primary_score"], flush=True)
    model = Predictor(codes, best["family"]).fit(frame)
    model.emergency_threshold, model.flag_threshold = best["emergency"], best["flag"]
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    temp = MODEL.with_suffix(".tmp")
    joblib.dump(model, temp, compress=3)
    temp.replace(MODEL)


def validate(path=SUB):
    scorer = module(PACK / "evaluate.py")
    output = scorer.load_submission(path)
    ids = read("intake_test").visit_id
    require(
        list(pd.read_csv(path, nrows=0)) == OUTPUT
        and len(output) == len(ids) == 8872
        and set(output.visit_id) == set(ids),
        "Submission ID or column mismatch",
    )
    require(
        output.triage_level.isin(["1", "2", "3", "4", "5", "ABSTAIN"]).all(),
        "Use canonical priority values",
    )
    departments = set(read("departments").department)
    require(
        (
            output.department.isin(departments)
            | (output.department.eq("") & output.triage_level.eq("ABSTAIN"))
        ).all(),
        "Unknown department",
    )
    codes = set(read("red_flag_codes").code)
    for raw in output.red_flags:
        flags = raw.split(";") if raw else []
        require(
            set(flags) <= codes and len(set(flags)) == len(flags),
            "Unknown, empty or duplicate red-flag code",
        )
    require(
        output.loc[output.p_level.isin([1, 2]), "department"]
        .eq("Emergency/Casualty")
        .all(),
        "Emergency routing mismatch",
    )
    print(f"Validated {len(output)} unique test visits.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices=[
            "prepare",
            "baseline",
            "train",
            "evaluate",
            "predict",
            "validate",
            "simulate",
        ],
    )
    cmd = p.parse_args().command
    if cmd == "prepare":
        print(prepare())
    elif cmd == "baseline":
        prepare()
        frame = labelled()
        print(json.dumps(score(frame, baseline(frame), "baseline-full"), indent=2))
    elif cmd == "train":
        train()
    elif cmd == "evaluate":
        scorer = module(PACK / "evaluate.py")
        scorer.report(
            scorer.score(
                scorer.load_submission(WORK / "holdout.csv"),
                scorer.load_truth(WORK / "holdout-truth.csv"),
            )
        )
    elif cmd == "predict":
        if not MODEL.exists():
            raise SystemExit("Train the official models with train_models.bat first.")
        SUB.parent.mkdir(exist_ok=True)
        frame = predict(read("intake_test"), joblib.load(MODEL))
        with NamedTemporaryFile(dir=SUB.parent, suffix=".tmp", delete=False) as temp:
            path = Path(temp.name)
        try:
            frame.to_csv(path, index=False)
            validate(path)
            path.replace(SUB)
        finally:
            path.unlink(missing_ok=True)
    elif cmd == "simulate":
        from .h1_queue import simulate

        simulate()
    else:
        validate()


if __name__ == "__main__":
    main()
