"""Chronological emergency-head experiment with independent calibration."""

import json
from datetime import datetime, timezone
from itertools import product
import re
from collections import Counter
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .h1 import score
from .h1_data import ROOT, WORK, labelled, read
from .h1_model import Predictor, decide
from .h1_rules import PATTERNS, clean, normal, present


ALIASES = {
    "chest pain": r"chest\s+pain|seene?\s+(?:me|mein)\s+dard|chh?ati\s+(?:me|mein)\s+dard|chest lo noppi",
    "breathless": r"breathless|saans\s+(?:phool|ful)|shortness of breath|saans lene mein dikkat",
    "fever": r"fever|bu[kq]har|bukhaar|jwaram",
    "bleeding": r"bleed\w*|khoon|khun",
    "fainted": r"faint\w*|behosh|unconscious|not responding",
    "sweating": r"sweat\w*|pasina|paseena",
}


def extra(row, audit):
    text = normal(row.get("chief_complaint"))
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\b(?:nahi|nahin|nhi)\s+(?:hai|he)\b", " no ", text)
    values = {key: item["value"] for key, item in audit.items()}
    age = float(row["age_years"])
    attributes = {"age": age, "age_squared": age * age / 100}
    for key, item in audit.items():
        attributes[key] = item["value"] or 0
        attributes[key + "_state"] = item["status"]
    systolic, diastolic = values["bp_systolic"], values["bp_diastolic"]
    pulse = values["pulse_bpm"]
    if systolic and diastolic:
        attributes["pulse_pressure"] = systolic - diastolic
    if pulse and systolic:
        attributes["pulse_over_systolic"] = pulse / systolic
    context = (
        normal(row.get("known_conditions"))
        + " "
        + normal(row.get("current_medications"))
    )
    for name, pattern in {
        "diabetes": r"diabet|insulin|metformin|\bdm\b|sugar",
        "hypertension": r"hypertens|\bhtn\b|\bbp\b|amlo",
        "respiratory_history": r"asthma|copd|inhaler",
        "cardiac_history": r"cardiac|heart|angina",
    }.items():
        attributes[name] = bool(re.search(pattern, context))
    for key in ("pregnant", "sex", "arrival_mode", "age_months"):
        attributes[key] = str(
            row.get(key) if row.get(key) not in ("", None) else "missing"
        )
    attributes["complaint_length"] = len(text) / 100
    attributes["devanagari"] = bool(re.search(r"[\u0900-\u097f]", text))
    for name, pattern in ALIASES.items():
        attributes[name] = present(pattern, text)
        if attributes[name]:
            text += " symptom_" + name.replace(" ", "_")
    attributes["cardiac_cluster"] = attributes["chest pain"] and (
        attributes["breathless"] or attributes["sweating"]
    )
    attributes["negation"] = bool(
        re.search(r"\b(no|denies|without|not|nahi|nhi)\b", text)
    )
    for name, pattern in PATTERNS.items():
        attributes["phrase_" + name] = present(pattern, text)
    return text, attributes


class Representation:
    def __init__(self):
        self.text = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=3, max_features=30000
        )
        self.attrs = DictVectorizer(sparse=False)
        self.svd = TruncatedSVD(64, random_state=42, n_iter=5)

    def build(self, rows, audits, sparse, fit=False):
        texts, attributes = zip(
            *(extra(row, audit) for row, audit in zip(rows, audits))
        )
        method = "fit_transform" if fit else "transform"
        chars = getattr(self.text, method)(texts)
        numeric = getattr(self.attrs, method)(attributes).astype("float32")
        projected = getattr(self.svd, method)(chars).astype("float32")
        dense = np.hstack((projected, numeric))
        return {"sparse": hstack((sparse, chars * 2), format="csr"), "dense": dense}


class Candidate:
    def __init__(self, representation, members):
        self.representation = representation
        self.members = members

    def probability(self, rows, audits, sparse):
        return self.on_matrix(self.representation.build(rows, audits, sparse))

    def on_matrix(self, matrix):
        return np.mean(
            [
                cal.predict_proba(raw(model, matrix[key]).reshape(-1, 1))[:, 1]
                for key, model, cal in self.members
            ],
            axis=0,
        )


def raw(model, matrix):
    if hasattr(model, "decision_function"):
        return model.decision_function(matrix)
    probability = np.clip(model.predict_proba(matrix)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def estimators():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "enhanced_logistic": (
            "sparse",
            LogisticRegression(C=8, solver="liblinear", random_state=42),
        ),
        "linear_svm": ("sparse", LinearSVC(C=1, random_state=42)),
        "xgboost": (
            "dense",
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.07,
                n_jobs=4,
                random_state=42,
            ),
        ),
        "catboost": (
            "dense",
            CatBoostClassifier(
                iterations=400,
                depth=6,
                learning_rate=0.08,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
                random_seed=42,
            ),
        ),
        "lightgbm": (
            "dense",
            LGBMClassifier(
                n_estimators=300,
                num_leaves=24,
                learning_rate=0.07,
                n_jobs=4,
                verbosity=-1,
                random_state=42,
            ),
        ),
        "mlp": (
            "dense",
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=90, random_state=42),
        ),
    }


def partition(frame, start=None, end=None):
    mask = np.ones(len(frame), dtype=bool)
    if start:
        mask &= frame.arrival_ts >= start
    if end:
        mask &= frame.arrival_ts < end
    return frame.loc[mask].reset_index(drop=True)


def prepare_rows(frame):
    rows = frame.to_dict("records")
    return rows, [clean(row) for row in rows]


def enhanced_predictions(
    rows, scores, threshold, incumbent, flag_threshold, level_override
):
    result = incumbent.copy()
    pending = np.flatnonzero(np.isfinite(scores))
    baseline_levels = np.array([rows[i]["model_priority"] for i in pending])
    floors = np.array([rows[i]["floor"] for i in pending])
    codes = [
        rows[i]["flag_codes"][rows[i]["flag_scores"] >= flag_threshold] for i in pending
    ]
    red_flags = np.array([bool(len(flags)) for flags in codes])
    result.loc[pending, "red_flags"] = [";".join(flags) for flags in codes]
    levels = np.minimum(np.maximum(baseline_levels, 3), floors)
    levels = np.minimum(
        levels, np.where(red_flags | (scores[pending] >= threshold), 2, 5)
    )
    result.loc[pending, "triage_level"] = levels.astype(object)
    result.loc[pending, "department"] = [
        "Emergency/Casualty" if level <= 2 else rows[i]["routine_department"]
        for i, level in zip(pending, levels)
    ]
    if level_override:
        result.loc[pending, "triage_level"] = np.minimum(
            levels, baseline_levels
        ).astype(object)
        result.loc[pending[baseline_levels <= 2], "department"] = "Emergency/Casualty"
    return result


def components(frame, model):
    rows, audits = prepare_rows(frame)
    outputs = decide(rows, lambda: model)
    pending = [
        i
        for i, (row, audit, output) in enumerate(zip(rows, audits, outputs))
        if output["source"] == "official_dataset_model"
    ]
    x = model.matrix([rows[i] for i in pending], [audits[i] for i in pending])
    departments = model.department.predict_proba(x)
    probabilities = model.emergency.predict_proba(x)[:, 1]
    flag_scores = model.flags.predict_proba(x)
    sources = Counter()
    reasons = Counter()
    for j, i in enumerate(pending):
        item, row = outputs[i], rows[i]
        department = next(
            str(model.department.classes_[k])
            for k in np.argsort(-departments[j])
            if model.department.classes_[k] != "Emergency/Casualty"
        )
        if float(row["age_years"]) < 12 and department in {
            "General Medicine",
            "Pulmonology/Chest & TB",
        }:
            department = "Paediatrics"
        item.update(
            floor=min((e["level"] for e in item["evidence"]), default=5),
            routine_department=department,
        )
        item.update(
            flag_codes=np.array(model.codes),
            flag_scores=flag_scores[j],
            legacy_risk=probabilities[j],
        )
        item["signals"] = "+".join(
            name
            for name, active in (
                ("level", item["model_priority"] <= 2),
                ("red_flag", bool(item["red_flags"])),
                ("binary", probabilities[j] >= model.emergency_threshold),
            )
            if active
        )
    for target, item in zip(frame.true_emergency, outputs):
        if not target and item["priority"] in (1, 2):
            if item["source"] == "emergency_rules":
                urgent = [e["id"] for e in item["evidence"] if e["level"] <= 2]
                vital = any(
                    e.get("reading")
                    for e in item["evidence"]
                    if e["level"] <= 2 and not e["id"].startswith("RF_")
                )
                sources["mandatory_vital" if vital else "deterministic_complaint"] += 1
                reasons.update(urgent)
            else:
                sources[item["signals"]] += 1
    prediction = pd.DataFrame(
        [
            (
                r["visit_id"],
                p["priority"] or "ABSTAIN",
                p["department"] or "",
                ";".join(p["red_flags"]),
                p["confidence"],
            )
            for r, p in zip(rows, outputs)
        ],
        columns=["visit_id", "triage_level", "department", "red_flags", "confidence"],
    )
    audit = {
        "false_positive_sources": dict(sources),
        "deterministic_false_positive_rules": dict(reasons),
    }
    return prediction, outputs, pending, audit


def metrics(frame, predictions, name):
    report = score(frame, predictions, name)
    pos = predictions.triage_level.astype(str).isin(["1", "2"]).to_numpy()
    true = frame.true_emergency.to_numpy().astype(bool)
    tp = int((pos & true).sum())
    fp = int((pos & ~true).sum())
    fn = int((~pos & true).sum())
    report.update(
        false_positives=fp,
        binary_false_negatives=fn,
        strict_recall=tp / (tp + fn),
        emergency_f1=2 * tp / (2 * tp + fp + fn),
    )
    return report


def preserves_recall(candidate, baseline):
    return candidate["n_missed_emergencies"] <= baseline[
        "n_missed_emergencies"
    ] and candidate["strict_recall"] >= baseline.get("strict_recall", 72 / 85)


def passes(candidate, baseline):
    return (
        preserves_recall(candidate, baseline)
        and candidate["emergency_precision"] > baseline["emergency_precision"]
        and candidate["primary_score"] > baseline["primary_score"]
    )


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    frame = labelled()
    fit = partition(frame, end="2026-08-18")
    calibration = partition(frame, "2026-08-18", "2026-08-21")
    tune = partition(frame, "2026-08-21", "2026-08-25")
    verification = partition(frame, "2026-08-27")
    start = perf_counter()
    model = Predictor(read("red_flag_codes").code).fit(fit)
    model.emergency_threshold, model.flag_threshold = 0.12, 0.40
    baseline_seconds = perf_counter() - start
    representation = Representation()
    matrices = []
    for i, part in enumerate((fit, calibration, tune)):
        rows, audits = prepare_rows(part)
        matrices.append(
            representation.build(rows, audits, model.matrix(rows, audits), fit=i == 0)
        )
    development, details, pending, attribution = components(tune, model)
    baseline = metrics(tune, development, "emergency-incumbent-dev")
    print("Development incumbent", baseline["primary_score"], attribution, flush=True)
    training = {}
    runners = {}
    for name, (key, estimator) in estimators().items():
        start = perf_counter()
        estimator.fit(matrices[0][key], fit.true_emergency)
        calibrated = LogisticRegression().fit(
            raw(estimator, matrices[1][key]).reshape(-1, 1), calibration.true_emergency
        )
        training[name] = perf_counter() - start
        runners[name] = Candidate(representation, [(key, estimator, calibrated)])
        print(name, round(training[name], 2), flush=True)
    runners["ensemble"] = Candidate(
        representation,
        [
            runners[k].members[0]
            for k in (
                "enhanced_logistic",
                "linear_svm",
                "xgboost",
                "catboost",
                "lightgbm",
                "mlp",
            )
        ],
    )
    training["ensemble"] = sum(training.values())
    reference_matrix = model.matrix(*prepare_rows(tune))
    start = perf_counter()
    model.emergency.predict_proba(reference_matrix)
    incumbent_head_ms = (perf_counter() - start) * 1000 / len(tune)
    comparison = {}
    legacy_risk = np.array([row.get("legacy_risk", np.nan) for row in details])
    for name, candidate in runners.items():
        start = perf_counter()
        scores = candidate.on_matrix(matrices[2])
        latency = (perf_counter() - start) * 1000 / len(scores)
        scores[np.setdiff1d(np.arange(len(tune)), pending)] = np.nan
        trials = []
        for threshold, flag_threshold, weight, level_override in product(
            (0.10, 0.18, 0.28, 0.42, 0.52),
            (0.40, 0.55, 0.70),
            (0.0, 0.5, 1.0),
            (False, True),
        ):
            policy = dict(
                threshold=threshold,
                flag_threshold=flag_threshold,
                weight=weight,
                level_override=level_override,
            )
            combined = weight * legacy_risk + (1 - weight) * scores
            result = metrics(
                tune,
                enhanced_predictions(
                    details,
                    combined,
                    threshold,
                    development,
                    flag_threshold,
                    level_override,
                ),
                "emergency-candidate-dev",
            )
            trials.append((policy, result))
        safe = [trial for trial in trials if passes(trial[1], baseline)]
        recall_preserving = [
            trial for trial in trials if preserves_recall(trial[1], baseline)
        ]
        policy, best = max(
            safe or recall_preserving or trials,
            key=lambda trial: trial[1]["primary_score"],
        )
        comparison[name] = dict(
            **policy,
            safe=bool(safe),
            development=best,
            training_seconds=training[name],
            head_batch_ms_per_visit=latency,
            sweep=[
                {
                    **cut,
                    **{
                        key: summary[key]
                        for key in (
                            "primary_score",
                            "emergency_precision",
                            "strict_recall",
                            "n_missed_emergencies",
                        )
                    },
                }
                for cut, summary in trials
            ],
        )
        print(
            name,
            best["primary_score"],
            best["emergency_precision"],
            best["n_missed_emergencies"],
            flush=True,
        )
    eligible = [name for name in comparison if comparison[name]["safe"]]
    winner = max(
        eligible or list(comparison),
        key=lambda name: comparison[name]["development"]["primary_score"],
        default=None,
    )
    start = perf_counter()
    reference, held_details, held_pending, held_audit = components(verification, model)
    hold_elapsed = perf_counter() - start
    hold_baseline = metrics(verification, reference, "emergency-incumbent-verification")
    selected_result = None
    if winner:
        rows, audits = prepare_rows(verification)
        scores = np.full(len(rows), np.nan)
        start = perf_counter()
        pending_rows = [rows[i] for i in held_pending]
        pending_audits = [audits[i] for i in held_pending]
        sparse = model.matrix(pending_rows, pending_audits)
        scores[held_pending] = runners[winner].probability(
            pending_rows, pending_audits, sparse
        )
        policy = comparison[winner]
        legacy = np.array([row.get("legacy_risk", np.nan) for row in held_details])
        combined = policy["weight"] * legacy + (1 - policy["weight"]) * scores
        predictions = enhanced_predictions(
            held_details,
            combined,
            policy["threshold"],
            reference,
            policy["flag_threshold"],
            policy["level_override"],
        )
        extra_elapsed = perf_counter() - start
        selected_result = metrics(
            verification, predictions, "emergency-selected-verification"
        )
        selected_result["additional_batch_ms_per_visit"] = (
            extra_elapsed * 1000 / len(verification)
        )
    report = dict(
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        candidate_accepted=bool(
            eligible
            and selected_result
            and passes(selected_result, hold_baseline)
            and passes(
                selected_result,
                json.loads((ROOT / "ml/h1_results.json").read_text())["validation"],
            )
        ),
        partitions={
            "fit": len(fit),
            "calibration": len(calibration),
            "development": len(tune),
            "verification": len(verification),
        },
        incumbent_development=baseline,
        development_attribution=attribution,
        comparison=comparison,
        selection=winner,
        incumbent_verification=hold_baseline,
        verification_attribution=held_audit,
        incumbent_training_seconds=baseline_seconds,
        incumbent_head_batch_ms_per_visit=incumbent_head_ms,
        incumbent_audit_batch_ms_per_visit=hold_elapsed * 1000 / len(verification),
        selected_verification=selected_result,
    )
    if report["candidate_accepted"]:
        joblib.dump(
            {"shared": model, "head": runners[winner], "policy": comparison[winner]},
            WORK / "accepted-emergency-candidate.joblib",
            compress=3,
        )
    (WORK / "emergency-study.json").write_text(json.dumps(report, indent=2))
    print(
        "Verification",
        winner,
        hold_baseline["primary_score"],
        None if not selected_result else selected_result["primary_score"],
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
