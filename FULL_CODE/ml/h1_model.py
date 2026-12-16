"""Shared batch and single-visit H1 predictor. All fitted features use intake information."""

import hashlib
import logging
import re
from collections import Counter

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

from .h1_rules import clean, normal, rules, review_reason


# Recorded in emergency_joint_results.json when the original deployment was verified.
ORIGINAL_LR_SHA256 = "afd3e9803936dc801c8febfa0e6d2ad0e7bc7288eb01c8ac82187be7022933bf"


def load_original_lr(path):
    with path.open("rb") as artifact:
        if hashlib.file_digest(artifact, "sha256").hexdigest() != ORIGINAL_LR_SHA256:
            raise ValueError(f"Expected the finalized Original Logistic Regression artifact at {path}")
        artifact.seek(0)
        return joblib.load(artifact)


def features(row, audit):
    text = normal(row.get("chief_complaint"))
    context = " ".join(
        normal(row.get(k)) for k in ("known_conditions", "current_medications")
    )
    age = float(row["age_years"])
    attributes = {
        "age": age / 100,
        "age_band": str(int(age) // 5),
        "child": float(age < 12),
    }
    for key in ("sex", "pregnant", "arrival_mode"):
        attributes[key] = str(row.get(key) or "unknown")
    if row.get("age_months") not in (None, ""):
        attributes["months"] = float(row["age_months"]) / 24
    for key, value in audit.items():
        attributes[key + "_state"] = value["status"]
        if value["value"] is not None:
            attributes[key] = value["value"] / 100
            attributes[key + "_band"] = str(
                int(value["value"] // (1 if key == "temp_c" else 5))
            )
    return text + " conditions " + context, attributes


def linear():
    return LogisticRegression(
        C=9, solver="liblinear", dual=True, random_state=42, max_iter=250
    )


class Predictor:
    def __init__(self, codes, family="logistic"):
        self.family = family
        self.codes = list(codes)
        self.char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=75000,
        )
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.structured = DictVectorizer()
        self.emergency_threshold = 0.16
        self.flag_threshold = 0.25

    def matrix(self, rows, audits, fit=False):
        text, attrs = zip(*(features(r, a) for r, a in zip(rows, audits)))
        fn = "fit_transform" if fit else "transform"
        return hstack(
            [
                getattr(self.char, fn)(text) * 3,
                getattr(self.word, fn)(text) * 2,
                getattr(self.structured, fn)(attrs) * 0.6,
            ],
            format="csr",
        )

    def fit(self, frame):
        rows = frame.to_dict("records")
        x = self.matrix(rows, [clean(r) for r in rows], fit=True)
        classifier = (
            linear()
            if self.family == "logistic"
            else SGDClassifier(
                loss="log_loss", alpha=0.00002, random_state=42, max_iter=2000, tol=1e-5
            )
        )
        self.level = OneVsRestClassifier(classifier).fit(x, frame.triage_level)
        self.department = OneVsRestClassifier(classifier).fit(x, frame.department)
        from sklearn.base import clone

        self.emergency = clone(classifier).fit(x, frame.true_emergency)
        flags = [set(v.split(";")) for v in frame.red_flags]
        self.flags = OneVsRestClassifier(
            clone(classifier).set_params(class_weight="balanced")
        ).fit(
            x,
            np.array([[code in fs for code in self.codes] for fs in flags], dtype=int),
        )
        return self


def decide(rows, get_model, previous=None):
    audits = [clean(r) for r in rows]
    output, pending = [], []
    for i, (row, audit) in enumerate(zip(rows, audits)):
        evidence = rules(row, audit)
        if previous:
            seen = {item["id"] for item in evidence}
            evidence.extend(item for item in previous if item["id"] not in seen)
        floor = min((e.get("level", 1) for e in evidence), default=5)
        codes = sorted(e["id"] for e in evidence if e["id"].startswith("RF_"))
        result = dict(
            priority=None,
            department=None,
            red_flags=codes,
            evidence=evidence,
            audit=audit,
            confidence=None,
            reasons=[],
            source="manual_review",
        )
        if floor <= 2:
            result.update(
                priority=floor,
                department="Emergency/Casualty",
                source="emergency_rules",
            )
        else:
            reason = review_reason(row, audit)
            if reason:
                result["reasons"].append(reason)
            else:
                pending.append(i)
        output.append(result)
    if not pending:
        return output
    model = get_model()
    if model is None:
        for i in pending:
            output[i]["reasons"].append("Model unavailable. Send to nurse now.")
        return output
    try:
        x = model.matrix([rows[i] for i in pending], [audits[i] for i in pending])
    except Exception:
        if not getattr(model, "neural", False):
            raise
        for i in pending:
            output[i]["reasons"].append("Model unavailable. Send to nurse now.")
        return output
    levels = model.level.predict_proba(x)
    departments = model.department.predict_proba(x)
    emergency = model.emergency.predict_proba(x)[:, 1]
    threshold, flag = model.emergency_threshold, model.flag_threshold
    hybrid = getattr(model, "hybrid", None)
    if hybrid is not None:
        try:
            risk = np.asarray(
                hybrid.predict(
                    [rows[i] for i in pending], [audits[i] for i in pending], x
                )
            )
            if risk.shape != emergency.shape or not np.all((risk >= 0) & (risk <= 1)):
                raise ValueError("Invalid hybrid probability")
            if not (0 < hybrid.threshold < 1 and 0 < hybrid.flag < 1):
                raise ValueError("Invalid hybrid thresholds")
            emergency, threshold, flag = risk, hybrid.threshold, hybrid.flag
        except Exception:
            logging.getLogger(__name__).exception(
                "Hybrid inference failed, using original LR policy"
            )
    flags = model.flags.predict_proba(x)
    for j, i in enumerate(pending):
        result = output[i]
        codes = [c for c, p in zip(model.codes, flags[j]) if p >= flag]
        probabilities = levels[j]
        prediction = int(model.level.classes_[probabilities.argmax()])
        floor = min((e["level"] for e in result["evidence"]), default=5)
        level = min(
            prediction,
            floor,
            2 if codes or emergency[j] >= threshold else 5,
        )
        dept = next(
            d
            for d in model.department.classes_[np.argsort(-departments[j])]
            if d != "Emergency/Casualty"
        )
        if level <= 2:
            dept = "Emergency/Casualty"
        elif float(rows[i]["age_years"]) < 12 and dept in (
            "General Medicine",
            "Pulmonology/Chest & TB",
        ):
            dept = "Paediatrics"
        result.update(
            priority=level,
            department=dept,
            red_flags=codes,
            model_priority=prediction,
            confidence=float(probabilities[level - 1]),
            source="official_dataset_model",
        )
        if level != prediction:
            result["reasons"].append(
                f"Priority changed from {prediction} to {level} by the safety policy."
            )
    return output
