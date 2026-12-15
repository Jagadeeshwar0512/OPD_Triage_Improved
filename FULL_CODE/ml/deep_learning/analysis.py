"""Aggregate diagnostics only. No row identifiers in public reports."""

import re

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from ..h1_data import INPUT
from ..h1_rules import NEG, clean, rules


def interval(n, d):
    if not d:
        return None
    p = n / d
    z = 1.96
    center = (p + z * z / (2 * d)) / (1 + z * z / d)
    radius = z * np.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / (1 + z * z / d)
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def cohorts(frame):
    age = frame.age_years
    masks = {
        "all": age >= 0,
        "under_2": age < 2,
        "2_to_11": age.between(2, 11),
        "12_to_64": age.between(12, 64),
        "65_plus": age >= 65,
    }
    for value in frame.pregnant.unique():
        masks["pregnant_" + (value or "blank")] = frame.pregnant == value
    text = frame.chief_complaint
    for key, pat in {
        "devanagari": r"[\u0900-\u097f]",
        "bengali": r"[\u0980-\u09ff]",
        "telugu": r"[\u0c00-\u0c7f]",
        "tamil": r"[\u0b80-\u0bff]",
        "latin": r"[a-zA-Z]",
        "negation": NEG,
        "history": r"(?i)\b(?:previous|past|history|old|ago|resolved)\b",
    }.items():
        masks[key] = text.map(lambda x, pat=pat: bool(re.search(pat, x)))
    masks["mixed_script"] = masks["latin"] & (
        masks["devanagari"] | masks["bengali"] | masks["telugu"] | masks["tamil"]
    )
    masks["complaint_both_labels"] = (
        frame.groupby("chief_complaint").true_emergency.transform("nunique") > 1
    )
    audits = [clean(r) for r in frame[INPUT].to_dict("records")]
    for status in ("missing", "invalid", "suspicious"):
        masks[status] = np.array(
            [any(v["status"] == status for v in a.values()) for a in audits]
        )
    masks["no_missing"] = ~masks["missing"]
    return {k: np.array(v) for k, v in masks.items() if v.any()}


def counts(y, pos, ab):
    tp = int(sum(pos & y))
    fp = int(sum(pos & ~y))
    fn = int(sum(~pos & y))
    caught = int(sum((pos | ab) & y))
    return {
        "n": len(y),
        "emergencies": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": len(y) - tp - fp - fn,
        "emergency_precision": tp / (tp + fp) if tp + fp else None,
        "strict_recall": tp / (tp + fn) if tp + fn else None,
        "official_recall": caught / (tp + fn) if tp + fn else None,
        "emergency_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision_ci": interval(tp, tp + fp),
        "strict_ci": interval(tp, tp + fn),
        "official_ci": interval(caught, tp + fn),
    }


def diagnostics(frame, pred, p, model=None, probs=None):
    y = frame.true_emergency.to_numpy(bool)
    level = pred.triage_level.astype(str)
    pos = level.isin(["1", "2"]).to_numpy()
    ab = (level == "ABSTAIN").to_numpy()
    appropriate = ab & (y | (frame.assessable.to_numpy() == 0))
    masks = cohorts(frame)
    groups = {k: counts(y[m], pos[m], ab[m]) for k, m in masks.items()}
    evidence = [rules(r, clean(r)) for r in frame[INPUT].to_dict("records")]
    mandatory = np.array(
        [min((e.get("level", 1) for e in es), default=5) for es in evidence]
    )
    rule = mandatory <= 2
    learned = ~rule & ~ab
    triggers = {"rule": rule, "model": learned & pos, "review": ab}
    for code in {e["id"] for es in evidence for e in es}:
        triggers[code] = rule & np.array(
            [any(e["id"] == code for e in es) for es in evidence]
        )
    if model:
        triggers.update(
            binary=learned & (p >= model.emergency_threshold),
            triage=learned & (probs[0].argmax(1) < 2),
            flags=learned & (probs[3].max(1) >= model.flag_threshold),
        )
    errors = {
        k: {
            "fp": int(sum(m & pos & ~y)),
            "fn": int(sum(m & ~pos & y)),
            "missed": int(sum(m & ~pos & ~ab & y)),
        }
        for k, m in {**masks, **triggers}.items()
    }
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(
        **groups.pop("all"),
        subgroups=groups,
        errors=errors,
        rule_regressions=int(
            sum(
                rule
                & (
                    (level.to_numpy() != mandatory.astype(str))
                    | (pred.department.to_numpy() != "Emergency/Casualty")
                )
            )
        ),
        appropriate=int(sum(appropriate)),
        unnecessary=int(sum(ab & ~appropriate)),
        abstention_rate=ab.mean(),
        exact_accuracy_all=float(
            (level.to_numpy() == frame.triage_level.astype(str).to_numpy()).mean()
        ),
        pr_auc=float(auc(recall, precision)),
        average_precision=float(average_precision_score(y, p)),
    )
