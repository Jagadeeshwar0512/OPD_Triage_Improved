from pathlib import Path
from threading import Lock
import logging
import os

import joblib

from ml.h1_model import decide
from ..safety.engine import official_row
from ..schemas import VITAL_LABELS
from .language import lexicon_extract


class ModelStore:
    def __init__(self, path: Path):
        self.path = path / "h1.joblib"
        self.lock = Lock()
        self.stamp = self.bundle = None

    def get(self):
        with self.lock:
            choice = os.getenv("OPD_TRIAGE_MODEL", "logistic")
            if choice == "deep":
                try:
                    from ml.deep_learning.inference import candidate

                    return candidate()
                except Exception:
                    logging.exception("Deep learning unavailable, requesting nurse review")
                    return None
            if choice != "logistic":
                return None
            try:
                stamp = self.path.stat().st_mtime_ns
                if stamp != self.stamp:
                    self.bundle = joblib.load(self.path)
                    self.stamp = stamp
                return self.bundle
            except (OSError, ValueError, EOFError, ImportError):
                return None


def assess(intake, rules, processor, store, flags, confirmed=None, scenario=None):
    row = official_row(intake)
    try:
        result = decide(
            [row],
            lambda: None if scenario == "model_unavailable" else store.get(),
            flags,
        )[0]
    except Exception:
        logging.exception("Official assessment inference failed")
        result = decide([row], lambda: None, flags)[0]
    extraction = lexicon_extract(intake.complaint, intake.language)
    priority = result["priority"]
    evidence = result["evidence"].copy()
    for code in result["red_flags"]:
        if not any(e["id"] == code for e in evidence):
            evidence.append(dict(id=code, message=code, level=2))
    for item in evidence:
        if item["id"].startswith("RF_"):
            item["message"] = item["id"][3:].replace("_", " ").capitalize()
    return {
        **result,
        "status": "abstained"
        if priority is None
        else "emergency"
        if priority <= 2
        else "suggested",
        "flags": evidence,
        "missing": [
            dict(
                field=k,
                label=v,
                state="unavailable" if k in intake.vitals.unavailable else "missing",
            )
            for k, v in VITAL_LABELS.items()
            if getattr(intake.vitals, k) is None
        ],
        "symptoms": [s.as_dict() for s in extraction.symptoms],
        "language": extraction.language,
        "confirmed_symptoms": confirmed,
        "nlp_mode": "h1_multilingual",
        "scores": None,
        "features": [item["message"] for item in evidence],
        "simulated_model_priority": 5 if scenario == "emergency_override" else None,
    }
