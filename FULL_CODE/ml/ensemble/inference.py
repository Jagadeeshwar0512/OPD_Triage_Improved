import logging

import joblib
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


def logits(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


class Blend:
    def __init__(self, members, weighted=False):
        self.members = members
        self.meta = None if weighted else LogisticRegression(C=0.2)

    def raw(self, p):
        if self.meta is None:
            return np.average(p, axis=1, weights=[0.5, 0.25, 0.25])
        return self.meta.predict_proba(logits(p))[:, 1]

    def fit(self, oof, y, calibration, target):
        if self.meta is not None:
            self.meta.fit(logits(oof), y)
        self.platt = LogisticRegression(C=10).fit(
            logits(self.raw(calibration))[:, None], target
        )
        return self

    def predict(self, p):
        return self.platt.predict_proba(logits(self.raw(p))[:, None])[:, 1]


class Hybrid:
    def __init__(self, bases, blend, threshold, flag):
        self.bases = bases
        self.blend = blend
        self.threshold = threshold
        self.flag = flag

    def predict(self, rows, audits, x):
        return self.blend.predict(
            self.bases.predict(rows, audits, x, self.blend.members)
        )


def select(original, path=None):
    """Explicit opt-in for trusted historical bundles only. Default is unchanged."""
    if path is None:
        return original
    try:
        candidate = joblib.load(path)
        if not isinstance(candidate.hybrid, Hybrid):
            raise TypeError("Invalid ensemble")
        return candidate
    except Exception:
        logging.getLogger(__name__).exception(
            "Hybrid unavailable, retaining supplied model"
        )
        return original
