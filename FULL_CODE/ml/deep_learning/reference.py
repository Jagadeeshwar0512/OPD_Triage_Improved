"""Reconstruct only the historical binary head for PR analysis."""

import numpy as np

from ..h1_data import INPUT, read
from ..h1_model import Predictor, linear
from ..h1_rules import clean
from .text import OUT


def reference(frame, b):
    path = OUT / "lr-probabilities.npy"
    if not path.exists():
        model = Predictor(read("red_flag_codes").code)

        def matrix(df, fit):
            rows = df[INPUT].to_dict("records")
            return model.matrix(rows, list(map(clean, rows)), fit)

        head = linear().fit(matrix(frame[:b], True), frame[:b].true_emergency)
        np.save(path, head.predict_proba(matrix(frame[b:], False))[:, 1])
    return np.load(path)
