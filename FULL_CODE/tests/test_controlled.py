import joblib
import numpy as np
import pytest

pytest.importorskip("torch")
from ml.controlled_flags import Detector
from ml.h1_model import decide
from ml.h1_rules import present
from ml.controlled_experiment import OUT
from ml.h1 import validate


def test_failing_detector_uses_original_flags(monkeypatch):
    class Original:
        def predict_proba(self, x):
            return np.array([[0.2, 0.6]])

    model = Detector(Original(), [], None, 0.5, np.array([0.3, 0.3]))
    monkeypatch.setattr(model, "neural_scores", lambda x: 1 / 0)
    assert (model.predict_proba(None) >= 0.5).tolist() == [[False, True]]


def test_negation():
    assert not present("chest pain", "no chest pain")


def test_candidate_policy():
    path = OUT / "C.joblib"
    if not path.exists():
        pytest.skip("Train candidate first")
    model = joblib.load(path)
    rows = [
        dict(age_years=35, chief_complaint="सिर दर्द"),
        dict(age_years=35),
        dict(age_years=35, pulse_bpm=999),
        dict(age_years=35, spo2_pct=80),
    ]
    result = decide(rows, lambda: model)
    assert result[0]["source"] == "official_dataset_model"
    assert all(r["priority"] is None for r in result[1:3])
    assert result[-1]["department"] == "Emergency/Casualty"
    assert result[-1]["priority"] == 1


def test_candidate_submission():
    path = OUT / "candidate_submission.csv"
    if not path.exists():
        pytest.skip("Evaluate candidate first")
    validate(path)
