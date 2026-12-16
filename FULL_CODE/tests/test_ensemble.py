"""Optional synthetic H1 integration checks. Run after train_ensemble.bat."""

import copy

import joblib
import numpy as np
import pytest

pytest.importorskip("catboost")
pytest.importorskip("lightgbm")
torch = pytest.importorskip("torch")
from ml.ensemble.checkpoints import DIR, data, split
from ml.ensemble.folds import window
from ml.ensemble.inference import Blend, select
from ml.h1_data import MODEL
from ml.h1_model import decide


def test_windows():
    frame = data()
    seen = set()
    for start, end in ((18, 21), (21, 23), (23, 25), (25, 27), (27, 30)):
        train = split(frame, start)
        test = window(frame, start, end)
        assert train.arrival_ts.max() < test.arrival_ts.min()
        assert not set(train.visit_id).intersection(test.visit_id)
        assert not seen.intersection(test.visit_id)
        seen.update(test.visit_id)
    assert len(seen) == 21455 - 11846


def test_calibration():
    p = np.array([[0, 0], [0.1, 0.2], [0.7, 0.6], [1, 1]])
    model = Blend(["LR", "Cat"]).fit(p, [0, 0, 1, 1], p * 0.95, [0, 0, 1, 1])
    calibrated = model.predict(p)
    assert np.isfinite(calibrated).all()
    assert np.all(np.diff(calibrated) > 0)


@pytest.fixture(scope="module")
def candidate():
    path = DIR / "candidate.joblib"
    if not path.exists():
        pytest.skip("Run train_ensemble.bat first")
    model = select(None, path)
    assert model is not None
    return model


def test_rules_and_review(candidate):
    rows = [
        {"age_years": 30, "spo2_pct": 80},
        {"age_years": 30},
        {"age_years": 30, "pulse_bpm": 999, "chief_complaint": "pain"},
    ]
    out = decide(rows, lambda: pytest.fail("Rules/review should bypass inference"))
    assert out[0]["priority"] == 1 and out[0]["department"] == "Emergency/Casualty"
    assert all(x["source"] == "manual_review" and x["reasons"] for x in out[1:])


def test_roundtrip_and_failure(candidate, monkeypatch, tmp_path):
    rows = [
        {"age_years": 36, "chief_complaint": t}
        for t in ("सिर दर्द", "bukhaar nahi hai", "తలనొప్పి")
    ]
    original = copy.copy(candidate)
    del original.hybrid
    assert select(original) is original
    assert select(original, tmp_path / "missing") is original
    expected = decide(rows, lambda: original)
    assert all(
        r["source"] == "official_dataset_model" for r in decide(rows, lambda: candidate)
    )
    for bad in (lambda *args: np.full(3, np.nan), lambda *args: 1 / 0):
        monkeypatch.setattr(candidate.hybrid, "predict", bad)
        assert decide(rows, lambda: candidate) == expected


def test_original_artifact():
    assert not hasattr(joblib.load(MODEL), "hybrid")


def test_candidate_api(client, app, candidate, monkeypatch):
    monkeypatch.setattr(app.state.models, "get", lambda: candidate)
    row = {
        "visit_id": "OPD-DEMO",
        "arrival_ts": "2026-08-04T09:00:00",
        "age_years": 32,
        "sex": "M",
        "pregnant": "N",
        "arrival_mode": "walk-in",
        "chief_complaint": "headache since yesterday",
    }
    response = client.post("/api/intake/h1-assessment", json=row)
    assert response.status_code == 200
    assert (
        response.json()["triage_level"]
        == decide([row], lambda: candidate)[0]["priority"]
    )
    assert client.get("/api/queue").json()["total"] == 0


def test_cnn_devices():
    from ml.ensemble.base import Net

    net = Net(4, 3).eval()
    x = torch.ones((3, 12), dtype=torch.long)
    z = torch.ones((3, 3))
    baseline = net(x, z)
    assert baseline.shape == (3,)
    if torch.cuda.is_available():
        torch.testing.assert_close(net.cuda()(x.cuda(), z.cuda()).cpu(), baseline)
