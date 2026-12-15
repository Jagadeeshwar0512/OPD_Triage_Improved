"""Synthetic-only compatibility and safety checks."""

import numpy as np
import pytest

from backend.app.services.assessment import ModelStore
from ml.h1_data import PACK, read
from ml.h1_model import decide
from ml.h1_rules import clean

torch = pytest.importorskip("torch")
from ml.deep_learning.evaluate import eligible
from ml.deep_learning.model import Adapter, Inputs, Network
from ml.deep_learning.text import prompt
from ml.deep_learning.train import load, save, splits

ROW = {
    "age_years": 34,
    "sex": "M",
    "pregnant": "N",
    "arrival_mode": "walk-in",
    "chief_complaint": "mild rash",
    "known_conditions": "none",
    "current_medications": "none",
    "temp_c": 37,
    "pulse_bpm": 80,
    "spo2_pct": 99,
    "bp_systolic": 120,
    "bp_diastolic": 80,
}


@pytest.fixture
def state():
    if not PACK.exists():
        pytest.skip("Local official package required")
    inputs = Inputs("basic")
    x = inputs.transform([ROW] * 3, [clean(ROW)] * 3, True)
    dims = [v.shape[1] for v in x]
    net = Network(*dims)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.heads[0].bias[4] = 4
        net.heads[3].bias[:2] = 5
    return {
        "inputs": inputs,
        "dims": dims,
        "weights": net.state_dict(),
        "codes": read("red_flag_codes").code.tolist(),
        "departments": read("departments").department.tolist(),
        "policy": [1, 0, 0.9, 0.9],
    }


@pytest.mark.skipif(not PACK.exists(), reason="Local official package required")
def test_split():
    frame, a, b = splits()
    assert frame.iloc[a].arrival_ts.startswith("2026-08-23")
    assert frame.iloc[b].arrival_ts.startswith("2026-08-27")
    assert frame.visit_id.is_unique and not set(frame[:b].visit_id) & set(
        frame[b:].visit_id
    )


def test_boundaries_and_leakage(state):
    row = dict(ROW, chief_complaint="no दर्द లేదు இல்லை নেই nahi")
    assert row["chief_complaint"] in prompt(row)
    assert "current_medications:" in prompt(row)
    changed = dict(
        row,
        visit_id="hidden",
        arrival_ts="future",
        triage_level=1,
        department="other",
        red_flags="RF",
    )
    assert prompt(row) == prompt(changed)
    for t in state["inputs"].transform([row, changed], [clean(row), clean(changed)]):
        assert torch.equal(t[0], t[1])
    assert clean(dict(row, temp_c=100))["temp_c"]["status"] == "converted"
    assert clean(dict(row, spo2_pct=""))["spo2_pct"]["status"] == "missing"


def test_checkpoint_cpu(state, tmp_path):
    path = tmp_path / "test.pt"
    save(state, path)
    model = Adapter(load(path), "cpu")
    assert list(model.level.classes_) == [1, 2, 3, 4, 5]
    assert list(model.department.classes_) == read("departments").department.tolist()
    p = model.matrix([ROW], [clean(ROW)])
    assert [x.shape for x in p] == [(1, 5), (1, 2), (1, 13), (1, 30)]
    for i, t in enumerate(Adapter(state, "cpu").matrix([ROW], [clean(ROW)])):
        assert np.array_equal(t, p[i]) and ((0 <= t) & (t <= 1)).all()
        if i < 3:
            assert np.isclose(t.sum(), 1)
    r = decide([ROW], lambda: model)[0]
    assert r["red_flags"] == state["codes"][:2]
    assert r["priority"] == 2 and r["department"] == "Emergency/Casualty"


@pytest.mark.parametrize(
    "change",
    [
        {"spo2_pct": 80},
        {"age_years": 0, "age_months": 1, "temp_c": 39},
        {"sex": "F", "pregnant": "Y", "bp_systolic": 170},
        {"chief_complaint": "chest pain"},
        {"bp_diastolic": 130},
        {"pulse_bpm": 900},
        {"chief_complaint": "", "pulse_bpm": "", "temp_c": "", "spo2_pct": ""},
    ],
)
def test_rule_parity(state, change):
    rows = [dict(ROW, **change)]
    result = decide(rows, lambda: Adapter(state, "cpu"))
    assert result == decide(rows, lambda: None)
    assert result[0]["source"] in ("manual_review", "emergency_rules")


def test_store(state, tmp_path, monkeypatch):
    import joblib

    from ml.deep_learning import inference

    joblib.dump("legacy", tmp_path / "h1.joblib")
    store = ModelStore(tmp_path)
    monkeypatch.delenv("OPD_TRIAGE_MODEL", raising=False)
    assert store.get() == "legacy"
    monkeypatch.setenv("OPD_TRIAGE_MODEL", "deep")
    model = Adapter(state, "cpu")
    monkeypatch.setattr(inference, "candidate", lambda: model)
    assert store.get() is model
    with torch.no_grad():
        model.net.heads[1].bias.fill_(float("nan"))
    for row, priority in [(ROW, None), (dict(ROW, spo2_pct=80), 1)]:
        assert decide([row], store.get)[0]["priority"] == priority
    monkeypatch.setattr(inference, "candidate", lambda: 1 / 0)
    assert store.get() is None
    assert not eligible({"emergency_precision": 0.6}, {})


def test_corrupt_checkpoint(state):
    with pytest.raises(ValueError):
        Adapter(dict(state, codes=["RF"] * 30), "cpu")
    with pytest.raises(ValueError):
        Adapter(dict(state, policy=[1, 0, float("nan"), 0.4]), "cpu")


def test_previous_emergency_evidence(state):
    prior = [{"id": "RF_TEST", "level": 1}]
    assert decide([ROW], lambda: Adapter(state, "cpu"), prior) == decide(
        [ROW], lambda: None, prior
    )


def test_binary_and_ordinal_escalation(state):
    state["policy"] = [1, 0, 0.4, 0.999]
    model = Adapter(state, "cpu")
    assert decide([ROW], lambda: model)[0]["priority"] == 2
    model.emergency_threshold = 0.99
    with torch.no_grad():
        model.net.heads[0].bias[0] = 8
    assert decide([ROW], lambda: model)[0]["priority"] == 1
