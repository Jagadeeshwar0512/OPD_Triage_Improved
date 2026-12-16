from pathlib import Path
import json

import pandas as pd
import pytest

from ml.h1_data import MODEL, PACK, OUTPUT, prepare, labelled, read
from ml.h1_rules import PATTERNS, clean, rules, review_reason
from ml.h1_model import decide
from ml.h1_queue import schedule


@pytest.mark.parametrize(
    "age,months,pregnant,field,values,levels",
    [
        (30, None, None, "spo2_pct", (84, 85, 86), (1, 2, 2)),
        (30, None, None, "spo2_pct", (91, 92, 93, 94), (2, 3, 3, 5)),
        (30, None, None, "temp_c", (34.9, 35, 35.1), (2, 2, 5)),
        (30, None, None, "temp_c", (39, 39.1, 39.2), (5, 3, 3)),
        (0, 2, None, "temp_c", (35.9, 36, 36.1, 37.9, 38, 38.1), (2, 4, 4, 4, 2, 2)),
        (0, 3, None, "temp_c", (37.9, 38, 38.1), (5, 5, 5)),
        (0, 2, None, "pulse_bpm", (179, 180, 181), (4, 4, 2)),
        (0, 3, None, "pulse_bpm", (159, 160, 161), (5, 5, 2)),
        (2, None, None, "pulse_bpm", (159, 160, 161), (5, 5, 2)),
        (3, None, None, "pulse_bpm", (139, 140, 141), (5, 5, 2)),
        (7, None, None, "pulse_bpm", (59, 60, 61), (1, 5, 5)),
        (8, None, None, "pulse_bpm", (39, 40, 41, 119, 120, 121), (2, 2, 5, 5, 5, 2)),
        (
            16,
            None,
            None,
            "pulse_bpm",
            (39, 40, 41, 110, 111, 112, 130, 131, 132),
            (2, 2, 5, 5, 3, 3, 3, 2, 2),
        ),
        (0, 0, None, "bp_systolic", (59, 60, 61), (1, 4, 4)),
        (0, 1, None, "bp_systolic", (69, 70, 71), (1, 4, 4)),
        (1, 12, None, "bp_systolic", (71, 72, 73), (1, 5, 5)),
        (9, None, None, "bp_systolic", (87, 88, 89), (1, 5, 5)),
        (10, None, None, "bp_systolic", (79, 80, 81, 89, 90, 91), (1, 2, 2, 2, 2, 5)),
        (16, None, None, "bp_systolic", (219, 220, 221), (5, 2, 2)),
        (
            30,
            None,
            "Y",
            "bp_systolic",
            (139, 140, 141, 159, 160, 161),
            (5, 3, 3, 3, 2, 2),
        ),
        (
            30,
            None,
            "Y",
            "bp_diastolic",
            (89, 90, 91, 109, 110, 111),
            (5, 3, 3, 3, 2, 2),
        ),
    ],
)
def test_exact_vital_boundaries(age, months, pregnant, field, values, levels):
    for value, level in zip(values, levels):
        row = dict(age_years=age, age_months=months, pregnant=pregnant)
        if field == "bp_systolic":
            row["bp_diastolic"] = 30
        if field == "bp_diastolic":
            row["bp_systolic"] = 130
        row[field] = value
        assert min((e["level"] for e in rules(row, clean(row))), default=5) == level


@pytest.mark.parametrize(
    "row,key,value,state",
    [
        ({}, "temp_c", None, "missing"),
        ({"temp_c": 104}, "temp_c", 40, "converted"),
        ({"temp_c": 23}, "temp_c", None, "invalid"),
        ({"spo2_pct": 999}, "spo2_pct", None, "invalid"),
        ({"pulse_bpm": "bad"}, "pulse_bpm", None, "invalid"),
        ({"bp_systolic": 0, "bp_diastolic": 0}, "bp_systolic", None, "missing"),
        ({"bp_systolic": 180}, "bp_systolic", None, "suspicious"),
        ({"bp_systolic": 60, "bp_diastolic": 90}, "bp_diastolic", None, "suspicious"),
    ],
)
def test_clean_preserves_raw(row, key, value, state):
    assert clean(row)[key] == dict(raw=row.get(key), value=value, status=state)


def test_critical_precedence_and_multilabel():
    def forbidden():
        raise AssertionError("Critical path attempted model access")

    row = dict(age_years=3, chief_complaint="Snakebite and slurred speech", spo2_pct=82)
    result = decide([row], forbidden)[0]
    assert result["priority"] == 1 and result["department"] == "Emergency/Casualty"
    assert result["red_flags"] == ["RF_SNAKEBITE", "RF_STROKE_SIGNS"]
    assert review_reason({"age_years": 0}, clean({}))
    assert (
        decide(
            [
                dict(
                    age_years=45, chief_complaint="denies snakebite", pregnant="unknown"
                )
            ],
            lambda: None,
        )[0]["red_flags"]
        == []
    )


def test_official_integrity_and_code_coverage():
    totals = prepare()
    assert (totals["train"], totals["test"], totals["arrivals"]) == (21455, 8872, 30327)
    assert {"RF_" + code for code in PATTERNS} | {"RF_HIGH_FEVER_INFANT"} == set(
        read("red_flag_codes").code
    )
    from backend.app.services.catalog import DEPARTMENTS

    assert list(DEPARTMENTS) == read("departments").department.tolist()


def test_two_doctors_and_fifo_ties():
    day = pd.DataFrame(
        dict(
            visit_id=list("ABCDE"),
            token_no=range(5),
            opd_date=["2026-08-27"] * 5,
            arrival_ts=["2026-08-27T08:00:00"] * 3 + ["2026-08-27T08:01:00"] * 2,
            consult_minutes=[5] * 5,
            triage_level=[5, 5, 5, 1, "ABSTAIN"],
        )
    )
    fcfs, _, _ = schedule(day, False)
    priority, busy, capacity = schedule(day, True)
    assert fcfs == {"A": 0, "B": 0, "C": 5, "D": 4, "E": 9}
    assert priority == {"A": 0, "B": 0, "D": 4, "E": 4, "C": 10}
    assert busy == 25 and capacity == 30


def test_shared_live_and_batch_pipeline(client, app):
    from backend.app.schemas import IntakeInput
    from backend.app.safety.engine import official_row
    from test_workflow import register, evaluate

    visit = evaluate(client, register(client, "flags"))
    raw = official_row(IntakeInput.model_validate(visit["intake"]))
    batch = decide([raw], app.state.models.get)[0]
    for field in ("priority", "department", "red_flags", "source", "audit"):
        assert visit["assessment"][field] == batch[field]


@pytest.mark.skipif(not MODEL.exists(), reason="Local finalized LR artifact required")
def test_original_lr_live_and_batch(client, app, monkeypatch):
    from backend.app.services.assessment import ModelStore
    from backend.app.schemas import IntakeInput
    from backend.app.safety.engine import official_row
    from ml.h1 import predict
    from ml.h1_model import load_original_lr
    from test_workflow import register, evaluate

    monkeypatch.setenv("OPD_TRIAGE_MODEL", "deep")
    app.state.models = ModelStore(MODEL.parent)
    visit = evaluate(client, register(client, gender="female", arrival_mode="walk-in"))
    assert visit["assessment"]["source"] == "official_dataset_model"
    raw = official_row(IntakeInput.model_validate(visit["intake"]))
    raw.update(visit_id="OPD-DEMO", arrival_ts="2026-08-04T09:00:00")
    response = client.post("/api/intake/h1-assessment", json=raw)
    assert response.status_code == 200, response.text
    live = response.json()
    batch = predict(pd.DataFrame([raw]), load_original_lr(MODEL)).iloc[0]
    assert batch.triage_level == live["triage_level"] == visit["assessment"]["priority"]
    assert batch.department == live["department"] == visit["assessment"]["department"]
    assert batch.red_flags == ";".join(live["red_flags"]) == ";".join(visit["assessment"]["red_flags"])
    assert batch.confidence == pytest.approx(live["confidence"])


def test_unrecognized_model_is_unavailable(tmp_path):
    from backend.app.services.assessment import ModelStore
    from ml.h1_model import load_original_lr

    store = ModelStore(tmp_path)
    store.path.write_bytes(b"unrecognized checkpoint")
    with pytest.raises(ValueError, match="Original Logistic Regression"):
        load_original_lr(store.path)
    assert store.get() is None


def test_upgrade_preserves_legacy_department_and_rows(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    url = "sqlite:///" + (tmp_path / "legacy.sqlite3").as_posix()
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "0002")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO departments (name) VALUES ('Gastroenterology')"))
    command.upgrade(config, "head")
    with engine.connect() as conn:
        names = conn.execute(text("SELECT name FROM departments")).scalars().all()
        assert (
            "Gastroenterology" in names
            and "Emergency/Casualty" in names
            and len(names) == 14
        )


def test_official_json_endpoint_accepts_csv_fields(client, app):
    row = dict(
        visit_id="OPD-DEMO",
        arrival_ts="2026-08-04T09:00:00",
        age_years=0,
        age_months=2,
        sex="F",
        pregnant="",
        arrival_mode="brought by family",
        temp_c=101.3,
        spo2_pct="",
        chief_complaint="fever",
    )
    response = client.post("/api/intake/h1-assessment", json=row)
    assert response.status_code == 200
    assert response.json()["triage_level"] == 2
    assert response.json()["red_flags"] == ["RF_HIGH_FEVER_INFANT"]
    assert response.json()["measurements"]["temp_c"]["status"] == "converted"
    assert client.get("/api/queue").json()["total"] == 0


@pytest.mark.parametrize(
    "fault", ["duplicate", "missing", "unknown department", "unknown flag"]
)
def test_label_join_rejects_corrupt_inputs(monkeypatch, fault):
    from ml import h1_data

    original = h1_data.read

    def changed(name):
        rows = original(name)
        if name == "train_labels":
            if fault == "duplicate":
                return pd.concat([rows, rows.iloc[[0]]])
            if fault == "missing":
                return rows.iloc[1:]
            if fault == "unknown department":
                rows.loc[0, "department"] = "Unlisted"
            if fault == "unknown flag":
                rows.loc[0, "red_flags"] = "RF_UNLISTED"
        return rows

    monkeypatch.setattr(h1_data, "read", changed)
    with pytest.raises(ValueError):
        h1_data.labelled()


@pytest.mark.parametrize(
    "fault",
    [
        "extra column",
        "missing visit",
        "duplicate ID",
        "noncanonical code",
        "duplicate flags",
        "invalid confidence",
    ],
)
def test_submission_rejects_format_errors(tmp_path, fault):
    from ml.h1 import validate
    from ml.h1_data import SUB

    df = pd.read_csv(SUB, dtype=str, keep_default_na=False)
    if fault == "extra column":
        df["extra"] = ""
    elif fault == "missing visit":
        df = df.iloc[1:]
    elif fault == "duplicate ID":
        df.loc[1, "visit_id"] = df.loc[0, "visit_id"]
    elif fault == "noncanonical code":
        df.loc[0, "red_flags"] = "rf_snakebite"
    elif fault == "duplicate flags":
        df.loc[0, "red_flags"] = "RF_SNAKEBITE;RF_SNAKEBITE"
    else:
        df.loc[0, "confidence"] = "1.01"
    path = tmp_path / "invalid.csv"
    df.to_csv(path, index=False)
    with pytest.raises((ValueError, SystemExit)):
        validate(path)
