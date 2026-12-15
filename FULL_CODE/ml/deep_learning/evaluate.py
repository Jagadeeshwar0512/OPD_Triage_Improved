"""Historical comparison. Never refit or select thresholds on these visits."""

import hashlib
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from ..h1 import REPORT, predict, validate
from ..h1_data import INPUT, MODEL, ROOT, WORK, read, require
from ..h1_model import Predictor, decide
from .analysis import diagnostics
from .calibration import predictions, replay, scored
from .model import Adapter
from .reference import reference
from .run import dump
from .text import DEVICE, ENC, OUT
from .train import data, load, splits, vectors

RESULTS = ROOT / "ml/deep_learning_results.json"


def latency(model, hold):
    times = []
    for row in hold[INPUT].to_dict("records"):
        start = perf_counter()
        result = decide([row], lambda: model)[0]
        require(
            not any("unavailable" in r for r in result["reasons"]), "Inference failed"
        )
        if result["source"] == "official_dataset_model":
            times.append(1000 * (perf_counter() - start))
        if len(times) == 31:
            break
    return dict(zip(("p50", "p95"), np.percentile(times[1:], [50, 95])))


def eligible(m, ref):
    return (
        m["emergency_precision"] > 0.6606
        and m["emergency_precision"] > ref["emergency_precision"]
        and m["emergency_recall"] >= ref["emergency_recall"]
        and m["strict_recall"] >= ref["strict_recall"]
        and m["primary_score"] > 0.866704
        and m["team_cost"] <= 439.5
        and m["n_missed_emergencies"] <= 8
        and not m["rule_regressions"]
        and m["department_accuracy"] >= ref["department_accuracy"]
        and m["red_flag_micro_f1"] >= ref["red_flag_micro_f1"]
        and m["cpu_ms"]["p95"] < 250
        and m["bytes"] < 1_000_000_000
        and m["peak_rss"] < 4_000_000_000
    )


def peak():
    import sys

    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("faults", ctypes.c_ulong),
                ("peak", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        info = Counters()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1),
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            return info.peak
        raise OSError("Peak working set unavailable")
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def evaluate(frame, b, vec):
    plan = json.loads((OUT / "selection.json").read_text())
    hold = frame[b:]
    archive = json.loads(REPORT.read_text())
    archived = (WORK / "holdout.csv").exists()
    if archived:
        pred = pd.read_csv(WORK / "holdout.csv", keep_default_na=False, dtype=str)
    else:
        lr = Predictor(read("red_flag_codes").code).fit(frame[:b])
        lr.emergency_threshold = archive["selected"]["emergency"]
        lr.flag_threshold = archive["selected"]["flag"]
        pred = predict(hold[INPUT], lr)
        del lr
    metrics, _, _ = scored(hold, pred, "lr")
    require(
        all(metrics[k] == v for k, v in archive["validation"].items() if k in metrics),
        "Historical scores changed",
    )
    prob = reference(frame, b)
    metrics.update(
        diagnostics(hold, pred, prob),
        cpu_ms=latency(joblib.load(MODEL), hold),
        bytes=MODEL.stat().st_size,
        seconds=None,
        peak_rss=peak(),
        gpu_ms=None,
    )
    results = {"logistic": metrics}
    np.save(OUT / "truth.npy", hold.true_emergency.values)
    for name in ("basic", plan["hybrid"]):
        path = OUT / (name + "-candidate.pt")
        state = load(path)
        require(
            state["digest"]
            == hashlib.sha256(frame[:b].to_csv(index=False).encode()).hexdigest(),
            "Wrong window",
        )
        model = Adapter(state)
        probs = model.probabilities(
            data(model.inputs, hold, None if name == "basic" else vec[b:])
        )
        pred = predictions(hold, replay(hold, model, probs))
        m, _, _ = scored(hold, pred, name)
        m.update(
            diagnostics(hold, pred, probs[1][:, 1], model, probs),
            seconds=state["seconds"],
            history=state["history"],
            cpu_ms=latency(Adapter(state, "cpu"), hold),
            gpu_ms=latency(model, hold) if DEVICE == "cuda" else None,
            bytes=path.stat().st_size
            + (0 if name == "basic" else (ENC / "model.safetensors").stat().st_size),
            peak_rss=peak(),
        )
        np.save(OUT / (name + "-probabilities.npy"), probs[1][:, 1])
        results[name] = m
        print(
            name,
            m["primary_score"],
            m["emergency_precision"],
            m["team_cost"],
            flush=True,
        )
    for m in results.values():
        m.pop("missed_emergency_examples", None)
        m.pop("missing_prediction_examples", None)
    plan["archived_lr"] = archived
    winner = plan["chosen"]
    dev = next(r["best"] for r in plan["runs"] if r["name"] == winner)
    if (
        dev["official"] >= 0.905882
        and dev["strict"] >= 0.847058
        and eligible(results[winner], metrics)
    ):
        candidate = Adapter(load(OUT / (winner + "-candidate.pt")))
        # Refuse to package an inference failure as a legitimate review.
        test = read("intake_test")[INPUT]
        decisions = []
        rows = test.to_dict("records")
        for i in range(0, len(rows), 64):
            decisions.extend(decide(rows[i : i + 64], lambda: candidate))
        require(
            not any(
                "unavailable" in reason for r in decisions for reason in r["reasons"]
            ),
            "Candidate inference failed",
        )
        output = predictions(test, decisions)
        path = OUT / "candidate-submission.csv"
        output.to_csv(path, index=False)
        validate(path)
    else:
        winner = "logistic"
    dump(
        RESULTS,
        {
            "plan": plan,
            "holdout": results,
            "preferred": winner,
            "holdout_sha256": hashlib.sha256(
                "\n".join(hold.visit_id).encode()
            ).hexdigest(),
        },
    )
    from .compare import compare

    compare()


if __name__ == "__main__":
    torch.set_num_threads(2)
    frame, a, b = splits()
    evaluate(frame, b, vectors(frame))
