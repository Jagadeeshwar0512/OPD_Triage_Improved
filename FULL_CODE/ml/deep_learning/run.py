"""Freeze all choices on development before loading historical evaluation predictions."""

import hashlib
import json
from time import perf_counter

import torch

from .analysis import diagnostics
from .calibration import predictions, tune
from .model import Adapter
from .text import DEVICE, OUT
from .train import data, fit, load, save, splits, vectors


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item()),
        encoding="utf8",
    )
    tmp.replace(path)


def experiment(name, frame, a, b, vec):
    path = OUT / (name + "-selection.json")
    if path.exists():
        state = load(OUT / (name + "-dev.pt"))

        if (
            state["digest"]
            != hashlib.sha256(frame[:a].to_csv(index=False).encode()).hexdigest()
        ):
            raise ValueError("Stale development fit")
        return json.loads(path.read_text())
    kind = name.split("-")[0]
    dev = frame[a:b]
    state = fit(name + "-dev", kind, frame[:a], vec, dev, focal=name.endswith("focal"))
    model = Adapter(state)
    inputs = data(model.inputs, dev, None if vec is None else vec[a:b])
    policy, report, results, probs = tune(dev, model, model.probabilities(inputs))
    report.update(
        name=name,
        policy=policy,
        epoch=state["epoch"],
        history=state["history"],
        diagnostics=diagnostics(
            dev, predictions(dev, results), probs[1][:, 1], model, probs
        ),
    )
    dump(path, report)
    print("selected", name, report["best"], flush=True)
    return report


def rank(run):
    m = run["best"]
    return (
        m["official"] >= 0.905882 and m["strict"] >= 0.847058,
        m["primary"],
        m["precision"],
    )


def finalize(run, frame, b, vec):
    name = run["name"]
    state = fit(
        name + "-final",
        name.split("-")[0],
        frame[:b],
        vec,
        epochs=run["epoch"],
        focal=name.endswith("focal"),
    )
    state["policy"] = run["policy"]
    save(state, OUT / (name + "-candidate.pt"))
    return state


def train_all(frame, a, b):
    start = perf_counter()
    basic = experiment("basic", frame, a, b, None)
    finalize(basic, frame, b, None)
    vec = vectors(frame)
    hybrid = experiment("hybrid", frame, a, b, vec)
    runs = [basic, hybrid, experiment("hybrid-focal", frame, a, b, vec)]
    # Check character n-grams only if lexical features show a development advantage.
    if hybrid["diagnostics"]["errors"]["model"]["fp"] > basic["diagnostics"]["errors"][
        "model"
    ]["fp"] or any(
        basic["best"][k] > hybrid["best"][k] for k in ("primary", "precision", "strict")
    ):
        runs.append(experiment("char", frame, a, b, vec))
    best = max(runs[1:], key=rank)
    finalize(best, frame, b, vec)
    chosen = max([basic, best], key=rank)
    dump(
        OUT / "selection.json",
        {
            "runs": runs,
            "hybrid": best["name"],
            "chosen": chosen["name"],
            "device": DEVICE,
            "run_seconds": perf_counter() - start,
        },
    )
    return vec


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    frame, a, b = splits()
    if "basic" in sys.argv:
        experiment("basic", frame, a, b, None)
    else:
        vec = train_all(frame, a, b)
        if "all" in sys.argv:
            from .evaluate import evaluate

            evaluate(frame, b, vec)
