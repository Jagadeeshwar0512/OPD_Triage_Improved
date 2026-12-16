"""Historical comparison only. No fitting or model selection."""

import hashlib
import json
from collections import Counter
from time import perf_counter

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from ..emergency_study import components, enhanced_predictions, metrics, prepare_rows
from ..h1 import predict
from ..h1_data import MODEL, PACK, ROOT, require
from .checkpoints import DIR, data, heads
from .folds import window
from .inference import select
from .train import quality


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(y, pos):
    tn, fp, fn, tp = np.bincount(
        y.astype(int) * 2 + pos.astype(int), minlength=4
    ).tolist()
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def timed(f, model):
    start = perf_counter()
    pred = predict(f, model)
    return pred, (perf_counter() - start) * 1000 / len(f)


def evaluate():
    require((DIR / "heads27.joblib").exists(), "Train the comparison model first")
    report = json.loads((DIR / "development.json").read_text())
    f = data()
    original, seconds = heads(f, 27)
    hold = window(f, 27, 30)
    y = hold.true_emergency.to_numpy().astype(bool)
    rows, a = prepare_rows(hold)
    baseline, signals, pending, audit = components(hold, original)
    report["baseline_audit"] = audit
    report["shared_holdout_fit_seconds"] = seconds
    report["production_sha256"] = digest(MODEL)
    report["evaluator_sha256"] = digest(PACK / "evaluate.py")
    report["visit_ids_sha256"] = hashlib.sha256(
        "\n".join(hold.visit_id).encode()
    ).hexdigest()
    report["training_count"] = len(f) - len(hold)
    path = DIR / "candidate.joblib"
    candidate = select(None, path)
    require(candidate is not None, "Missing candidate")
    require(
        candidate.hybrid.blend.members
        == report["selected"]["name"].split()[-1].split("+")
        and candidate.hybrid.threshold == report["selected"]["threshold"]
        and candidate.hybrid.flag == report["selected"]["flag"],
        "Selection mismatch",
    )
    pending_set = set(pending)
    binary = {}
    missed = {}
    for name, model in [("LR", original), ("hybrid", candidate)]:
        hybrid = getattr(model, "hybrid", None)
        flag = hybrid.flag if hybrid else model.flag_threshold
        threshold = hybrid.threshold if hybrid else model.emergency_threshold
        x = model.matrix(rows, a)
        risk = (
            hybrid.predict(rows, a, x)
            if hybrid
            else model.emergency.predict_proba(x)[:, 1]
        )
        binary[name] = dict(
            **quality(y, risk), **counts(y, risk >= threshold), threshold=threshold
        )
        pred, ms = timed(hold, model)
        require(pred.visit_id.equals(hold.visit_id), "ID mismatch")
        scores = np.full(len(y), np.nan)
        scores[pending] = risk[pending]
        expected = enhanced_predictions(
            signals, scores, threshold, baseline, flag, True
        )
        for col in ("triage_level", "department", "red_flags"):
            require(
                pred[col].astype(str).equals(expected[col].astype(str)),
                "Policy mismatch " + col,
            )
        result = metrics(hold, pred, "hybrid-" + name)
        result.pop("missed_emergency_examples", None)
        pos = pred.triage_level.isin([1, 2]).to_numpy()
        review = (pred.triage_level == "ABSTAIN").to_numpy()
        missed[name] = y & ~pos & ~review
        sources = Counter()
        # Threshold sweep ranking: fixed escalations precede variable binary scores.
        ranking = risk.copy()
        for i, s in enumerate(signals):
            causes = []
            if s["source"] == "emergency_rules":
                causes.append("rules")
            elif i in pending_set:
                if s["model_priority"] <= 2:
                    causes.append("level")
                if max(s["flag_scores"]) >= flag:
                    causes.append("flags")
            if causes:
                ranking[i] = 1
            if i in pending_set and risk[i] >= threshold:
                causes.append("binary")
            if pos[i] and not y[i]:
                sources["+".join(causes)] += 1
        result.update(
            strict_counts=counts(y, pos),
            fp_sources=dict(sources),
            missed_by_predicted_level=dict(
                Counter(pred.triage_level[missed[name]].astype(str))
            ),
            cpu_batch_ms_per_visit=ms,
            policy_average_precision_non_abstained=quality(
                y[~review], ranking[~review]
            )["average_precision"],
        )
        if hybrid and hybrid.bases.cnn and torch.cuda.is_available():
            hybrid.bases.cnn.net.cuda()
            gpu, result["cuda_cnn_batch_ms_per_visit"] = timed(hold, model)
            require(gpu.equals(pred), "GPU/CPU policy mismatch")
        report[name] = result
        print(name, result["primary_score"], result["strict_counts"], flush=True)
    report["binary_only"] = binary
    report["miss_overlap"] = int((missed["LR"] & missed["hybrid"]).sum())
    fp = report["LR"]["fp_sources"].get("rules", 0)
    report["rules_only_precision_upper_bound"] = int(y.sum()) / (int(y.sum()) + fp)
    reachable = int(
        y.sum() - sum(t and s["source"] == "manual_review" for t, s in zip(y, signals))
    )
    report["with_abstention_upper_bound"] = reachable / (reachable + fp)
    report["bytes_on_disk"] = {
        "hybrid": path.stat().st_size,
        "LR_checkpoint": (DIR / "heads27.joblib").stat().st_size,
    }
    report["evaluation_peak_working_set"] = getattr(
        psutil.Process().memory_info(), "peak_wset", None
    )
    report["evaluation_peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    (ROOT / "ml/ensemble_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(3):
        evaluate()
