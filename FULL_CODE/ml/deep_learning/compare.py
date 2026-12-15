"""Generate aggregate comparisons from the frozen evaluation."""

import csv
import json

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..h1_data import ROOT
from .text import OUT


def compare():
    root = ROOT / "ml"
    report = json.loads((root / "deep_learning_results.json").read_text())
    results = report["holdout"]
    plan = report["plan"]
    preferred = report["preferred"]
    labels = ["Original ML", "Basic DNN", "Transformer Hybrid"]
    names = list(results)
    chosen = plan["chosen"]
    ref = results["logistic"]
    winner = labels[names.index(preferred)]
    metrics = [
        "emergency_precision",
        "emergency_recall",
        "strict_recall",
        "emergency_f1",
        "pr_auc",
        "tp",
        "fp",
        "fn",
        "tn",
        "n_missed_emergencies",
        "team_cost",
        "primary_score",
        "department_accuracy",
        "exact_accuracy_all",
        "exact_level_accuracy_non_abstained",
        "red_flag_precision",
        "red_flag_recall",
        "red_flag_micro_f1",
        "abstention_rate",
        "appropriate",
        "unnecessary",
        "n_under_triage_non_emergency",
        "n_over_triage",
        "rule_regressions",
        "seconds",
        "bytes",
        "peak_rss",
        "cpu_p50_ms",
        "cpu_p95_ms",
    ]
    header = ["Metric", *labels, "Difference", "Preferred model"]
    rows = []
    for m in results.values():
        m.update(cpu_p50_ms=m["cpu_ms"]["p50"], cpu_p95_ms=m["cpu_ms"]["p95"])
    for key in metrics:
        values = [m[key] for m in results.values()]
        diff = results[chosen][key] - ref[key] if ref[key] is not None else None
        rows.append([key, *values, diff, winner])
    with (root / "model_comparison.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])

    def fmt(x):
        if x is None:
            return "unavailable"
        return str(round(x, 6)) if isinstance(x, float) else str(x)

    lines = [
        "# Historical H1 comparison",
        "",
        f"**Preferred model — {winner}.** The development selection was {chosen}. Differences subtract the historical Logistic Regression result from that candidate. The last column gives the overall decision.",
        "",
        "Synthetic nurse-assist benchmark only. The August 27–29 holdout was previously inspected. All fits used the same 19,170 earlier visits. The official scorer checked 2,285 identical IDs including 85 emergencies. No hidden-test accuracy is available.",
        "",
        " | ".join(header),
        " | ".join(["---"] * len(header)),
    ]
    lines.extend(" | ".join(map(fmt, r)) for r in rows)
    lines += [
        "",
        "Official recall credits emergency abstentions. Strict recall, F1 and the binary counts treat review as a negative. PR-AUC integrates the binary head across all visits. Dots show the combined policy, including rules. The JSON includes Wilson 95% intervals, script presence, age, pregnancy, missing measurements, cost breakdowns and confusion matrices.",
        "",
        "## Development evidence",
        "",
        "Training ended before August 23. August 23–26 supplied validation loss, probability calibration and threshold selection. Calibration methods were compared chronologically within this window. Thresholds favor official recall ≥90.5882% and strict recall ≥84.7058%, then primary score. If none qualify, the highest primary score is diagnostic only.",
        "",
        "Run | Epoch | Calibration | Emergency / flag cutoffs | Primary | Precision | Official recall | Strict recall | Rule / learned FP | Missed",
        "---|---|---|---|---|---|---|---|---|---",
    ]
    for r in plan["runs"]:
        t = r["best"]
        e = r["diagnostics"]["errors"]
        lines.append(
            f"{r['name']} | {r['epoch']} | {r['calibration']} | {t['emergency']} / {t['flag']} | {t['primary']} | {t['precision']:.4f} | {t['official']} | {t['strict']:.4f} | {e['rule']['fp']} / {e['model']['fp']} | {e['all']['missed']}"
        )
    lines += ["", "## Holdout errors", ""]
    for label, m in zip(labels, results.values()):
        e = m["errors"]
        msg = f"- {label} produced {e['rule']['fp']} rule and {e['model']['fp']} learned false alerts. Of {m['fn']} strict false negatives, {e['review']['fn']} went to review and {m['n_missed_emergencies']} were missed."
        if "binary" in e:
            msg += f" Overlapping false alerts included {e['binary']['fp']} binary, {e['triage']['fp']} level and {e['flags']['fp']} flag triggers."
        lines.append(msg)
    m = results[chosen]
    lines += [
        "",
        f"The candidate changed false alerts by {m['fp'] - ref['fp']:+d} and official misses by {m['n_missed_emergencies'] - ref['n_missed_emergencies']:+d}. Its missed-emergency cost was {m['cost_breakdown']['missed_emergencies']} versus {ref['cost_breakdown']['missed_emergencies']}. Over-triage cost was {m['cost_breakdown']['over_triage']} versus {ref['cost_breakdown']['over_triage']}.",
        "",
        f"Visits with missing measurements accounted for {m['errors']['missing']['missed']} candidate misses and {ref['errors']['missing']['missed']} original misses. The subgroup counts overlap. The observed differences do not establish a cause.",
        "",
        "## Training and reproducibility",
        "",
        "Basic uses word TF-IDF. Hybrid uses frozen multilingual E5-small with labeled text fields and mean pooling over up to 128 tokens. Char adds 2–5 character TF-IDF n-grams. Both lexical vocabularies are limited to 2,048 features. E5 was already available locally. The CPU-only installation and 6 GB GPU made larger encoders and fine-tuning less attractive. No language-specific accuracy is assumed.",
        "",
        "The structured branch uses the existing audited vital states and bands. Shared fusion feeds four heads. Training uses seed 42, AdamW at 0.001 with a half-rate first epoch and decay, batches of 256, gradient clipping at 1 and patience of three epochs. The objective combines weighted triage cross-entropy, ordinal distance, department cross-entropy and weighted binary losses. The focal variant changes the emergency term only. The validation proxy sums unweighted triage, department and binary losses.",
        "",
        f"Development fits took {sum(r['history'][-1]['seconds'] for r in plan['runs']):.1f} seconds in total. Checkpoints, vectors and visit-level outputs stay in the ignored .opd/dl directory. From FULL_CODE run train_deep_learning.bat to resume, evaluate_deep_learning.bat to rescore, or compare_models.bat to redraw the report. Only load trusted local checkpoints.",
        "",
        "## Measurement limits",
        "",
        "Original decisions were verified against the archived scores. The reconstructed LR binary head used the original iteration limit and emitted a convergence warning. Its PR curve is supplementary. Original timing and size use the deployed artifact. CPU latency covers 30 warm model-routed visits. Peak RSS is the cumulative process high-water mark, including preprocessing. Seconds cover final neural fitting only. GPU measurements are unavailable on CPU-only PyTorch.",
        "",
        "The acceptance gate requires improved precision and primary score, preserved recall, department accuracy and flag F1, no additional misses, cost or rule regressions, CPU p95 below 250 ms, weights below 1 GB and process peak below 4 GB. These resource limits are experimental assumptions. Section 2 targets remain aspirational.",
        "",
        "![Historical results](model_comparison.png)",
        "",
        "![Training and precision recall](deep_learning_curves.png)",
    ]
    (root / "MODEL_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    y = np.load(OUT / "truth.npy")
    for name, label in zip(names, labels):
        p = np.load(
            OUT / (("lr" if name == "logistic" else name) + "-probabilities.npy")
        )
        pr, rec, _ = precision_recall_curve(y, p)
        (line,) = axes[0].plot(rec, pr, label=label)
        axes[0].scatter(
            results[name]["strict_recall"],
            results[name]["emergency_precision"],
            color=line.get_color(),
            zorder=5,
        )
    axes[0].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Binary heads and policy operating points",
    )
    for r in plan["runs"]:
        h = r["history"]
        (line,) = axes[1].plot(
            [v["epoch"] for v in h], [v["loss"] for v in h], label=r["name"]
        )
        axes[1].plot(
            [v["epoch"] for v in h],
            [v["validation_loss"] for v in h],
            "--",
            color=line.get_color(),
        )
    axes[1].set(
        xlabel="Epoch", ylabel="Loss", title="Training and validation (dashed proxy)"
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(root / "deep_learning_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    keys = [
        "emergency_precision",
        "emergency_recall",
        "strict_recall",
        "red_flag_micro_f1",
        "primary_score",
    ]
    for i, (label, m) in enumerate(zip(labels, results.values())):
        ax.bar(np.arange(5) + (i - 1) * 0.25, [m[k] for k in keys], 0.25, label=label)
    ax.set_xticks(
        range(5),
        ["Precision", "Official recall", "Strict recall", "Flag F1", "Primary"],
    )
    ax.set_ylim(0, 1.2)
    ax.legend(ncol=3, loc="upper center")
    fig.savefig(root / "model_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    compare()
