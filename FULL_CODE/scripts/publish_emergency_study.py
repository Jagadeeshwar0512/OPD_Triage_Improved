"""Publish a completed experimental run without relabelling deployed metrics."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ml.h1_data import ROOT, WORK


def write_report(path: Path, data):
    with NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, indent=2)
        handle.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def public_metrics(metrics):
    if metrics is None:
        return None
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"missed_emergency_examples", "missing_prediction_examples"}
    }


def main():
    study = json.loads((WORK / "emergency-study.json").read_text(encoding="utf-8"))
    if not study.get("evaluated_at"):
        raise SystemExit("The completed joint-search evaluation is not available.")
    manifest = json.loads(
        (WORK / "emergency-backend-loaded.json").read_text(encoding="utf-8")
    )
    for key in (
        "incumbent_development",
        "incumbent_verification",
        "selected_verification",
    ):
        study[key] = public_metrics(study[key])
    for candidate in study["comparison"].values():
        candidate["development"] = public_metrics(candidate["development"])
    study["backend_verification"] = manifest
    study["partition_dates"] = dict(
        fit=["2026-08-03", "2026-08-17"],
        calibration=["2026-08-18", "2026-08-20"],
        development=["2026-08-21", "2026-08-24"],
        verification=["2026-08-27", "2026-08-29"],
    )
    report_path = ROOT / "ml/h1_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["latest_emergency_evaluation"] = {
        "evaluated_at": study["evaluated_at"],
        "candidate": study["selection"],
        "candidate_accepted": study["candidate_accepted"],
        "active_artifact": manifest["artifact"],
        "candidate_verification": study["selected_verification"],
        "matched_incumbent_verification": study["incumbent_verification"],
        "comparison_file": "emergency_joint_results.json",
    }
    write_report(ROOT / "ml/emergency_joint_results.json", study)
    write_report(report_path, report)


if __name__ == "__main__":
    main()
