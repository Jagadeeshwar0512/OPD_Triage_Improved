# H1 historical emergency experiment

Run from the repository root in PowerShell with Python 3.12. Use the existing project environment if present. The official package must be extracted under .opd/official or supplied via H1_PACKAGE. The repo's setup script prepares the package. A CUDA-enabled PyTorch installation is optional.

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r FULL_CODE\requirements-ensemble.txt
.\FULL_CODE\train_ensemble.bat
.\FULL_CODE\evaluate_ensemble.bat
Set-Location FULL_CODE
..\.venv\Scripts\python.exe -m pytest tests\test_h1.py tests\test_ensemble.py -q
```

Training resumes from ignored ml/saved_models/hybrid checkpoints. Frame hashes guard against stale data. Use a fresh checkpoint directory after changing code, dependencies or hyperparameters. Do not run concurrent writers. The evaluation command compares both policies and writes aggregate results to ml/ensemble_results.json. The official scorer's temporary input CSVs are under ignored .opd/h1. The production model, submission and release report are never written.

The Python selector `ml.ensemble.inference.select(original)` defaults to the supplied model. Passing a trusted candidate.joblib as a second argument explicitly selects the historical bundle for offline tests. Its shared heads and fallback LR were trained through August 26. No server configuration changes are required. Never load untrusted pickle files.

## Protocol

* Expanding folds train through August 17 and 20. Their 2,487 and 1,589 future predictions form the only stacker training rows. The CNN selects epochs on the latest 15% inside each training prefix, then refits that prefix. A single width-five kernel keeps the GPU and CPU workload small.
* August 23–24 supplies 1,399 calibration cases. August 25–26 supplies 1,849 selection cases. Both use the same August 22 cutoff. Stacks use clipped logits with C=0.2. A separate fixed average uses LR, CatBoost and CNN weights of 50%, 25% and 25%. Each gets its own Platt fit. Quantile reliability pairs are mean prediction and observed rate.
* Each blend tries seven emergency cutoffs and three flag cutoffs. The search prefers preserving both recalls and avoiding higher cost, then maximizes official primary score with precision and strict recall as tie breakers. It retains the five-level head's escalations. The independent rules and review policy run first. Evaluation checks that the cached development decision logic agrees with live decisions on the historical benchmark.
* The August 27–29 benchmark was inspected previously. It cannot establish independent clinical performance. The shared LR heads use release hyperparameters including the original solver iteration limit. The candidate binary LR allows 1,500 iterations. SVD stays at 32 components for the bounded search.
* Average precision summarizes the PR curve. Binary-only metrics include all visits. The policy ranking excludes abstentions and places all fixed escalations first while varying only the emergency threshold. Official recall credits emergency abstentions. Strict recall counts only levels 1 and 2. The precision ceilings assume perfect recovery of every eligible emergency with zero additional false positives.
* Latencies are elapsed milliseconds per visit with 256-row batches. CUDA timings include the CPU heads and rules. Memory is process peak working set on Windows and peak allocated torch CUDA bytes. Cached runs measure only work performed in the current process. Fold times include prediction and can include dependent fits on cold runs.

Synthetic hackathon prototype only. No clinical validation or deployment approval.
