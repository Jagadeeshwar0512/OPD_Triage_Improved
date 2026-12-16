# H1 training regression investigation

Two published scores were treated as though they came from the same incumbent. Both used the original Logistic Regression code, but the second fit ended nine days earlier. The development experiment also retrained the five-level, department and red-flag heads on that shorter prefix. Its CatBoost candidate replaced part of the emergency decision inside that earlier-fit system. A gain over that comparator does not establish a gain over the original release.

## Git and configuration audit

- Commit 87ff652 contains the original H1 implementation. Commit 329e786 updated the CLI's submission validation and atomic CSV write. Commit 83882a9 added the emergency study. The original fit and evaluation function, dataset loader, predictor, vital cleaning and rules are identical across those revisions in the code paths under investigation.
- Both original and matched Logistic Regression fit word TF-IDF of order 1–2, character TF-IDF of order 2–5 and a structured dictionary on their own training partition. The respective feature weights are 2, 3 and 0.6. Intake fields, normalization and missing-value handling are identical. Different fitting dates change both the examples and the learned vocabularies, IDF weights and coefficients.
- Both use liblinear with C=9, dual fitting, seed 42 and 250 maximum iterations. The red-flag heads use balanced classes. Both use the fixed emergency cutoff of 0.12 and learned flag cutoff of 0.40. Neither reproduction fits on the unlabelled competition set.
- The unchanged organiser scorer evaluated both sets of predictions. The committed dependency pins are unchanged. The controlled fits share one environment, so dependency or solver version differences cannot explain a gap reproduced within this run. The machine-readable findings record the installed versions and dataset and evaluator hashes. Liblinear convergence warnings occurred and are retained in the run logs.

## Training and comparison boundaries

| Role | Dates in August 2026 | Labelled visits | True emergencies |
|---|---|---:|---:|
| Original release selection fit | 3–22 | 15,922 | 640 |
| Original release selection development | 23–26 | 3,248 | 130 |
| Original holdout fit | 3–26 | 19,170 | 770 |
| Matched research fit | 3–17 | 11,846 | 472 |
| Research calibration | 18–20 | 2,487 | 98 |
| Research development | 21–24 | 2,988 | 127 |
| Final holdout | 27–29 | 2,285 | 85 |

The matched fit used 7,324 fewer visits and 298 fewer emergency examples. Its red-flag head saw 17 suicidal cases, 20 snakebite cases and 24 dengue warning cases. The original holdout fit saw 31, 34 and 45 respectively. Original release training on all 21,455 labelled visits occurred after the holdout scoring and is a separate artifact.

The investigation freezes the original hyperparameters and thresholds, retrains at each fit cutoff, and scores the final holdout solely to reproduce the historical numbers. The expanding-window check uses development visits only. The original versus matched comparison isolates the fit cutoff as a group. It does not isolate which additional days, text examples, learned IDF weights or individual coefficients account for all of the gain.

## Error trace

The archived prediction pairing shows seven extra misses, all reference Level 2. Five had a reference suicidal warning, one snakebite and one dengue warning. The original emitted a learned warning on all seven. The shorter-fit model emitted none and assigned each a non-emergency level. None met an independent rule that forced Level 1 or 2 on the recorded intake. Eight other emergencies were missed in both versions. The shorter fit did not recover a miss from the longer fit.

The extra misses added 140 to the official safety cost. Non-emergency under-triage added 24 and over-triage added eight. Abstention cost stayed at 118.5. The primary score drop decomposes into about 0.031244 from safety, 0.016471 from emergency recall, 0.001389 from department accuracy and 0.004801 from warning F1. Safety and recall together explain about 88.5% of the decline.

All reproduction outputs are written under .opd/h1. The active model, its byte-identical fallback and the original submission remain available. No candidate was promoted.

## Exact reproduction

| Official August 27–29 holdout metric | Original cutoff | Matched cutoff |
|---|---:|---:|
| Primary score | 0.866704 | 0.812799 |
| Emergency precision | 0.660550 | 0.601852 |
| Official emergency recall | 0.905882 | 0.823529 |
| Missed emergencies | 8 | 15 |
| False alerts | 37 | 43 |
| Red-flag micro F1 | 0.686047 | 0.638037 |

Both completed refits reproduced the earlier scorer results and matched the previously saved priority, department and warning-code decisions on all 2,285 visits. These runs refit the published configuration at its original cutoff. They did not perform another hyperparameter or threshold search.

Run `python -m ml.diagnose_h1_regression original`, `python -m ml.diagnose_h1_regression matched`, and `python -m ml.diagnose_h1_regression development_expanding` from FULL_CODE with the H1 integration code and project Python environment. The matched run also scores the early development comparator. [Aggregate reproduction results](h1_regression_results.json)

## Development-only check

The fixed August 21–24 development set contains 2,988 visits and 127 emergencies. Adding August 18–20 to the incumbent fit, a gain of 2,487 visits and 98 emergencies, improved precision and both recall measures at the original thresholds.

| Metric | Fit through Aug 17 | Fit through Aug 20 |
|---|---:|---:|
| Primary score | 0.857272 | 0.871660 |
| Emergency precision | 67.07% | 68.26% |
| Official emergency recall | 91.34% | 92.91% |
| Strict alert recall | 88.19% | 89.76% |
| False alerts | 55 | 53 |
| Official misses | 11 | 9 |
| Warning micro F1 | 0.632000 | 0.664032 |

Vital rules accounted for 23 false alerts and deterministic complaint rules for six in both runs. Learned alerts accounted for the other 26 and 24, respectively. The expanded fit recovered four emergencies with reference warnings for hypoglycaemia, acute abdomen, poisoning and dengue. It introduced two misses, one cardiac chest-pain case and one acute psychosis or agitation case. This is evidence for a longer fit window on development. It is not a validation of a replacement release.

Future candidate comparisons should keep feature fitting, model fitting, calibration and evaluation windows explicit. Compare each candidate against a same-window incumbent and separately against the frozen release benchmark. A shared-head refit must either use the same history in both arms or be reported as part of the intervention.
