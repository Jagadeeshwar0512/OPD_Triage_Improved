# Controlled red flag comparison

The official evaluator reproduced the original score on the reused historical benchmark. The ML candidate earned the highest primary score. Both candidates failed the emergency precision acceptance criterion. Keep the original active.

| Metric | Original LR | Tuned LR | LR + neural flags |
|---|---:|---:|---:|
| Primary score | .866704 | .871402 | .864368 |
| Emergency precision | 66.06% | 63.48% | 63.16% |
| Official recall | 90.59% | 91.76% | 90.59% |
| Strict recall | 84.71% | 85.88% | 84.71% |
| Flag F1 | .686047 | .693182 | .681818 |
| Misses / false emergencies | 8 / 37 | 7 / 42 | 8 / 42 |
| Safety cost | 439.5 | 429.5 | 448.5 |
| Department accuracy | 96.76% | 96.57% | 96.48% |
| Triage accuracy excluding abstention | 95.00% | 94.81% | 94.77% |
| Batch inference ms/visit | .427 | .466 | .491 |

Development used 15,922 visits before August 23 and 3,248 validation visits through August 26. The matched historical fit used 19,170 visits and evaluation used 2,285 subsequent visits. The checkpoint loader verifies training frame hashes. Both candidates reuse the original fitted classifiers. B adjusts flag and emergency thresholds. C adds a weighted-BCE multilabel network using 2,048 training-selected columns of the original sparse matrix. The fitted detector behind the quoted 75.82% F1 was unavailable. The controlled comparison covers these implementations only.

The 27 development policies varied three emergency thresholds, three common flag thresholds and three neural weights. Codes with at least ten validation positives among model-scored visits qualified for an individual threshold. Both candidates selected emergency cutoff .09 and common flag cutoff .30. C used 25% neural weight. Training including selection and reusing cached heads took 27.17 seconds.

All three policies made 43 mandatory escalations including 15 false alerts. Model-triggered false alerts increased from 22 to 27. Missed emergencies accounted for the largest cost in each configuration. All three referred 125 visits for review, including 82 with conflicting or implausible measurements and 43 with insufficient information. C missed four flags each for cardiac chest pain, poisoning and child danger signs. On 1,016 visits with missing, invalid or suspicious vitals, C scored .836024 against .836782 for A. On 102 Devanagari complaints all three scored .803823. Script is only a proxy for language.

49 H1 and controlled experiment tests passed. The organiser loader and project validator accepted all 8,872 visits in the separate C submission. Candidate bundles and the CSV are in ml/saved_models/controlled. This submission uses the historical-fit candidate. See [aggregate results](controlled_results.json) for all 30 codes and cost breakdowns.

From FULL_CODE in PowerShell, using the project Python environment with PyTorch installed:

```powershell
..\.venv\Scripts\python.exe -m ml.controlled_experiment train
..\.venv\Scripts\python.exe -m ml.controlled_experiment evaluate
..\.venv\Scripts\python.exe -m pytest tests/test_controlled.py tests/test_h1.py -q
```
