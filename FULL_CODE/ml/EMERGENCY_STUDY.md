# H1 emergency classifier study

## December 13 joint threshold evaluation

The follow-up run completed at 13:42 IST. It retrained the shared heads and all six candidate heads, then scored 630 combinations on August 21–24. The search varied calibrated emergency thresholds, learned red-flag thresholds, weight on the incumbent emergency score and whether the five-level model could independently escalate. Deterministic rules and abstention behavior stayed in force.

CatBoost had the highest primary score among configurations that improved both precision and primary score without lowering either recall measure on development. The selected policy was frozen before scoring August 27–29. On those 2,285 visits it scored 0.818831, compared with 0.812799 for the incumbent architecture refitted on the same early training data. Precision increased from 60.19% to 61.11%, official recall from 82.35% to 83.53%, and false alerts fell from 43 to 42. The deployed release had already scored 0.866704 with 66.06% precision and 90.59% official recall on those visits after training its holdout model through August 26. The development comparison controls for training dates. The release comparison determines whether to replace the actual model.

The candidate failed the release comparison. The authenticated backend smoke test loaded the incumbent and returned Level 1 on the critical oxygen test. A byte-identical incumbent backup was verified by SHA-256. The official submission still validates for 8,872 visits.

The timestamped follow-up is in [emergency_joint_results.json](emergency_joint_results.json) and the `latest_emergency_evaluation` section of [h1_results.json](h1_results.json). The rest of this document records the earlier single-threshold experiment.

The incumbent remains the release model. Enhanced Logistic Regression had the best development score among candidates that preserved both strict emergency recall and official recall. It recovered four additional true emergencies on verification and increased the official score by 0.022941. It also generated 15 additional false alerts. That trade-off fails the precision objective.

## Data and selection

| Role | August 2026 dates | Labelled visits |
|---|---|---:|
| Fit shared heads and candidate representations | 3–17 | 11,846 |
| Fit sigmoid calibrators | 18–20 | 2,487 |
| Compare classifiers and thresholds | 21–24 | 2,988 |
| Verify the frozen selection | 25–26 | 1,849 |

The historical August 27–29 holdout was used only to audit its existing predictions. No candidate was scored on it. August 25–26 was reserved before fitting this study, although those dates had already featured in the original release's development. The public labelled package has no historically unseen visits. The 8,872 hidden-test visits and their unavailable labels did not enter the experiment.

Each candidate replaced the learned binary emergency decision and the automatic emergency escalation from the five-level model. The other trained heads, reported red flags, deterministic overrides and abstention policy were shared. Feature variants included cleaned measurements, BP differences, pulse-to-systolic ratio, age interactions, missing and suspicious measurement states, infant age, pregnancy, arrival mode and condition or medication indicators. Complaint features retained original character and word n-grams and added Unicode-normalised aliases, repeated-letter handling, a negation signal and symptom combinations. The package lacks gold language labels, so this experiment does not establish separate language-specific gains.

Sparse Logistic Regression and Linear SVM used the incumbent sparse representation and additional complaint character n-grams. The added structured variables were evaluated with the dense models. Boosted trees and the MLP used a 64-component text projection plus structured features. The ensemble averaged the six calibrated scores. Each candidate's sigmoid calibrator used only Aug 18–20. The development search evaluated ten thresholds from 0.03 to 0.62 using the unchanged official scorer. A threshold qualified only if strict recall stayed at or above the incumbent and official misses did not increase. The highest primary score among qualifying thresholds selected the candidate.

MuRIL and IndicBERT were not benchmarked. The RTX 3050 reports 6 GB VRAM, but the installed PyTorch build is CPU-only and neither checkpoint was cached. The completed CPU experiment avoids large model downloads and paid services. Some incumbent Logistic Regression fits and the MLP reached their iteration limits.

## Error attribution

In the archived historical holdout predictions, 10 of 37 false alerts came from vital overrides, five from deterministic cardiac complaint detection and 22 from learned decisions. Some rule-trigger counts overlap. The eight official misses included two labelled cardiac chest-pain flags and one each for seizure, severe bleeding, major trauma, poisoning and major burns. One had no reference red flag. Four were returned as Level 3, one as Level 4 and three as Level 5.

On this study's development partition, the incumbent produced 55 false alerts. Of these, 23 came from vital rules and six from deterministic complaint rules. Among learned decisions, 15 came from the binary head alone, six from learned red flags alone, three from the level and binary heads together, and two from the red-flag and binary heads together.

With 85 historical emergencies and 10 mandatory vital-rule false positives, the mathematical precision ceiling on that cohort is 89.47% even if all 85 true emergencies alert and every other false alert disappears. Keeping the additional five deterministic complaint-rule alerts yields an 85% ceiling. These ceilings describe that cohort and its reference labels.

## Reproduce

From FULL_CODE on the existing Windows setup:

```bat
..\.venv\Scripts\python -m pip install -r requirements-emergency-study.txt
..\.venv\Scripts\python -m ml.emergency_study
```

The experiment writes its raw scorer output and threshold sweep to .opd/h1/emergency-study.json. It does not produce a release artifact. The score tables below report strict recall and F1 for Level 1 or 2 alerts. Official recall also counts true emergencies routed to ABSTAIN. The false-negative column counts official misses. The machine-readable file includes strict false negatives as well.

## Development comparison

Across all 70 classifier and threshold combinations, the highest precision that met both recall constraints was 66.86% at the enhanced Logistic Regression threshold of 0.28. The incumbent reached 67.07% on the same visits.

| Model | Precision | Strict recall | Official recall | F1 | FP | Official FN | Safety | Department accuracy | Red-flag F1 | Abstain rate | Primary | Fit seconds | Head ms/visit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Incumbent Logistic Regression | 0.6707 | 0.8819 | 0.9134 | 0.7619 | 55 | 11 | 0.8598 | 0.9552 | 0.6320 | 0.0522 | 0.8573 | 76.81* | 0.0007 |
| Enhanced Logistic Regression | 0.5949 | 0.9134 | 0.9449 | 0.7205 | 79 | 7 | 0.8685 | 0.9481 | 0.6320 | 0.0522 | 0.8681 | 2.06 | 0.0011 |
| Linear SVM | 0.5294 | 0.9213 | 0.9528 | 0.6724 | 104 | 6 | 0.8633 | 0.9400 | 0.6320 | 0.0522 | 0.8657 | 1.27 | 0.0014 |
| XGBoost | 0.3611 | 0.9213 | 0.9528 | 0.5188 | 207 | 6 | 0.8198 | 0.9054 | 0.6320 | 0.0522 | 0.8362 | 1.43 | 0.0061 |
| CatBoost | 0.4480 | 0.8819 | 0.9134 | 0.5942 | 138 | 11 | 0.8244 | 0.9258 | 0.6320 | 0.0522 | 0.8331 | 5.44 | 0.0025 |
| LightGBM | 0.4634 | 0.8976 | 0.9291 | 0.6113 | 132 | 9 | 0.8362 | 0.9290 | 0.6320 | 0.0522 | 0.8436 | 1.09 | 0.0123 |
| Multilayer Perceptron | 0.2716 | 0.8898 | 0.9213 | 0.4162 | 303 | 10 | 0.7686 | 0.8683 | 0.6320 | 0.0522 | 0.7954 | 5.63 | 0.0018 |
| Calibrated ensemble | 0.5154 | 0.9213 | 0.9528 | 0.6610 | 110 | 6 | 0.8609 | 0.9375 | 0.6320 | 0.0522 | 0.8640 | 16.91 | 0.0231 |

*Incumbent fit time includes vectorisers and all shared heads. Candidate fit times include the emergency head and its calibrator. The ensemble uses the sum of member fit times. Batch head latency is measured on precomputed matrices and includes candidate calibration. It excludes feature extraction, scoring and HTTP.

## Frozen verification

| Model | Precision | Strict recall | Official recall | F1 | FP | Official FN | Safety | Department accuracy | Red-flag F1 | Abstain rate | Primary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Incumbent Logistic Regression | 0.6087 | 0.7671 | 0.8356 | 0.6788 | 36 | 12 | 0.8196 | 0.9468 | 0.4783 | 0.0546 | 0.8014 |
| Enhanced Logistic Regression | 0.5405 | 0.8219 | 0.8904 | 0.6522 | 51 | 8 | 0.8405 | 0.9411 | 0.4783 | 0.0546 | 0.8243 |

The selected head added 0.433 ms per visit to the offline verification run, including feature extraction and the candidate decision. The incumbent diagnostic pass took 0.731 ms per visit, including attribution calculations. The final 68-test backend regression run passed and the submission validator accepted all 8,872 visits.
