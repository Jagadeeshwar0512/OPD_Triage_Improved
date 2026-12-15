# Historical H1 comparison

**Preferred model — Original ML.** The development selection was char. Differences subtract the historical Logistic Regression result from that candidate. The last column gives the overall decision.

Synthetic nurse-assist benchmark only. The August 27–29 holdout was previously inspected. All fits used the same 19,170 earlier visits. The official scorer checked 2,285 identical IDs including 85 emergencies. No hidden-test accuracy is available.

Metric | Original ML | Basic DNN | Transformer Hybrid | Difference | Preferred model
--- | --- | --- | --- | --- | ---
emergency_precision | 0.66055 | 0.354167 | 0.557377 | -0.103173 | Original ML
emergency_recall | 0.905882 | 0.858824 | 0.858824 | -0.047058 | Original ML
strict_recall | 0.847059 | 0.8 | 0.8 | -0.047059 | Original ML
emergency_f1 | 0.742268 | 0.490975 | 0.657005 | -0.085263 | Original ML
pr_auc | 0.861825 | 0.742919 | 0.796741 | -0.065084 | Original ML
tp | 72 | 68 | 68 | -4 | Original ML
fp | 37 | 124 | 54 | 17 | Original ML
fn | 13 | 17 | 17 | 4 | Original ML
tn | 2163 | 2076 | 2146 | -17 | Original ML
n_missed_emergencies | 8 | 12 | 12 | 4 | Original ML
team_cost | 439.5 | 830.5 | 688.5 | 249.0 | Original ML
primary_score | 0.866704 | 0.742013 | 0.776023 | -0.090681 | Original ML
department_accuracy | 0.967593 | 0.877778 | 0.92963 | -0.037963 | Original ML
exact_accuracy_all | 0.898031 | 0.822319 | 0.856455 | -0.041575 | Original ML
exact_level_accuracy_non_abstained | 0.95 | 0.869907 | 0.906019 | -0.043981 | Original ML
red_flag_precision | 0.808219 | 0.490196 | 0.454545 | -0.353674 | Original ML
red_flag_recall | 0.59596 | 0.252525 | 0.30303 | -0.29293 | Original ML
red_flag_micro_f1 | 0.686047 | 0.333333 | 0.363636 | -0.322411 | Original ML
abstention_rate | 0.054705 | 0.054705 | 0.054705 | 0.0 | Original ML
appropriate | 46 | 46 | 46 | 0 | Original ML
unnecessary | 79 | 79 | 79 | 0 | Original ML
n_under_triage_non_emergency | 24 | 79 | 77 | 53 | Original ML
n_over_triage | 74 | 189 | 113 | 39 | Original ML
rule_regressions | 0 | 0 | 0 | 0 | Original ML
seconds | unavailable | 32.955127 | 42.72014 | unavailable | Original ML
bytes | 25150889 | 2093047 | 473018717 | 447867828 | Original ML
peak_rss | 414212096 | 414945280 | 819777536 | 405565440 | Original ML
cpu_p50_ms | 12.6571 | 3.8371 | 134.77005 | 122.11295 | Original ML
cpu_p95_ms | 19.540545 | 6.913385 | 163.75503 | 144.214485 | Original ML

Official recall credits emergency abstentions. Strict recall, F1 and the binary counts treat review as a negative. PR-AUC integrates the binary head across all visits. Dots show the combined policy, including rules. The JSON includes Wilson 95% intervals, script presence, age, pregnancy, missing measurements, cost breakdowns and confusion matrices.

## Development evidence

Training ended before August 23. August 23–26 supplied validation loss, probability calibration and threshold selection. Calibration methods were compared chronologically within this window. Thresholds favor official recall ≥90.5882% and strict recall ≥84.7058%, then primary score. If none qualify, the highest primary score is diagnostic only.

Run | Epoch | Calibration | Emergency / flag cutoffs | Primary | Precision | Official recall | Strict recall | Rule / learned FP | Missed
---|---|---|---|---|---|---|---|---|---
basic | 4 | platt | 0.05 / 0.8 | 0.76358 | 0.3733 | 0.907692 | 0.8615 | 33 / 155 | 12
hybrid | 16 | platt | 0.01 / 0.8 | 0.535188 | 0.1072 | 0.930769 | 0.8846 | 33 / 925 | 9
hybrid-focal | 15 | platt | 0.01 / 0.8 | 0.536009 | 0.1068 | 0.938462 | 0.8923 | 33 / 937 | 8
char | 8 | platt | 0.05 / 0.8 | 0.7999 | 0.4409 | 0.907692 | 0.8615 | 33 / 109 | 12

## Holdout errors

- Original ML produced 15 rule and 22 learned false alerts. Of 13 strict false negatives, 5 went to review and 8 were missed.
- Basic DNN produced 15 rule and 109 learned false alerts. Of 17 strict false negatives, 5 went to review and 12 were missed. Overlapping false alerts included 109 binary, 20 level and 4 flag triggers.
- Transformer Hybrid produced 15 rule and 39 learned false alerts. Of 17 strict false negatives, 5 went to review and 12 were missed. Overlapping false alerts included 39 binary, 7 level and 3 flag triggers.

The candidate changed false alerts by +17 and official misses by +4. Its missed-emergency cost was 240.0 versus 160.0. Over-triage cost was 162.0 versus 111.0.

Visits with missing measurements accounted for 6 candidate misses and 3 original misses. The subgroup counts overlap. The observed differences do not establish a cause.

## Training and reproducibility

Basic uses word TF-IDF. Hybrid uses frozen multilingual E5-small with labeled text fields and mean pooling over up to 128 tokens. Char adds 2–5 character TF-IDF n-grams. Both lexical vocabularies are limited to 2,048 features. E5 was already available locally. The CPU-only installation and 6 GB GPU made larger encoders and fine-tuning less attractive. No language-specific accuracy is assumed.

The structured branch uses the existing audited vital states and bands. Shared fusion feeds four heads. Training uses seed 42, AdamW at 0.001 with a half-rate first epoch and decay, batches of 256, gradient clipping at 1 and patience of three epochs. The objective combines weighted triage cross-entropy, ordinal distance, department cross-entropy and weighted binary losses. The focal variant changes the emergency term only. The validation proxy sums unweighted triage, department and binary losses.

Development fits took 164.4 seconds in total. Checkpoints, vectors and visit-level outputs stay in the ignored .opd/dl directory. From FULL_CODE run train_deep_learning.bat to resume, evaluate_deep_learning.bat to rescore, or compare_models.bat to redraw the report. Only load trusted local checkpoints.

## Measurement limits

Original decisions were verified against the archived scores. The reconstructed LR binary head used the original iteration limit and emitted a convergence warning. Its PR curve is supplementary. Original timing and size use the deployed artifact. CPU latency covers 30 warm model-routed visits. Peak RSS is the cumulative process high-water mark, including preprocessing. Seconds cover final neural fitting only. GPU measurements are unavailable on CPU-only PyTorch.

The acceptance gate requires improved precision and primary score, preserved recall, department accuracy and flag F1, no additional misses, cost or rule regressions, CPU p95 below 250 ms, weights below 1 GB and process peak below 4 GB. These resource limits are experimental assumptions. Section 2 targets remain aspirational.

![Historical results](model_comparison.png)

![Training and precision recall](deep_learning_curves.png)
