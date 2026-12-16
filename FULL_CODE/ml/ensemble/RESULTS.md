# Keep Logistic Regression active

On the historical August 27–29 benchmark the hybrid traded three fewer false alerts for two more missed emergencies. Both models used the same 19,170 training visits, 2,285 evaluation IDs and 85 emergencies. The unmodified official scorer reproduced the release metrics. No threshold was changed after selection.

| Full pipeline | LR | Calibrated hybrid |
|---|---:|---:|
| Emergency precision | 66.055% | 67.308% |
| Official recall | 90.588% | 88.235% |
| Strict recall | 84.706% | 82.353% |
| Emergency F1 | 0.742268 | 0.740741 |
| TP / FP / FN / TN (strict) | 72 / 37 / 13 / 2163 | 70 / 34 / 15 / 2166 |
| Official misses | 8 | 10 |
| Primary score | 0.866704 | 0.853480 |
| Safety cost | 439.5 | 471.5 |
| Normalized safety | 0.866939 | 0.857251 |
| Department accuracy | 96.7593% | 96.8056% |
| Triage accuracy excluding abstentions | 95% | 95% |
| Flag precision / recall / micro-F1 | .808219 / .595960 / .686047 | .830769 / .545455 / .658537 |
| Abstentions | 125 | 125 |
| Policy average precision excluding review | .734322 | .705967 |
| CPU ms per visit in batches | .818 | 1.392 |
| CUDA CNN ms per visit in full pipeline | N/A | 1.967 |
| Serialized MB | 32.34 | 42.84 |

All eight LR misses persisted. The two additional misses were assigned one each to levels 3 and 4. Both policies sent five true emergencies to review. The 37 LR false positives comprised ten vital rules, five complaint rules, sixteen binary-only, four flag-only and two overlapping model triggers. The hybrid retained all 15 rule alerts, reduced binary-only alerts to 15 and flag-only alerts to two, with two overlapping triggers. Even a perfect classifier could achieve at most 85 / 100 = 85% precision with the rules fixed, or 80 / 95 = 84.21% with review fixed too. These bounds apply only to these visits.

## Development decision

| Blend | Best grid primary | Binary average precision |
|---|---:|---:|
| LR + CatBoost stack | .834744 | .82782 |
| Add XGBoost | .835508 | .82606 |
| LR + CatBoost + CNN stack | .834305 | .82592 |
| All five stack | .834305 | .82270 |
| Weighted LR + CatBoost + CNN | .842218 | .78229 |

The 50/25/25 average with emergency cutoff .15 and flag cutoff .55 led on development primary score while improving both recalls and cost. Development precision fell from 63.04% to 59.22%. Platt scaling improved this blend's development Brier score from .01898 to .01532. No incremental full-policy gain justified retaining XGBoost or LightGBM in this bundle. This limited grid cannot isolate every member's contribution.

On the historical benchmark, isolated binary average precision fell from .862242 to .812621 and Brier worsened from .011515 to .012434. See [aggregate data](../ensemble_results.json) for all operating points, reliability curves and confusion matrices.

Shared LR fits took 191.84 s for development and 274.03 s for the historical benchmark, with release solver convergence warnings. Base fits including prediction took 54.02, 52.58, 50.09 and 82.09 s using cached shared heads where applicable. Selection took 27.00 s. Final training process peak working set was 1.68 GB and CUDA allocation peaked at 229 MB. Evaluation peaked at 1.11 GB working set. Timings are single runs on a shared laptop. CPU and CUDA policy outputs matched. All 52 H1 and ensemble tests passed.

Production SHA-256 before and after was `AFD3E9803936DC801C8FEBFA0E6D2AD0E7BC7288EB01C8AC82187BE7022933BF`.
