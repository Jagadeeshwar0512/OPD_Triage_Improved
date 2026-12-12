# Zenith 2K26 · M1887 · H1 integration
The TalentAP H1 package governs the synthetic dataset, teaching rubric, scoring and packaging. M1887_H1.zip is provisional. Participant Coding Guidelines were unavailable. Keep local data and model weights out of Git. No remote publication authorised.

## Audit and acceptance checklist
The original working tree contained an untracked official archive and spec/dataset.txt on main. Development is on official-h1-integration. Retain the cinematic heart asset, portals, role checks, receipt cookies, revisions, decisions and alert history. The old six-vital completeness check, synthetic XGBoost artifact, eight departments, single emergency level and random-split report are incompatible.

1. Verify official archive, catalogue, scorer and join integrity.
2. Add infant months, pregnancy and arrival mode with historical compatibility.
3. Clean readings and implement independent priority floors and red flags.
4. Train multilingual sparse text/structured predictors on earlier labelled days.
5. Select thresholds on development days, evaluate once on the later holdout.
6. Share live and batch decisions, preserve raw measurements and evidence.
7. Integrate portals, confirmation and immediate review.
8. Simulate two non-preemptive doctors.
9. Generate, validate and commit exact submission.
10. Package FULL_CODE, document limitations and run test/build/demo workflows.


## Implemented on the integration branch

- Verified the archive, all CSV layouts, required join and disjoint partitions. Full training baseline was run with the supplied Python programs. Score 0.4645, recall 474/855, 381 misses.
- Added additive migration 0003, historical department retention, age in months, pregnancy, arrival mode, optional vital intake and original/cleaned measurement audit.
- Added independent primer rules, 30-code catalogue coverage, mandatory emergency routing and urgent manual review. Integrated common live and batch predictor into registration, review and queue.
- Added CPU text and structured models, development threshold search, held-out scoring, two-doctor simulator, CSV validator, aggregate management comparison and judge demo cases.
- Initial integration run passed 57 backend tests. Browser coverage revealed a landing-page test still expected the previous capitalisation of the Level 4 label. Final structure and final verification follow below.

## Resume record and acceptance evidence

| Spec sections | Implemented work and evidence |
|---|---|
| 1–4 | Branch and original working tree audited. Authoritative ZIP extracted into ignored storage. `ml/h1_data.py` validates the one-to-one joins, counts, labels and catalogues. See the generated `.opd/h1/data-audit.json`. |
| 5–10 | API schemas, revision persistence, migration 0003, official departments, multi-label warnings, independent floors and immediate nurse review are in `backend/app` and `ml/h1_rules.py`. Historical departments retain their IDs. |
| 11–16 | `ml/h1_model.py` implements the shared predictor. `ml/h1.py` fits text and tabular features on earlier visits, tests two classifier families and six threshold configurations, invokes the official scorer and refits the selected model on all labels. |
| 17 | The five-column CSV contains 8,872 unique official IDs. The supplied parser and stricter catalogue, uniqueness and routing checks passed. |
| 18–20 | Nurse registration, emergency preview, confirmation, overrides, patient receipts and aggregate management evaluation use the integrated workflow. Authenticated flat H1 JSON can be assessed without creating an identity. |
| 21–24 | Two-doctor simulation, preserved heart and landing assets, CPU inference benchmarks, role restrictions and synthetic-only demonstration are covered in the README. |
| 25–28 | Tests run from FULL_CODE. Windows commands cover preparation, baseline, training, evaluation, generation, validation, simulation, testing, startup and fresh-clone packaging. The team archive contains only the required roots. The working repository also retains the user's original spec. |
| 29–33 | The root README includes the event and package distinction, judge walkthrough, evaluation, limitations and reproduction commands. Aggregate score, queue and timing reports are stored under `FULL_CODE/ml/`. |

### Measured outcomes

The official scorer returned 0.866704 on 2,285 chronological holdout visits, compared with 0.427950 for its supplied baseline. The model caught 77 of 85 emergencies, including five nurse referrals. All eight misses were reference Level 2. Their predicted levels were 3 (four), 4 (one) and 5 (three). Missed warning codes included cardiac chest pain, seizure, severe bleeding, major trauma, poisoning and major burns. The full report contains the confusion matrices and review counts.

Priority scheduling reduced mean true-emergency wait by 11.03 minutes (77.61%). A missed Level 2 emergency ranked Level 5 waited 136.03 minutes, the longest emergency wait under priority ordering. True hidden-set outcomes are unavailable. Benchmarks use a local SQLite test client. No real nurse timing or clinical validation study was performed.

### Changed files and compatibility

- Added the five `ml/h1*.py` modules, three JSON result reports, migration 0003, boundary/consistency tests, Windows commands, benchmark and packaging scripts, and the committed predictions.
- Updated intake, models, routes, rule engine, assessment and reporting, demo records, frontend forms, queue indicators and operational charts. Preserved nurse decisions and prior intake revisions.
- Moved the existing application and dependency manifests into FULL_CODE. Retained the earlier synthetic training tools for regression coverage. The official live assessment no longer loads their artifacts. The cinematic artwork, attribution, patient portal and management portal are retained.
- Re-run the official pipeline only when data, rules, training code or selection policy changes. Regenerate queue results after predictions change. Use the README's commands from FULL_CODE. Keep the trained weights and official source data local.

### Release checks

Windows setup completed against the existing PostgreSQL database. A startup smoke test launched the normal batch entry point, reached the frontend and received a ready PostgreSQL health response. Browser tests use a separate disposable SQLite database. The final Python suite passed 68 tests, including rejection of corrupt joins, invalid submission files and wrong emergency routing. Five frontend unit tests passed. The TypeScript check and production build succeeded. Nine Playwright scenarios exercised the landing page, receipts, access control, nurse decisions and management reports. The local demo uses the released model.

The regenerated CSV matched the previous generated file byte for byte. Its Windows working-copy SHA-256 is `681e1cf8e06000f2e780d90d2b7c767dd2c1ea2544774423d2cb5d2ff6c889b7`. Git may normalise line endings in the archive. The packager compares its CSV to the validated working copy by line and checks archive integrity. The frontend test-tool update removed the advisories seen during setup. The final locked npm install reported zero vulnerabilities.

The eight missed emergencies, finite synthetic language coverage, zero-time nurse-review assumption and absence of a timed nurse usability study remain limitations. The hidden leaderboard score is unknown. Final team-ID confirmation and the unavailable Participant Coding Guidelines are the outstanding administrative checks.
