# OPD Triage Assistant
Zenith 2K26 · Team M1887 · MLR Institute of Technology

A nurse at a fictional district hospital has up to one minute to screen an arrival. Two first-contact doctors see about 800 visits a day. This research prototype recommends a priority, department and warning signs, or sends the visit directly to a nurse for review. Only a staff decision confirms a patient's priority. Use synthetic records only. The TalentAP H1 rubric is a teaching exercise and the system has no clinical validation.

## Finalized active model

**Original Logistic Regression** powers the nurse workspace, backend API and submission generator. All three load `FULL_CODE/ml/saved_models/h1.joblib` and verify its SHA-256 against the recorded production fingerprint. Its emergency probability threshold is **0.12** and its common red flag probability threshold is **0.40**. Tuned LR, CatBoost, ensemble, transformer and neural red flag models are available only for research.

For setup, restore the saved production artifact from a verified copy if it is missing. For the historical benchmark, `evaluate_models.bat` loads `FULL_CODE/ml/saved_models/hybrid/heads27.joblib`, verifies its training-frame hash, and scores fresh predictions on the 2,285 visits from August 27 through 29. The production artifact was fitted on all 21,455 labelled visits and is used to generate the hidden-test submission.

## Run on Windows

Install Python 3.12, Node.js 22 with npm, and Chrome for browser tests. Place the original H1_OPD_Triage_Assistant.zip next to this README. Alternatively set H1_PACKAGE to the extracted folder containing the organisers' evaluate.py. From Command Prompt:

```bat
cd FULL_CODE
setup.bat
start.bat
```

Setup installs locked frontend dependencies, creates a virtual environment beside this README, applies Alembic migrations, verifies the finalized H1 artifact and seeds fictional demo accounts. The default local database is SQLite. An existing DATABASE_URL in the project-root .env selects PostgreSQL. The supplied example environment is in FULL_CODE. Startup binds the API and UI to loopback. Open http://127.0.0.1:5173 and choose a portal. Use Ctrl+C to stop the servers. Demo nurse and management accounts are demo.nurse and demo.management with the local demonstration password TriageDemo!26. Keep the demo off public networks.

## Reproduce the submission

Run these commands from FULL_CODE with the saved checkpoints in place. The original archive, extracted data, databases, credentials and learned weights are excluded from Git. The submission CSV and aggregate reports are included.

```bat
prepare_data.bat
baseline.bat
evaluate_models.bat
generate_submission.bat
validate_submission.bat
simulate_queue.bat
run_tests.bat --browser
..\.venv\Scripts\python.exe -m scripts.benchmark_h1
package_submission.bat
```

Packaging validates the predictions and archives a fresh local clone of the committed branch. Commit any intended changes before packaging. The provisional output is M1887_H1.zip. The event is Zenith 2K26. TalentAP H1 defines the technical and submission requirements. The separate Participant Coding Guidelines were unavailable. Final team-ID confirmation and review against those guidelines remain outstanding.

## Data and architecture

The official package contains 21,455 labelled synthetic visits, 8,872 hidden-label visits, an arrival log covering all 30,327 visits, 13 departments and 30 allowed warning codes. Training visits span August 3–29, 2026. The test period spans August 30–September 9. One-to-one joins use visit_id. Visits have no linked patient identity. The model uses intake information only. Visit IDs, consultation timing, labels and future visits are excluded from predictive features.

Training level counts are 89, 766, 3,959, 9,677 and 6,964 for Levels 1–5. There are 855 true emergencies and 413 unassessable records. Both BP columns are missing in 4,532 training visits, pulse in 2,122, temperature in 2,354 and oxygen in 2,558. The preparation command writes the full class, department, red-flag and missing-value distributions to .opd/h1/data-audit.json.

React and TypeScript provide the public page and three portals. FastAPI and SQLAlchemy persist original intake, assessment revisions, triggered rules, staff decisions and audit events. Migration 0003 adds nullable infant age, pregnancy and arrival mode, and seeds the official catalogue. Existing records keep their original department IDs and names, including retired departments. New decisions use the official catalogue. Optional duration, severity and respiratory rate remain available for historical compatibility.

The nurse registration and batch CSV generator both use the decision function in FULL_CODE/ml/h1_model.py. An authenticated nurse may also POST a single flat official intake to /api/intake/h1-assessment. This returns an assessment without registering a fictional patient. Raw and cleaned measurements, conversion status, triggered rules and priority changes are available for review.

## Decision policy

1. Check each measurement against primer section 7. BP requires a usable pair. Zero indicates a missing BP measurement. Contradictory or incomplete pairs require review. Convert temperatures between 86 and 113 °F to Celsius. Retain the original readings.
2. Apply independent section 3 emergency rules, including age-specific pulse and systolic cut-offs, infant temperature, pregnancy BP, oxygen and life-threatening symptom evidence. Critical findings return immediately. Any detected official red flag enforces at least Level 2. Emergency predictions always route to Emergency/Casualty.
3. Apply the primer's unassessable criterion when the complaint gives no usable information and at most one vital is usable. Conflicting or implausible measurements and uncertain infant age can also require immediate nurse review. Missing optional fields alone do not cause abstention. A missing local model sends noncritical cases to review.
4. For the other visits, combine normalised Unicode character and word n-grams with cleaned vital signs, missingness, age, conditions, medications, pregnancy, sex and arrival mode. Separate classifiers estimate level, emergency risk, department and multiple red flags. Enforce amber and infant priority floors and paediatric routing. Confidence is the classifier output for the returned level where available. Rule-only and abstained visits leave confidence blank.

The text model learns from the organisers' multilingual complaints and requires no translation service. Handwritten symptom rules also check context and negation. Free text, historical symptoms, transliteration, rare warning signs and simultaneous symptoms can still be misinterpreted. The package supplies no reliable per-language labels. The holdout report distinguishes Devanagari-containing complaints from the remaining complaints. Performance for individual transliterated languages is unverified.

## Evaluation

Earlier labelled visits through August 22 trained the candidate models. August 23–26 selected emergency and warning-code thresholds against the supplied scorer. Sparse logistic regression scored 0.8463 on development. The best SGD logistic candidate scored 0.7914. The selected configuration used thresholds of 0.12 and 0.40. The selected model was refitted through August 26 for the final August 27–29 holdout. The competition model was subsequently refitted on all 21,455 labelled visits. Some liblinear fits reached the iteration limit.

| Metric on the same 2,285 holdout visits | Supplied baseline | H1 assistant |
|---|---:|---:|
| Official primary score | 0.427950 | 0.866704 |
| Normalised safety score | 0.382985 | 0.866939 |
| Emergency recall including nurse referrals | 49.41% | 90.59% |
| Missed true emergencies out of 85 | 43 | 8 |
| Department accuracy | 63.96% | 96.76% |
| Red-flag micro F1 | 0.353741 | 0.686047 |
| Emergency precision for predicted Levels 1–2 | 58.82% | 66.06% |
| Exact level accuracy among non-abstained visits | 62.66% | 95.00% |
| Abstained visits | 30 (1.31%) | 125 (5.47%) |
| Non-emergency under-triage count | 274 | 24 |
| Over-triage count | 523 | 74 |

All eight missed emergencies were reference Level 2. Four received Level 3, one received Level 4 and three received Level 5. Five of the 77 catches were nurse referrals. The assistant sent all 43 unassessable holdout visits and 82 additional visits to review. The full labelled baseline reproduction scored 0.4645. The official scoring treats emergency abstention as a catch. A missed emergency costs 20. The model still missed eight emergencies, and rare-code recall remains a limitation. Holdout batch prediction took 1.10 seconds compared with 1.39 seconds for the baseline. Hidden truth was unavailable. See the complete scorer components, confusion matrices, script cohorts, timings and development candidates in [the evaluation report](FULL_CODE/ml/h1_results.json).

## Two-doctor simulation

Each OPD day starts at 08:00 with two available doctors. The scheduler releases visits at their official arrival times, assigns the next available doctor and honours each recorded consultation duration without preemption. FCFS uses arrival time and token order. Priority scheduling uses the predicted level, then the same arrival order. Abstentions receive immediate nurse review and are simulated at priority 2. Nurse processing time is assumed zero. There is no cross-day backlog or ageing adjustment. Lower-priority patients can wait longer. The report includes the effect on non-emergency waits, tail waits, utilisation and waits by level. Ground truth is used only after scheduling to identify true emergencies on the holdout. The hidden cohort uses predicted emergency status. [Simulation results](FULL_CODE/ml/h1_simulation.json)

On the 2,285-visit holdout, priority scheduling reduced mean true-emergency wait from 14.21 to 3.18 minutes (77.61%). Median wait fell from 2.93 to 0.27 minutes, and p95 fell from 50.91 to 0.88 minutes. The longest emergency wait **increased from 58.00 to 136.03 minutes**. Non-emergency mean wait increased from 16.98 to 17.48 minutes. These results describe simulated doctor availability and predicted priorities. They show a risk for individual patients when an emergency is missed.

## Application latency

In 50 local routine assessments, cold model loading took 830 ms. Warm shared inference took 5.70 ms at p50 and 8.32 ms at p95. Authenticated SQLite assessment requests through the ASGI test client took 22.52 ms at p50 and 36.00 ms at p95. These timings exclude network transit. A timed usability study with nurses remains outstanding. [Benchmark](FULL_CODE/ml/h1_latency.json)

## Judge walkthrough

1. Open Patient check-in and register a fictional arrival. Refresh to show the private receipt. Open the nurse queue to find that arrival.
2. In New patient, load **Illustrative emergency**. Show the oxygen reading of 83% and its independent Level 1 alert before saving. Open the assessment, show Emergency/Casualty and acknowledge the alert.
3. Load **Multiple red flags** for Level 2, then **Infant fever** and **Pregnancy blood pressure**. Inspect the codes and measurement checks. Use the Telugu or Hindi complaint to demonstrate preservation of the original text.
4. Load **Ambiguous complaint** to demonstrate ABSTAIN and the immediate review queue. Use **Unavailable vital signs** to show that a missing measurement can still permit an assessment.
5. Register **Routine complaint**, approve the suggestion, then record a reasoned nurse override. Inspect its revision history and queue position. Patient receipts disclose only the nurse-confirmed department.
6. Open Management → Model evaluation for official baseline comparison, emergency recall and simulated waiting times. Management receives aggregate views. Access to individual clinical records remains staff-restricted.

The source and licence for the retained CC0 anatomical heart are documented in [the original UI progress report](FULL_CODE/UI_PROGRESS.md). [Integration checklist and verification](FULL_CODE/H1_PROGRESS.md)

