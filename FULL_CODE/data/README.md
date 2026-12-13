# Legacy synthetic regression fixtures

The competition pipeline uses the official visit schema and commands in the [project README](../../README.md). This directory documents the earlier development generator.

The local generator populates `data/demo/patients.csv` with development-only synthetic records. It includes fictional vitals, complaints in English, Telugu and Hindi, and contextual fields. `python -m ml.generate --count 30000` creates a larger development dataset.

## Development fixture fields

| Fields | Meaning |
| --- | --- |
| `record_id`, `patient_id` | Unique encounter ID and stable patient/group ID |
| `age`, `complaint` | Age in whole years and original complaint |
| `triage`, `department` | Reference integer level from 1 to 5 and the canonical department name |
| `gender`, `language` | Optional categorical intake fields with codes used in the API |
| `duration_hours`, `severity` | Optional duration in hours and reported severity from 0 to 10 |
| `systolic`, `diastolic`, `heart_rate`, `respiratory_rate`, `temperature`, `spo2` | Optional numeric measurements in mmHg, bpm, breaths/min, °C and percent |
| `history`, `conditions`, `medications`, `allergies` | Optional fictional or synthetic context |
| `unavailable` | Pipe-separated names of measurements explicitly unavailable. Leave their value cells blank. |
| `split` | Optional organiser labels `train`, `validation` and `test`. A train/test-only partition is also supported. |

CSV input uses UTF-8. A blank optional numerical value stays missing. Structured symptom categories are encoded as multihot features. Patient and visit identifiers, language labels, and outcome labels are excluded from prediction features. Exact duplicates are counted. Conflicting duplicate labels, patients assigned to multiple splits and invalid rows produce an actionable import error.

The example column mapping applies only to legacy fixture imports. The official pipeline reads the supplied CSV files directly.
