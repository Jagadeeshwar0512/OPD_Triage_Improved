# OPD Triage experience

## Routes and boundaries

| Entry | Experience | Access |
| --- | --- | --- |
| `/` | Seven-chapter illustrated journey, language examples, priority comparison and workspace previews | Public |
| `/patient` | Check-in, registration token, visit status and nurse-confirmed department | Private receipt scoped to the submitting browser |
| `/workspace` | Nurse dashboard and the existing intake, assessment, alert, queue and history screens | Nurse or read-only clinical observer |
| `/management` | Reporting period, arrival volume, waiting times, triage and department distribution, current queue and emergency alert counts | Authenticated management or clinical staff |
| `/management/evaluation` | Saved model evaluation, language breakdown and measured model latency | Authenticated management or clinical staff |

A patient check-in creates a normal visit, intake snapshot and audit entry in one transaction. The existing intake service runs its emergency rules before committing the visit. Staff can find the visit in the queue, record measurements, assess it and confirm a decision. A separate inactive service identity records the origin of patient submissions.

The public receipt contains a registration token, workflow status and any nurse-confirmed department. A signed, path-scoped HttpOnly cookie grants access for 24 hours. The displayed token is a reception reference. There is no public token lookup or cross-device account recovery. Clearing the browser receipt preserves the staff record. Patients should use fictional details and speak to staff immediately about urgent symptoms.

Management signs in through the existing staff session system. FastAPI checks the account role on every clinical endpoint. The management interface reads aggregate analytics and evaluation data. Existing clinical observers retain their read-only access to patient workflows.

## Scene architecture and credits

Native scrolling drives a continuous position between chapter anchors. The camera approaches the textured heart and a clipping plane reveals its wire surface. Vessel contours and moving points resolve into intake fields, separate safety and model paths, six connected hospital stations, and finally three role entrances. The language example is explicitly fictional. The example review never creates or changes a clinical assessment.

The landing route loads Three.js and the GLB separately from operational pages. The scene caps device pixel ratio, stops drawing the heart beyond its chapters, responds to page visibility and disposes of graphics resources on unmount. Reduced motion uses a static heart and discrete chapter states. Model download or graphics failures leave the static illustration and ordinary links usable.

The textured heart is Mint’s **Anatomical Human Heart**, released under CC0 1.0. The original asset is 1,775,804 bytes and contains 18,534 triangles. The bundled WebP is derived from the publisher’s transparent render. The heartbeat, camera, lighting, vessel diagram and hospital illustration belong to this implementation. The model and vessel sequence are artistic illustrations. [Source, file facts and licence](https://mint.gg/free-3d-models/anatomical-human-heart) · [CC0 dedication](https://creativecommons.org/publicdomain/zero/1.0/)

Oryzo and Lusion informed the persistent object, changing viewpoints and chapter pacing. [Oryzo](https://oryzo.ai/) · [Lusion](https://lusion.co/)

## Verification

| Check | Result |
| --- | --- |
| TypeScript and Vite production build | Passed |
| Backend tests | 23 passed, including patient isolation, idempotent check-in, nurse-confirmed department, emergency escalation and management permissions |
| Frontend unit tests | 5 passed |
| Chrome workflows against the production frontend and isolated SQLite API | 9 passed |
| Responsive inspection | All seven chapters at 1440, 820 and 390 px. Patient and management screens at 1360 and 390 px. Checked forward and reverse chapter navigation. |
| Graphics fallback | Checked reduced motion, failed GLB download and disabled WebGL. Reduced motion requested neither the scene bundle nor the model. |
| Resource isolation | Direct patient and staff route tests checked that the landing scene and model were absent. The production scene chunk is about 147 kB gzipped, in addition to the GLB. |
| Local timing | One local production Chrome sample recorded first contentful paint at 240 ms. This measures the first visible content, before the model is ready. |

The project remains a local research and hackathon prototype. For the subsequent official dataset evaluation, see [the integration record](H1_PROGRESS.md). Clinical validation remains outside the scope of this synthetic prototype. The application has no separate doctor portal. Consultations continue through the existing clinical workflow.
This document records the earlier UI phase. See the integration record for current dependency and test results.
