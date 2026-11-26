# Guided four-class check — 15 November 2026

Model calibration: `recordings/har_20261115_080952_349448_UTC.npz`.
Independent prompted capture: `recordings/validation_20261115_092859_702412_UTC.npz`.
Measured report: `recordings/validation_20261115_092859_702412_UTC.validation.json`.

The laptop operator remained separate from the activity participant. The
operator's seated position behind RX does not invalidate this arrangement.
Each phase waited for operator confirmation, excluded a five-second settling
period and collected 20 seconds of actual CSI. No guided samples were fitted
to the classifier.

| Prompted activity | Valid packets | Correct raw windows | Recall |
| --- | ---: | ---: | ---: |
| EMPTY | 1883 | 37/37 | 100% |
| SITTING | 1899 | 37/37 | 100% |
| STANDING | 1988 | 0/37 | 0% |
| WALKING | 1938 | 17/37 | 45.9% |

Overall: **91/148 windows correct, 61.5%**. These overlapping windows are not
148 independent trials. All standing windows were called EMPTY. Walking was
called STANDING 18 times, WALKING 17 times, and EMPTY/SITTING once each.
One malformed CSI line was rejected in SITTING; the usable stream was sufficient
for 37 full windows in every phase. Missing serial data does not explain the
standing failure.

The former 98.6% score used later windows from the same calibration recordings.
It did not establish accuracy in a separate activity session. The guided result
is the relevant measured evidence for this check; four-class recognition is
not currently reliable.

## Recorded feature changes

Calibration mean RSSI was approximately -42.9 dBm EMPTY and -55.9 dBm STANDING.
The guided capture averaged -52.0 dBm EMPTY and -52.5 dBm STANDING. RSSI alone
cannot determine posture or identify the physical cause of a change.

With the training-derived carrier mask, guided STANDING's median carrier
profile differed from EMPTY by about **0.24 dB** on average; SITTING differed
by about **1.86 dB**. Median temporal spread was about 0.44 dB EMPTY, 0.51 dB
SITTING, 0.85 dB STANDING and 1.09 dB WALKING. The standing signal is not
identical to EMPTY, but the saved classifier did not use these differences
successfully in this session.

## Session-level diagnostic experiment — not deployed

The original LR/PCA architecture was trained on three historical sessions and
tested on the fourth, without random window splitting. Whole-session accuracy
was approximately **34.5%, 60.8%, 48.6%, and 39.2%**, depending on the held-out
session. The complete guided recording stayed out of all fitting.

Training on all four historical sessions and testing the guided recording
gave only **31.1% accuracy**. This experiment was rejected; it has not replaced
the normal model. Detailed results are in
`.build/cross_session_baseline_review_20261115.json`.

The user subsequently confirmed both boards are at approximately the same table
height and the standing participant is on the line between them. There is no
established gross height/off-line placement error to correct on that evidence.

An offline session-reference experiment compared fixed LR/RBF-SVM and PCA/no-PCA
choices on held-out historical sessions. Its historical-session selection used
relative motion features with LR/no PCA. Retrospective guided evaluation, with
the first eight EMPTY seconds used only as a reference and scoring EMPTY after
10 seconds, recognised 17/17 EMPTY, 36/37 SITTING, **0/37 STANDING** and 34/37
WALKING windows. It was rejected rather than deployed. The guided samples were
not used to fit the classifier, and the historical folds selected the settings;
the guided data had been inspected during diagnosis, so these results are not
a blind final test. Details: `.build/empty_reference_session_audit.json`.

No classifier, feature, smoothing or firmware changes were deployed from those
failed experiments. At the user's request, `calibrate_har_blocks.py` provides
the next data protocol: two separately prompted training rounds and a wholly
held-out third round, keeping the original LR/PCA algorithm. It does not claim
an improvement until the third-round results are actually measured, and it does
not automatically replace the normal model. See `BLOCK_CALIBRATION_README.md`.
