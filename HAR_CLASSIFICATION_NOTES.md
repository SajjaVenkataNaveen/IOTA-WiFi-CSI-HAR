# CSI classification: current three-class mode and historical results

## Current mode: EMPTY, SITTING, WALKING (2026-11-24)

### Latest clarification: restore the automatic old.py-style flow

The user clarified again that they want automatic calibration, fitting, then
live testing like `old.py`, without operator key labels. Their most recent
`--online` run had label unset throughout, so it performed zero updates and
only used the saved model. It predicted WALKING for 14 user-reported EMPTY
windows. The supervised-key workflow is not the requested default.

The plain command now ALWAYS starts fresh EMPTY -> SITTING -> WALKING
collection, fits once and starts live testing automatically:

```powershell
python iota_csi_4class_har.py --port COM20
```

There is no silent remembered-calibration reuse. Existing captures are reused
only with an explicit `--reuse` or `--session` option. The manual-label
`--online` mode remains optional and is not part of the command above. EMPTY
instructions establish a fixed participant waiting place outside the region;
after fitting, the script explicitly returns the participant/operator to the
original EMPTY arrangement before live testing, as the binary reference does.
That preparation step is not an additional labelled capture phase.

Input support is now diagnostic by default, matching the requested three-label
output. `--strict-input-check` explicitly enables UNCALIBRATED rejection.
Removing that veto is a workflow/display decision, not an accuracy fix: raw
model mistakes can still occur. Rebuilding verified raw capture archives after
a code change recomputes the model and does not reuse old validation claims.
Original capture hashes and actual activity labels are still checked.

A separate 15-second EMPTY diagnostic was captured from the user's current
statement that the region was empty, with an instruction to keep it clear.
It is `recordings/empty_diagnostic_20261124_155203_059924_UTC.npz`, 1,456 valid
packets, and was kept OUT of classifier training. The existing latest-session
model classified its 27 windows as 18 EMPTY, 4 SITTING, 5 WALKING. Recognition
therefore remains unreliable despite fixing the requested automatic flow.

Investigations not deployed: subtracting common packet gain did not reduce
motion in that capture; flooring quantized amplitudes before the logarithm
left the 18/27 EMPTY score unchanged; fitting on all calibration windows
reduced it to 15/27; reversing the decision hierarchy improved that diagnostic
to 23/27 but still failed all 14 earlier confirmed EMPTY windows. None justified
another claimed classifier fix. Supporting audits are
`.build/quantization_floor_audit.json` and `.build/full_calibration_fit_audit.json`.
The supplied training/test data were not fabricated or relabelled to make
these scores appear better. No reliable three-class live accuracy is claimed.

The entries below describe earlier iterations and the superseded online-key
recommendation.

### Supervised online learning, explicitly requested by the user

The user clarified that they want the model to keep learning during live
prediction, with the laptop operator providing real E/S/W activity labels.
The earlier `--calibrate` command only collected training blocks, fitted once,
then tested without further learning. It did not implement that request.

Run the new mode with the current saved seed calibration:

```powershell
python iota_csi_4class_har.py --port COM20 --online
```

While the participant performs the activity, the operator presses E for EMPTY,
S for SITTING, W for WALKING, without Enter. These keys supply ground truth;
they never select/force the displayed prediction. Allow a full two-second
window after label changes. P clears the label and pending supervision. F
freezes/resumes learning while keeping labels for testing. Q or Ctrl+C stops.
F allows labelled testing with a frozen model after teaching each activity.
No activity label is available at startup until the operator supplies it.

`online_har.py` wraps the same two StandardScaler/PCA/LogisticRegression models.
Original fitting prefixes are preserved as anchors for all three classes.
Only real operator-labelled windows that end strictly before the current test
window starts can update the models, and selected training windows also do
not overlap each other. Mixed/transition windows are not assigned labels.
Each frame's prediction, probabilities, label and model version are logged
before updates. The classifier never learns from its own predictions.
Recent genuine updates are bounded per class; no samples are fabricated.

Both scaler/PCA/classifier pipelines refit together on the anchored plus
trusted recent training inputs. This keeps transforms and weights consistent
as new channel conditions are learned. Ordinary input-support distances remain
logged but are advisory in this operator-supervised mode. They do not create
UNCALIBRATED vetoes. The static/non-online mode retains its rejection policy.

Real labelled updates are saved without pickle to
`recordings/online_<source_session_name>.npz`. Restarting the same `--online`
command restores those samples after checking the seed manifest hash, feature
signature, carrier order and label provenance, then refits the model. The
current operator label is never restored. The regular live log and its
`.labels.jsonl` companion preserve labels, predictions-before-update,
supervised update times and separate learning/frozen counts. Pending labels
are cleared on an actual CSI outage.

The latest three-phase run had 216 raw predictions: 108 SITTING, 61 WALKING,
47 EMPTY. The guard vetoed 97 windows, including 87 of the raw SITTING outputs.
This explains much of the absent SITTING display, but no activity timeline was
provided for that run, so it is not an accuracy score. The fresh calibration
and live test were sequential, not supervised online updates.

Retrospective supervised online replay of the earlier user-confirmed sixteen
EMPTY windows improved raw correct counts from 0/16 to 5/16 while updating
from older labelled windows. It remained unreliable, and its final four raw
predictions were still wrong. This is evidence that real updates occur, not
proof of reliable live recognition. Replay updates were kept out of the active
user model/state. The audit is `.build/supervised_online_empty_replay.json`.
Measured refits in that replay took at most about 70 ms. No new live capture
or unlabelled self-training was performed to manufacture a better score.

Forty-four software tests cover absent labels, labels not forcing predictions,
training/test timing, transition exclusion, freezing, clearing labels on gaps,
bounded persistence, restart without a restored label, rejection of predicted
label provenance, Windows keys without Enter, and real packet/live-loop
wiring. These tests verify the online mechanism, not general live accuracy.
CSI parsing, features, saved raw recordings and ESP32 firmware are preserved.

### Latest: confirmed EMPTY failure and input-support rejection

The user confirmed that the sensing region was EMPTY during all 16 windows in
`recordings/live_20261124_151040_789371_UTC.jsonl`. All 16 raw predictions were
WALKING (mean probability 0.999991), before smoothing. The logged feature vectors
reproduce those probabilities with the saved model. The receiver supplied
185--202 valid packets per two-second window, so this was not missing CSI.
Live RSSI means were approximately -58 dBm, versus roughly -44 to -46 dBm
across the saved EMPTY blocks. The physical reason for the signal change has
not been established.

The original presence StandardScaler places the failed windows far outside the
recorded fitting inputs. A new input-support check uses nearest fitting-window
RMS distance in that scaled feature space. Its cutoff is 1.25 times the 99th
percentile calibration-validation distance, learned without using the failed
test inputs. For this source the cutoff is approximately 1.372; the failed
EMPTY windows have distances 6.04--8.54. All 108 calibration-validation windows
are accepted, while all 16 failed test windows are rejected.

Normal live output now reports `UNCALIBRATED` for unsupported inputs. This is
a status, not an extra human activity class. Raw model probabilities remain in
the log, no activity is inferred for unsupported input, and the display
smoother resets to prevent stale labels carrying into supported data. The
three trained classes remain EMPTY/SITTING/WALKING. No failed EMPTY test window
was used to retrain the classifier or set its support cutoff.

This prevents these misleading WALKING displays; it does not fix activity
recognition on this changed signal. The retrospective guarded test has zero
coverage and undefined accepted-window accuracy, not 100% accuracy. Original
logs remain unchanged. The user's post-hoc ground-truth statement and measured
results are saved separately in the corresponding `.user_label_report.json`.
The guarded calibration report is `reference_guarded_v2_validation.json` in
the saved reference session. Thirty-five software tests pass, including the
actual 16-window failure and preservation of model/support references during
that test. No further live capture was started for this investigation.

To collect a replacement calibration under current conditions, the explicit
command remains `python iota_csi_4class_har.py --port COM20 --calibrate`, with
exactly EMPTY, SITTING and WALKING phases. This is a collection option, not a
promise that subsequent live accuracy will be perfect. Automatic reuse alone
cannot compensate for inputs outside the recorded calibration conditions.

### Latest: three-phase collection, corrected state handling, saved calibration ready

The user rejected the six-phase workflow. Fresh collection now has exactly
EMPTY (30s), SITTING (35s), WALKING (45s), with normal laptop-side operator
movement allowed during EMPTY. No extra EMPTY/SITTING phases or Enter prompts
are used. The normal command remembers and reuses the existing verified capture
manifest through `active_har_session.json`, so the user's already-collected CSI
does not have to be collected again:

```powershell
python iota_csi_4class_har.py --port COM20
```

`--calibrate` explicitly requests fresh three-phase collection. The ready
recordings are `recordings/reference_3class_20261124_143453_456720_UTC/`;
their original six source blocks and original validation report remain intact.
Reusing these saved blocks does not rerun their collection prompts. Normal
startup hides the old per-block fitting table; `--diagnostic` exposes details.
Each saved source file is verified against its original SHA256 before fitting.

The saved 257-window live log exposed a concrete state-machine fault. The
original threshold search chose the first equally good cutoff (0.10), then
the binary exit rule created a wide probability dead band. The display
reported an occupied activity in 64 windows whose smoothed EMPTY probability
exceeded 50%, and returned to STARTING midstream at windows 25, 26, 190, 191,
211 and 212 despite uninterrupted CSI. These observations concern model/output
consistency; the live log has no participant ground-truth timeline.

Threshold ties now prefer the best cutoff closest to 0.5 (0.39 for the saved
data). Four entry and five exit confirmations share that cutoff, bounding how
long the previous presence state can persist against consistent contrary
evidence. Confirmed state transitions no longer clear the output to STARTING.
STARTING still applies at initial startup or after an actual CSI outage.

SITTING/WALKING now compares full features with a smaller motion feature set
on the same purged calibration validation windows. Selection uses the worse
class recall, then macro F1, then fewer features. For the saved data both heads
achieved 100% on these development tails; motion was selected with 113 features
instead of 227. The presence model still uses the original CSI features and
StandardScaler + PCA + Logistic Regression. No unlabelled live window is fitted
or relabelled. Logs include the model type, threshold, feature set and source
session as well as the original inputs/probabilities.

Replaying the same unlabelled stream with the corrected logic/model produced
four initial STARTING windows and none midstream. Occupied displays with EMPTY
probability over 50% fell from 64 to 40; this is not a recognition accuracy
measurement, and confirmation delays can still hold a prior state briefly.
The saved calibration tails remain 48/48 EMPTY, 33/33 SITTING, 27/27 WALKING.
Those tails selected the cutoff and activity features, so they are not an
independent test. The report is `reference_corrected_v2_validation.json` in the
source session. `.build/three_phase_latch_fix_measured.json` records the replay.

Limits remain material: an offline comparison withholding the entire later
EMPTY and SITTING capture blocks from training still failed their static
classification. The corrected candidate recognized 4/57 later EMPTY and 0/47
later SITTING windows in that restrictive experiment, while recognizing 27/27
walking windows from a separate earlier capture. These later static captures
are included in the ready model's fitting prefixes, but the experiment shows
that future static-class generalization is not established. See
`.build/three_phase_heldout_comparison.json`. No claim that all live predictions
are fixed or that live accuracy is 100% follows from the state-machine repair.

Thirty-four tests pass, including regression against the actual reported live
stream, bounded exit, no midstream STARTING, exactly three fresh phases, saved
default reuse without serial collection, source integrity and real-archive
round trips. CSI parsing, feature extraction, `old.py`, and firmware are
preserved. No live capture was started while the user was away.

The six-phase and earlier status entries below are historical.

### Binary-reference rebuild: new normal collection path

At the user's explicit request, the default command now rebuilds the three-class
pipeline around `old.py`'s binary calibration design. Run:

```powershell
python iota_csi_4class_har.py --port COM20
```

The six phases run automatically with 12-second preparation countdowns and no
Enter/ready prompts: EMPTY still (30s), EMPTY with normal operator movement
(30s), SITTING (35s), WALKING (45s), SITTING again after walking (25s), EMPTY
after occupancy (30s). Total collection/preparation is about 4.5 minutes. The
operator stays at the laptop; the participant follows the instructions between
the fixed boards. Each capture is stored as its own labelled NPZ, preventing
windows from crossing phase boundaries or timestamp resets.

Two StandardScaler + PCA + Logistic Regression(C=0.5) classifiers use the
unchanged CSI features. The first learns EMPTY/OCCUPIED from all real blocks.
The second learns SITTING/WALKING only from occupied blocks. Three probability
columns are composed as P(EMPTY), P(OCCUPIED)*P(SITTING|OCCUPIED), and
P(OCCUPIED)*P(WALKING|OCCUPIED). Live classification smooths the presence and
conditional activity probabilities separately, preserving presence while the
activity changes. Presence uses the binary reference's entry threshold
max(0.70, fitted threshold), exit threshold min(0.30, max(0.10, fitted
threshold/2)), four entry confirmations and five exit confirmations. Occupied
activity transitions use three confirmations. Startup waits for evidence.

Every capture block uses a purged 65/35 temporal split independently. The mask
is learned only from EMPTY fitting prefixes. The binary threshold is selected
on calibration tails, so their printed scores are labelled threshold-selection
results, not independent live accuracy. Reports include per-block/per-class
counts, three-class confusion matrix, classification report, mean class
probabilities and a separate display/hysteresis check on each block's tail.
The fitted models are retained unchanged for live testing.

New sessions are stored in `recordings/reference_3class_<UTC>/`. The printed
`--session` path reloads the exact six blocks after checking their hashes and
model/feature signature. Legacy `--session` and `--evaluate` archives retain
their old behavior; they do not acquire the missing reference capture phases.
Default live logs and the simple one-line display remain enabled.

Thirty software tests pass, including real-archive collection/save/reload,
purged boundaries, source integrity, probability composition and hysteresis
transitions through all three classes. CSI parsing, feature extraction,
`old.py`, and both ESP32 firmware files are preserved. The complete six-phase
protocol has not yet been collected and measured live; no accuracy improvement
or 100% accuracy claim is made from these software tests. The failures below
describe the earlier flat three-class and two-block models.

### Latest result: two-block calibration also failed live

The subsequent user run showed SITTING for every post-startup display. The
user reports it did so for other activities too. There are no labelled live
inputs for that run, so a per-class live score cannot be reconstructed. The
earlier 27/27 SITTING check did not establish three-class reliability; this
session must not be described as a working fix.

An offline audit held out each of six complete real recording blocks, keeping
all overlapping windows from each held-out block out of training. Carrier masks
were learned only on the five training blocks. Nine combinations compared the
original amplitude features, relative profile plus motion, or motion alone,
with LR + PCA, LR without PCA, or an RBF SVM. Original LR + PCA had mean class
recalls EMPTY 68.7%, SITTING 46.5%, WALKING 87.3%. Every candidate had 0% SITTING
recall on the first held-out 2026-11-24 block. An additional three candidates
used an eight-second EMPTY reference, with EMPTY scoring starting after ten
seconds to prevent overlapping reference/scoring windows; these also failed
SITTING completely on that block. No candidate was deployed. These are model
comparison results, not an unbiased final live test or proof that all possible
models must fail. The physical cause of the signal variation is unresolved.

Detailed results: `.build/three_class_block_audit.json` and
`.build/three_class_reference_audit.json`. The code's actual class order remains
EMPTY=0, SITTING=1, WALKING=2; firmware and CSI parsing were preserved.

The concrete software change is automatic actual-input/probability logging to
`recordings/live_<UTC>.jsonl` in normal runs. It preserves each feature vector,
raw and displayed probabilities, timestamps, window/smoothing settings, packet
count and RSSI statistics. `ground_truth` is explicitly null: model predictions
are never converted into activity labels. The normal one-line output is kept.
All 24 software tests passed, including replaying real timestamped CSI packets
and reproducing logged probabilities from logged inputs. These tests do not
establish activity recognition accuracy. Recognition accuracy is still unfixed;
no further guided captures were requested.

### Live follow-up: SITTING failure reproduced; two-block session saved

The fresh three-class calibration `har_3class_20261124_135031_981278_UTC.npz`
had 2,983 EMPTY, 3,468 SITTING and 4,475 WALKING packets and a 100% within-block
holdout. A subsequent prompted 15-second SITTING recording was predicted EMPTY
in all 27 raw windows (mean EMPTY probability 0.9952). A fresh EMPTY check was
27/27 EMPTY. This confirmed a classifier failure before display smoothing.

Those two labelled diagnostic captures and a new 15-second WALKING capture
formed a second training block. Both real blocks were fitted with the same
original amplitude/scaler/PCA/LR algorithm. No samples were fabricated or
relabeled, and no firmware or serial parsing changes were made. The session is
`recordings/blocks_3class_repair_20261124_135820_093771_UTC/`.

A separate 15-second SITTING test was then 27/27 correct raw windows, with
25 SITTING displays after two startup windows. Test packets are only in
`round_3.npz` and are never fitted. For comparison, the original model scored
25/27 on this exact later test, despite failing the earlier seated capture
0/27. The evidence therefore shows variability across captures; it does not
establish a general 0-to-100% performance improvement.

The user objected to further readiness questions. EMPTY and WALKING have not
been independently rechecked with the two-block model. The validation round
remains incomplete; no complete accuracy report or guarantee is claimed.
`--session` can reuse this partially checked calibration and explicitly prints
each completed or pending class check. It verifies the training hashes and
feature/model configuration and only fits `round_1.npz` and `round_2.npz`.
Use:

```powershell
python iota_csi_4class_har.py --session recordings\blocks_3class_repair_20261124_135820_093771_UTC --port COM20
```

This starts the usual live display without fresh calibration prompts. The
strict block-validation CLI still requires a complete independent report.
The 23 pipeline tests passed after adding saved-session support.

### Three-class implementation and historical check

`iota_csi_4class_har.py` keeps its filename and original amplitude features,
StandardScaler, PCA (up to 15 components), and Logistic Regression (C=0.5).
Normal collection now records EMPTY for 30 seconds, SITTING for 35 seconds,
and WALKING for 45 seconds, then trains and starts the familiar one-line live
output. Run `python iota_csi_4class_har.py --port COM20` and follow the prompts.
The operator stays at the laptop; the separate participant uses the sensing
region between the boards. The chair stays in place throughout.

The model's class IDs and probability columns are now EMPTY=0, SITTING=1,
WALKING=2. Legacy four-class archives are accepted by selecting these three
labelled activities and excluding every STANDING packet. No standing sample
is relabelled. New recordings use `har_3class_...npz`; normal evaluation writes
`.3class.baseline.json` without replacing old four-class reports. The guided
check and repeated-block collector use the same three classes. Window duration,
stride, smoothing, serial parser and firmware remain unchanged.

Historical measurement, with no test samples fitted: train on
`har_20261115_080952_349448_UTC.npz`, test the three selected activities in
`validation_20261115_092859_702412_UTC.npz`. Raw correct windows: EMPTY 29/37,
SITTING 37/37, WALKING 27/37; overall 93/111 (83.8%). The calibration holdout
was 98.1%, which must not be presented as live accuracy. The independent test
still has EMPTY/SITTING confusion and missed WALKING windows. Overlapping
windows are correlated, and no current live accuracy has been measured.
Detailed historical results are in
`.build/three_class_check_20261124_134225_565997/heldout.validation.json`.
All 21 pipeline tests passed, including legacy packet preservation, class
mapping and equivalence to the original training algorithm on the same three
selected classes. Prior source files are backed up under
`.build/before_three_class_20261124_191030/`.

The sections below describe the earlier four-class investigation.

## Earlier four-class status: the saved model failed the two-person live test

The user clarified that the **operator**, not the activity participant, sits
behind RX. The separate participant performs the activity. That is a valid
two-person arrangement. The earlier interpretation that the participant was
necessarily sitting outside the sensing region was not established and is
withdrawn; records must not be rejected solely because the operator sits there.

`two_person_test.jsonl` contains 93 predictions over 46.7 seconds: 92 raw EMPTY,
one raw SITTING, and no raw STANDING or WALKING. Smoothing displayed EMPTY for
all 91 post-startup predictions. Every window had at least 164 packets. Thus
the model failed to respond appropriately to the reported activity changes;
this was not merely absent CSI or a smoothing-only failure. The shorter-than-
planned capture has no exact phase markers, so a valid per-class confusion
matrix cannot be reconstructed from that run.

Do not treat the earlier 98.6% calibration score as current live accuracy or
recommend this saved model as a verified four-class solution. No new classifier
switch or confidence-threshold adjustment has been made from this failure.

`guided_har_check.py` now provides an explicit validation protocol: the operator
presses Enter once the separate participant is ready for each named activity;
five seconds settle time are excluded; then 20 seconds of actual CSI are saved
and scored by the same saved model. Each phase has a recorded label and timing.
The test data are not used for fitting. Completion produces both raw labelled
packets and a validation report. This collects diagnostic evidence; it is not
an accuracy fix or a claim that recognition is already reliable.

```powershell
python guided_har_check.py --recording recordings\har_20261115_080952_349448_UTC.npz --port COM20
```

Seventeen tests pass, including actual-record phase scoring without changing
model coefficients. The rest of this document records the earlier experiments
and their limitations; their recommendations must be read with this status.

## Earlier region clarification (role interpretation subsequently corrected)

During the later checks, sitting behind RX was initially interpreted as the
participant's position. The user subsequently clarified it was the operator's
position, so that interpretation does not establish a label error. EMPTY means no
participant **between TX and RX**; a laptop operator seated behind RX is allowed
during EMPTY. Calling that same outside-region posture SITTING conflicts with
the intended target label. CSI can respond to people outside the region too;
the distinction here is the task definition, not a hard radio boundary.

The recent SITTING checks must not be declared invalid simply from the
operator's location. Earlier calibration and live participant positions have
not been independently verified. All recordings are preserved without relabelling.

The small EMPTY/SITTING feature-correction experiment was rejected after a
prospective standing check failed. Its optional code was removed and its data
moved to `.build/rejected_empty_sitting_correction_20261115.npz`; it is not part
of normal training or inference. Original LR/PCA features and predictions are
unchanged. The remaining changes are clearer region instructions, a flushed
and sustained serial-startup check, and a visible WAITING FOR CSI message on
signal loss. TX's power bank was confirmed to have switched off during one
check; that check produced no predictions and was not counted as a pass.

For a fresh, correctly defined session, put the chair between the boards and
leave it there throughout EMPTY/SITTING/STANDING/WALKING. Start:

```powershell
python iota_csi_4class_har.py --port COM20
```

Follow the location-specific prompts and test the same locations afterward.
Do not reuse an older calibration after changing the sensing region. No claim
of repaired four-class live accuracy is made until that session is checked.

## Current status after the live regression

The earlier recommendation to make LR/no-PCA the default is **withdrawn**.
Your subsequent run tried all four activities but produced no raw STANDING
predictions. The short standing-only checks were insufficient evidence for
changing the default, and the experimental calibration reduced base fitting
from 175 to 105 windows on the saved recording.

Normal operation now restores **original amplitude features -> StandardScaler
-> PCA -> Logistic Regression(C=0.5)** and the original purged 70/30 training
allocation, without the extra probability-calibration split. The carrier mask
is learned from the EMPTY fitting prefix, excluding validation. A regression
test confirms identical validation probabilities and predictions to the original
source on the real saved four-class recording. That reproduction is not a new
live-accuracy claim.

Comparisons below are retained as a historical experiment. They now require
`--compare-models`; normal startup does not run the 17 experimental candidates.
Normal live output is one activity/score line per prediction. Detailed tables,
raw probabilities and counters are available through `--diagnostic`.

For current manual testing, reconnect RX by USB, power TX from the bank and run:

```powershell
python iota_csi_4class_har.py
```

This automatically selects an unambiguous receiver USB port, collects fresh
EMPTY/SITTING/STANDING/WALKING recordings, trains the restored baseline, and
starts live recognition. Follow the prompts, then hold each activity for
10-15 seconds during live testing. Firmware and the serial parser are unchanged.

To reuse older calibration with the restored baseline:

```powershell
python iota_csi_4class_har.py --evaluate recordings\har_20261114_measured.npz --live
```

Old calibration is not guaranteed to transfer to changed positions or conditions.
Seventeen tests pass, including default-mode routing and the original-baseline
probability regression. An earlier hardware smoke check could not open a
receiver because no USB serial devices were present; no new live improvement
has been asserted from the offline tests.

## Baseline diagnosis

The original classifier was StandardScaler -> PCA (up to 15 components) ->
LogisticRegression(C=0.5, class_weight="balanced"). It was not an SVM.
The class order is correct: **0 EMPTY, 1 SITTING, 2 STANDING, 3 WALKING**.
There was no missing STANDING label or demonstrated class-index mapping bug.

With 53 active carriers, the existing feature vector has **227 values**:
four per-carrier blocks (median log-amplitude, relative profile, temporal
standard deviation, mean absolute packet difference), plus 15 global statistics.
FFT/AGC gain means and standard deviations are four constant columns with this
firmware, which supplies unavailable-gain zeros. They do not distinguish classes.

Code issues addressed:

- The old carrier mask used all EMPTY packets, including its validation period.
  Masks are now learned from the fitting prefix only.
- PCA preserves variance, which does not guarantee class separation. Both PCA
  and no-PCA are now evaluated rather than assuming either is superior.
- The display previously hid raw decisions and showed a candidate's confidence
  beside a possibly different confirmed state. It now distinguishes raw,
  smoothed, candidate and displayed labels, and associates displayed confidence
  with the displayed class.
- Component-wise probability medians are normalized before display. A zero-mass
  median has a mean-probability fallback, without inventing a class prediction.
- Partial startup windows and large arrival gaps are excluded consistently.
  Smoothing resets after a serial gap. The serial parser itself is unchanged.

Before this work there were no saved four-class recordings, so an initial
classification baseline could not be computed. The earlier 98.7 packets/s
hardware check was acquisition evidence, not classification accuracy.

## Real recordings collected during this work

You explicitly confirmed each activity before collection. After you reported a
disturbance, the earlier EMPTY recording was excluded and collection restarted.
Only the restarted set below was used for model fitting and selection:

| Activity | Actual packets | Valid 2s windows | Base-model fit | Probability calibration | Validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| EMPTY | 3004 | 57 | 20 | 7 | 14 |
| SITTING | 3448 | 67 | 25 | 9 | 17 |
| STANDING | 3493 | 67 | 25 | 9 | 17 |
| WALKING | 4483 | 87 | 35 | 13 | 23 |

All four phases had zero rejected CSI records. There were 16 purged windows
per class across the two temporal boundaries. No labelled samples were generated,
duplicated into another class, or inferred from model predictions.

Actual recording: [recordings/har_20261114_measured.npz](recordings/har_20261114_measured.npz).
It stores original parsed amplitudes, arrival timestamps and metadata without
pickle. Normal collection now saves a recording automatically after each class;
an incomplete recording cannot silently train a four-class model.

## Measured original-code baseline

The original source was preserved at
`.build/before_classification_changes/iota_csi_4class_har.py` and run on the new
labelled recording before the candidate comparison. Its original split yielded
35/42/42/56 training windows and 14/17/17/23 validation windows, respectively.

**Accuracy: 98.59%; macro F1: 0.9873.** Recall was EMPTY 100%, SITTING 100%,
STANDING 100%, WALKING 95.65%. One WALKING window was classified as STANDING.
Thus the reported live problems did not reproduce in this calibration holdout.

This reproduces the old whole-EMPTY mask and uses more fitting windows than the
new fit/calibration comparison. Do not interpret differences against it as a
controlled algorithm-only improvement. The matched reference below uses the
same fitting and validation rows as the candidates.

Full baseline: [recordings/har_20261114_original_baseline.json](recordings/har_20261114_original_baseline.json).

## Matched comparison and selection

Every paired candidate uses identical base-fit, calibration and validation rows.
The original 70/30 chronological split and four-window purge on each side are
retained. Within the training prefix, a second purged chronological split
reserves probability calibration. Explicit timestamp assertions prevent packet
intervals from crossing the split boundaries. Windows can overlap *within* a
partition; no random splitting is used.

Scalers and PCA are fitted only on base-fit rows. Sigmoid probability calibration
uses the later calibration rows, for **both** paired LR and RBF SVM models.
The SVM's built-in probability CV is not enabled. This uses the documented
[CalibratedClassifierCV explicit-split API](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).
The native-probability LR/PCA reference is also reported separately.

RBF SVM uses C=1 and gamma="scale", with balanced class weights. No large
hyperparameter search was added. Selection ranks worst-class recall first,
then macro F1, then balanced accuracy. Exact ties retain earlier candidates.
The validated estimator is kept without refitting on calibration/validation.

Example paired results, with EMPTY mask and baseline features:

| Classifier | PCA | Validation accuracy | Worst-class recall |
| --- | --- | ---: | ---: |
| LR, chronological calibration | 15 | 92.96% | 78.26% |
| LR, chronological calibration | None | 92.96% | 78.26% |
| RBF SVM, chronological calibration | 15 | 94.37% | 82.61% |
| RBF SVM, chronological calibration | None | 95.77% | 86.96% |

The unconstrained calibration-holdout winner was **training-union mask + temporal
features + RBF SVM + PCA**: accuracy 98.59%, macro F1 0.9873, worst recall 95.65%.
Its confusion matrix matched the original-code baseline on this recording.
It did not establish a higher overall accuracy than the original pipeline.

### Temporal features and carrier audit

Eight optional features summarize common-level-removed amplitude spread/speed,
lag correlations near 0.10/0.24s, and relative spectral power in 0.5-2/2-8Hz bands.
They resample actual arrivals at 50Hz for analysis; they are not simulated CSI.
The original amplitude/profile features remain intact. Baseline feature values
were checked numerically against the old source on real captured packets.

The EMPTY mask retained 53 of 62 exported bins. Exported bin **58** was weak in
EMPTY but consistently active in fitting SITTING/STANDING/WALKING packets. The
training-union alternative retained 54 bins. It was evaluated, not forced.

Feature dimensions are 227/235 for EMPTY mask baseline/temporal, and 231/239 for
training-union mask baseline/temporal. The candidate table demonstrates that
more features or carriers did not improve every model. For example, with the
EMPTY mask, extra temporal features raised the calibrated LR WALKING recall
from 78.26% to 86.96% on this holdout, while the other three recalls stayed 100%.
For the default LR profile, the EMPTY mask ties the expanded mask and is retained.

All candidate reports, confusion matrices, per-class metrics, validation
probabilities and actual split start times are saved in
[recordings/har_20261114_measured.comparison.json](recordings/har_20261114_measured.comparison.json).
The unconstrained run is preserved in
[recordings/har_20261114_automatic_comparison.json](recordings/har_20261114_automatic_comparison.json).

## Live checks: the important limitation of the holdout score

You then confirmed STANDING for two separate short live checks:

| Model | Raw predictions | Smoothed predictions | Displayed predictions |
| --- | --- | --- | --- |
| Holdout-winning SVM/PCA | WALKING 26 | WALKING 26 | STARTING 2, WALKING 24 |
| LR without PCA | STANDING 23, EMPTY 3 | STANDING 26 | STARTING 2, STANDING 24 |

Both used the original **five-window median and three confirmations**.
The SVM failure happened before smoothing. In the LR check, smoothing removed
three brief EMPTY wins and STANDING was displayed after confirmation.
No transitions or predictions were hardcoded to STANDING.

An additional independent 15-second STANDING capture (1488 packets, 27 usable
windows) was also evaluated without adding it to training/selection. The chosen
SVM labelled only 11/27 windows STANDING; calibrated no-PCA LR candidates labelled
27/27 STANDING. Native SVM decision labels agreed with its calibrated labels,
so probability calibration was not the cause. RSSI stayed similar to the original
standing phase (-58.65 versus -58.26 dBm mean); this was not a missing-CSI problem.
The physical source of the remaining feature/generalization mismatch is not proven.

**The SVM was not a proven live improvement despite its strong holdout score.**
At that point, the experimental CLI defaults were set to **LR and no PCA**;
that recommendation was later withdrawn as described above. All models are still
compared; the unconstrained winner is always reported. Among eligible LR/no-PCA
candidates, validation selects EMPTY-mask temporal features: **95.77% accuracy,
macro F1 0.9615, recalls 100/100/100/86.96%**. This trades some calibration-holdout
WALKING recall for the better observed standing behavior.

The default is a conservative, setup-specific choice after exploratory follow-up
checks, not a statistically established all-class optimum. The two live checks
were sequential and short; their overlapping windows are not independent trials.
There is no demonstrated overall four-class accuracy gain. SITTING/EMPTY errors
were not reproduced in this new validation recording. Repeated labelled blocks,
varying natural positions, and a fresh all-class session are needed to assess
generalization after this model choice. Do not tune on the same holdout and call
it an independent final test.

Live summaries: [recordings/har_20261114_live_standing_summary.json](recordings/har_20261114_live_standing_summary.json).
Follow-up audit: [recordings/har_20261114_standing_followup_audit.json](recordings/har_20261114_standing_followup_audit.json).
Actual detailed logs are `.build/har_standing_live.jsonl`,
`.build/har_standing_lr_live.jsonl` and `.build/har_standing_followup.npz`.

## Run the updated complete script

Reuse the saved real training recording with the restored original baseline:

```powershell
python iota_csi_4class_har.py --evaluate recordings\har_20261114_measured.npz --live --port COM20
```

For fresh collection, comparison and live testing:

```powershell
python iota_csi_4class_har.py --port COM20 --baud 921600
```

Offline, unconstrained selection for inspection (does not open the serial port):

```powershell
python iota_csi_4class_har.py --evaluate recordings\har_20261114_measured.npz --compare-models --classifier auto --pca auto
```

With `--compare-models`, `--classifier lr|svm|auto` and `--pca on|off|auto` constrain the selected model,
while every candidate is still measured. The report names both selected and
unconstrained winning candidates. Evaluating again refreshes the `.comparison.json`
file; the recorded packets are not modified.

Use `--smooth-count 1 --confirm-windows 1` to inspect unsmoothed decisions.
`--live-seconds 15` bounds a live check; otherwise Ctrl+C stops it. `--live-log`
accepts a new JSONL path and logs raw/smoothed/displayed labels, probabilities,
feature values and carrier indices. `--collect-only` saves real labelled packets
without training; `--no-live` exits after comparison.

Run one serial reader at a time. Keep `csi_serial.py` beside the updated file.
No ESP32 firmware changes were made. `parse_csi_line` was verified unchanged by
AST comparison, and both firmware SHA-256 hashes match their original values.
Seventeen tests pass (`python -m unittest -v test_har_pipeline`), including an
end-to-end comparison on the actual four-class recording. Test probability
fixtures exercise state logic only; no fake CSI or training samples are used.
