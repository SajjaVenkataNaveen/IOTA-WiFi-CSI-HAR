# Repeated-block calibration

Run:

```powershell
python calibrate_har_blocks.py --port COM20
```

This takes roughly 4–5 minutes of capture/countdown time, plus any pauses at
the prompts. The laptop operator stays in the usual seated position. The other
participant performs the activities between the fixed boards. Keep the chair
fixed, use the same marked participant locations and keep TX/bank powered.

Every activity waits for **Enter** when the participant is ready, allows five
seconds to settle and captures 15 seconds of actual CSI. Type `q` at a prompt
or press Ctrl+C to stop; completed captures remain saved.

| Round | Purpose | Activity order |
| --- | --- | --- |
| 1 | Training | EMPTY, SITTING, STANDING, WALKING |
| 2 | Training | WALKING, STANDING, SITTING, EMPTY |
| 3 | Validation only | STANDING, EMPTY, WALKING, SITTING |

The changed physical collection order is deliberate. Windows are **not randomly
split**. Carrier selection, scaler, PCA and Logistic Regression are fitted only
on rounds 1 and 2. Every window remains inside one activity capture. Round 3
has no packets or windows in fitting. No samples or predictions are fabricated.

The algorithm is the original amplitude-feature / StandardScaler / PCA15 /
LogisticRegression(C=0.5, balanced weights) pipeline. No SVM or new representation
is selected by this script. Training on two physical repetitions is the data
change being tested; success is not assumed.

Each new session is stored in `recordings/blocks_<UTC timestamp>/`:

- `round_1.npz` and `round_2.npz`: actual labelled training packets.
- `round_3.npz`: actual labelled validation packets, excluded from fitting.
- `validation_report.json`: per-class results, confusion matrix, training-file
  hashes and the feature/model signature.

The program stops after displaying the validation results. A high score is only
evidence for that held-out repetition in this setup. Its overlapping windows
are not independent trials, and it does not establish different-day accuracy.
No existing recording or default HAR model is overwritten or automatically
replaced. If a class has zero recall, the program explicitly reports it.

After reviewing a **completed** report, the frozen round-1/2 model can be
reconstructed without collecting again:

```powershell
python calibrate_har_blocks.py --session recordings\blocks_YOUR_SESSION --live --port COM20
```

Use the actual session path printed by the program. Round 3 is not added to
training during live reconstruction. Changed training files or feature/model
code invalidate the saved report, rather than silently reusing its score.
