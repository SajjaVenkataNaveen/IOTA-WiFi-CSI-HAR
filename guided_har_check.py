"""Validate a frozen saved HAR calibration on explicitly prompted activities.

The laptop operator confirms each phase after the other participant is ready.
New samples are saved for diagnosis and are never used to update the model.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import iota_csi_4class_har as har


def score_phase(records, model, active, expected_id):
    groups, starts, rejected = har.prepare_windows(records, len(active))
    if not groups:
        raise RuntimeError("No usable full CSI windows. Check TX power/link before testing classification.")
    vectors = [har.extract_features(group, active, "baseline") for group in groups]
    if any(vector is None for vector in vectors):
        raise RuntimeError("Invalid features in a captured window; classification was not scored.")
    X = np.stack(vectors)
    probabilities = har.ordered_probabilities(model, X)
    raw = np.argmax(probabilities, axis=1)
    smoother = har.PredictionSmoother()
    displayed = [smoother.update(p)[2] for p in probabilities]
    return {
        "expected_activity": har.CLASS_NAMES[expected_id],
        "label_source": "operator confirmed participant ready for prompted activity",
        "packets": len(records), "windows": len(groups), "rejected_windows": rejected,
        "window_starts": starts.tolist(), "raw_predictions": raw.tolist(),
        "raw_counts": {name: int(np.sum(raw == k)) for k, name in enumerate(har.CLASS_NAMES)},
        "displayed_counts": dict(Counter("STARTING" if k is None else har.CLASS_NAMES[k] for k in displayed)),
        "correct_raw_windows": int(np.sum(raw == expected_id)),
        "probabilities": probabilities.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="Saved calibration to validate unchanged")
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--output", type=Path, help="New NPZ for actual validation packets")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 10 <= args.seconds <= 120:
        parser.error("--seconds must be between 10 and 120")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    output = args.output or Path("recordings") / ("validation_" + stamp + ".npz")
    report_path = output.with_suffix(".validation.json")
    if output.exists() or report_path.exists():
        parser.error("Output already exists; choose a new name")
    collected, _ = har.load_recording(args.recording)
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Checking saved calibration:", args.recording)
    print("No new test samples will be fitted to this model.")
    # Preserve the normal baseline fit; keep its training tables out of the UI.
    fitting_output = io.StringIO()
    with redirect_stdout(fitting_output):
        model, active, _ = har.train_baseline(collected, output.with_suffix(".training_reference.json"))
    print("Operator: remain seated at the laptop in your usual position.")
    print("Participant: follow the prompts BETWEEN the two boards. Keep the chair fixed.")
    print("Each phase waits for Enter, then allows 5 seconds to settle before capture.")
    instructions = {
        "EMPTY": "Participant leaves the region. Operator stays seated; chair stays in place.",
        "SITTING": "Participant sits on the fixed chair between the boards.",
        "WALKING": "Participant walks naturally within the region throughout capture.",
    }
    actual, diagnostics, results = {}, {}, {}
    saved = False
    ser = None
    try:
        ser = har.open_csi_serial(args.port, args.baud, har.parse_csi_line)
        for class_id, name in enumerate(har.CLASS_NAMES):
            print(f"\nPHASE {class_id + 1}/{len(har.CLASS_NAMES)}: {name}")
            print(instructions[name])
            answer = input("Press Enter when the participant is ready, or type q to stop: ").strip().lower()
            if answer == "q":
                print("Stopped. Completed phases are saved; no complete result is claimed.")
                return 1
            har.countdown(5, f"Prepare for {name}; no samples are used during this countdown.")
            records = har.collect_packets(ser, args.seconds, name, diagnostics)
            actual[name] = records
            diagnostics["protocol"] = {"purpose": "independent prompted validation, not model fitting",
                                       "source_recording": str(args.recording)}
            har.save_recording(actual, output, diagnostics, overwrite=saved)
            saved = True
            result = score_phase(records, model, active, class_id)
            results[name] = result
            print(f"Expected {name}: {result['correct_raw_windows']}/{result['windows']} raw windows matched.")
            print("Actual raw predictions:", result["raw_counts"])
            report = {"complete": len(results) == len(har.CLASS_NAMES), "class_names": har.CLASS_NAMES,
                      "model_source": str(args.recording),
                      "model_source_sha256": hashlib.sha256(args.recording.read_bytes()).hexdigest(),
                      "model_updated_with_test_data": False,
                      "active_carriers": np.flatnonzero(active).tolist(), "phases": results,
                      "note": "Phase labels are operator-confirmed instructions; overlapping windows are not independent trials."}
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        truth, predicted = [], []
        for class_id, name in enumerate(har.CLASS_NAMES):
            predictions = results[name]["raw_predictions"]
            truth.extend([class_id] * len(predictions))
            predicted.extend(predictions)
        print("\nCURRENT GUIDED CHECK — not the saved calibration score")
        print(classification_report(truth, predicted, labels=np.arange(len(har.CLASS_NAMES)), target_names=har.CLASS_NAMES,
                                    zero_division=0))
        matrix = confusion_matrix(truth, predicted, labels=np.arange(len(har.CLASS_NAMES))).tolist()
        print("Confusion matrix: rows=prompted activity, columns=prediction;", har.CLASS_NAMES)
        print(np.asarray(matrix))
        report["confusion_matrix"] = matrix
        report["classification_report"] = classification_report(
            truth, predicted, labels=np.arange(len(har.CLASS_NAMES)), target_names=har.CLASS_NAMES, output_dict=True, zero_division=0)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Actual labelled packets:", output)
        print("Measured report:", report_path)
        return 0
    except (har.CsiConnectionError, RuntimeError, OSError, EOFError) as exc:
        print("Check incomplete:", exc)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Saved completed phases are preserved; no model changes were made.")
        return 1
    finally:
        if ser is not None:
            ser.close()


if __name__ == "__main__":
    raise SystemExit(main())
