"""Collect two real training rounds and score a third round without fitting it.

The normal HAR script and its classifier are unchanged. This protocol separates
training and validation by physical collection blocks, not overlapping windows.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import guided_har_check as check
import iota_csi_4class_har as har


ROUND_ORDERS = [
    ["EMPTY", "SITTING", "WALKING"],
    ["WALKING", "SITTING", "EMPTY"],
    ["SITTING", "EMPTY", "WALKING"],
]
INSTRUCTIONS = {
    "EMPTY": "Participant leaves the sensing region. Operator remains seated; leave the chair fixed.",
    "SITTING": "Participant sits naturally on the fixed chair between the boards.",
    "WALKING": "Participant walks naturally within the sensing region throughout capture.",
}


def profile_signature():
    source = "\n".join(inspect.getsource(function) for function in
                       (har.extract_features, har.determine_active_subcarriers,
                        har.prepare_windows, har.make_pipeline))
    source += repr((har.WINDOW_SECONDS, har.STRIDE_SECONDS, har.MIN_PACKETS, har.CLASS_NAMES))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def fit_training_blocks(blocks):
    """Accept training blocks only. No validation-block argument is accepted."""
    if len(blocks) != 2:
        raise ValueError("Exactly two complete training blocks are required")
    for block in blocks:
        if any(not block.get(name) for name in har.CLASS_NAMES):
            raise ValueError("A training block is incomplete")
    empty = [record for block in blocks for record in block["EMPTY"]]
    active = har.determine_active_subcarriers(empty)
    features, labels = [], []
    counts = Counter({name: 0 for name in har.CLASS_NAMES})
    for block in blocks:
        for class_id, name in enumerate(har.CLASS_NAMES):
            groups, _, _ = har.prepare_windows(block[name], len(active))
            if len(groups) < 12:
                raise ValueError(f"Too few usable training windows in {name}")
            for group in groups:
                vector = har.extract_features(group, active, "baseline")
                if vector is None:
                    raise ValueError(f"Invalid training features in {name}")
                features.append(vector)
                labels.append(class_id)
                counts[name] += 1
    X = np.stack(features)
    model = har.make_pipeline("LR", True, len(X), X.shape[1])
    model.fit(X, np.asarray(labels))
    print("Model: original amplitude features + StandardScaler + PCA + Logistic Regression(C=0.5).")
    print("Training windows from rounds 1 and 2 only:", dict(counts))
    return model, active, {"class_names": har.CLASS_NAMES, "windows_by_class": dict(counts),
                           "total_windows": len(X), "feature_dimensions": X.shape[1],
                           "active_carriers": np.flatnonzero(active).tolist(),
                           "feature_model_signature": profile_signature(),
                           "fitted_rounds": [1, 2], "validation_round_used_in_fit": False}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def capture_round(ser, path, round_number, seconds, model=None, active=None):
    role = "VALIDATION ONLY" if round_number == 3 else "TRAINING"
    print(f"\nROUND {round_number}/3 — {role}")
    if round_number == 3:
        print("The model is frozen. None of this round's samples will be used for fitting.")
    actual, diagnostics, scores = {}, {}, {}
    saved = False
    for name in ROUND_ORDERS[round_number - 1]:
        attempts = 0
        while True:
            print(f"\nROUND {round_number}, ACTIVITY: {name}")
            print(INSTRUCTIONS[name])
            answer = input("Press Enter when the participant is ready, or type q to stop: ").strip().lower()
            if answer == "q":
                raise KeyboardInterrupt
            har.countdown(5, "Settle into position. Capture starts after the countdown.")
            phase_diagnostics = {}
            records = har.collect_packets(ser, seconds, name, phase_diagnostics)
            attempts += 1
            if records:
                length = Counter(len(r["amp"]) for r in records).most_common(1)[0][0]
                groups, _, _ = har.prepare_windows(records, length)
            else:
                groups = []
            if len(groups) < 12:
                failed = path.with_name(f"round_{round_number}_{name}_attempt_{attempts}_insufficient.npz")
                har.save_recording({name: records}, failed, phase_diagnostics)
                print("Insufficient usable CSI for this phase. Check TX/bank power; this phase will retry.")
                continue
            actual[name] = records
            diagnostics.update(phase_diagnostics)
            diagnostics["protocol"] = {"round": round_number, "role": role, "seconds_per_phase": seconds,
                                       "activity_order": ROUND_ORDERS[round_number - 1],
                                       "label_source": "operator confirms separate participant ready"}
            har.save_recording(actual, path, diagnostics, overwrite=saved)
            saved = True
            if model is not None:
                score = check.score_phase(records, model, active, har.CLASS_NAMES.index(name))
                scores[name] = score
                print(f"Expected {name}: {score['correct_raw_windows']}/{score['windows']} raw windows matched.")
                print("Actual predictions:", score["raw_counts"])
            break
    return actual, scores


def final_report(scores, training_info, paths):
    truth, prediction = [], []
    for class_id, name in enumerate(har.CLASS_NAMES):
        raw = scores[name]["raw_predictions"]
        truth.extend([class_id] * len(raw))
        prediction.extend(raw)
    report = classification_report(truth, prediction, labels=np.arange(len(har.CLASS_NAMES)), target_names=har.CLASS_NAMES,
                                   zero_division=0, output_dict=True)
    matrix = confusion_matrix(truth, prediction, labels=np.arange(len(har.CLASS_NAMES))).tolist()
    return {"complete": True, "class_names": har.CLASS_NAMES, "training": training_info,
            "training_recordings": [{"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                    for path in paths],
            "validation_round": 3, "validation_round_used_in_fit": False,
            "phases": scores, "classification_report": report, "confusion_matrix": matrix,
            "note": "Last-round prompted validation in this setup; overlapping windows are not independent trials. "
                    "This is not proof of accuracy in another session or position."}


def show_report(report):
    print("\nHELD-OUT ROUND 3 RESULTS — no round-3 samples were fitted")
    for name in har.CLASS_NAMES:
        row = report["classification_report"][name]
        print(f"{name:9}: recall={row['recall']:.1%}, F1={row['f1-score']:.3f}, windows={row['support']:g}")
    print("Confusion matrix: rows=prompted activity, columns=prediction;", har.CLASS_NAMES)
    print(np.asarray(report["confusion_matrix"]))
    print("Validation accuracy:", f"{report['classification_report']['accuracy']:.1%}")
    if any(report["classification_report"][name]["recall"] == 0 for name in har.CLASS_NAMES):
        print("At least one class was never recognised correctly. Do not treat this as a working three-class model.")
    print("Inspect these results before live use; no automatic accuracy guarantee or model replacement.")


def load_saved_session(folder, allow_partial=False):
    """Rebuild from unchanged training blocks, keeping all test packets out."""
    folder = Path(folder)
    report_path = folder / "validation_report.json"
    if not report_path.exists() and allow_partial:
        progress = json.loads((folder / "validation_progress.json").read_text(encoding="utf-8"))
        training = json.loads((folder / "training_info.json").read_text(encoding="utf-8"))
        report = {"complete": False, "class_names": training["class_names"], "training": training,
                  "validation_round_used_in_fit": False, "phases": progress["scores"],
                  "training_recordings": [{"path": name, "sha256": progress["training_hashes"][name]}
                                          for name in ("round_1.npz", "round_2.npz")]}
    else:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    if ((not report.get("complete") and not allow_partial)
            or report.get("validation_round_used_in_fit") is not False):
        raise ValueError("This session has no complete independent validation report")
    paths = [folder / "round_1.npz", folder / "round_2.npz"]
    if (report.get("class_names") != har.CLASS_NAMES or len(report.get("training_recordings", [])) != 2
            or report.get("training", {}).get("feature_model_signature") != profile_signature()):
        raise ValueError("Model/features or session format changed since validation; evaluate again before live use")
    for path, entry in zip(paths, report["training_recordings"]):
        if path.name != entry["path"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("A training recording changed after validation; refusing to reuse stale results")
    model, active, _ = fit_training_blocks([har.load_recording(path)[0] for path in paths])
    return model, active, report


def load_validated_session(folder):
    """The block-validation CLI requires a completed test round."""
    return load_saved_session(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--output", type=Path, help="New directory for a new three-round session")
    parser.add_argument("--session", type=Path, help="Load an already completed block session; do not collect again")
    parser.add_argument("--live", action="store_true", help="With --session, test the frozen round-1/2 model live")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 10 <= args.seconds <= 120:
        parser.error("--seconds must be between 10 and 120")
    if args.live and not args.session:
        parser.error("Complete and inspect a block session before using --session ... --live")
    if args.session and args.output:
        parser.error("--session and --output cannot be combined")
    ser = None
    try:
        if args.session:
            model, active, report = load_validated_session(args.session)
            show_report(report)
            if args.live:
                ser = har.open_csi_serial(args.port, args.baud, har.parse_csi_line)
                har.live_detect(ser, model, active, diagnostic=args.diagnostic)
            return 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
        folder = args.output or Path("recordings") / ("blocks_" + stamp)
        if folder.exists():
            parser.error("Output directory already exists; choose a new directory")
        folder.mkdir(parents=True)
        print("Operator: remain seated at the laptop as usual.")
        print("Participant: use the same marked positions between the boards; chair and boards stay fixed.")
        print("Two training rounds, then a separate validation round. Activity order changes between rounds.")
        print(f"Each activity: Enter confirmation, 5 seconds to settle, {args.seconds:g} seconds of capture.")
        print("Keep TX/bank powered throughout. No prior session or normal model is overwritten.")
        ser = har.open_csi_serial(args.port, args.baud, har.parse_csi_line)
        blocks, paths = [], []
        for number in (1, 2):
            path = folder / f"round_{number}.npz"
            block, _ = capture_round(ser, path, number, args.seconds)
            blocks.append(block)
            paths.append(path)
        model, active, information = fit_training_blocks(blocks)
        _, scores = capture_round(ser, folder / "round_3.npz", 3, args.seconds, model, active)
        report = final_report(scores, information, paths)
        write_json(folder / "validation_report.json", report)
        show_report(report)
        print("\nSession saved:", folder)
        print("Report:", folder / "validation_report.json")
        print("No classifier has been promoted to the normal script. Share this report for review.")
        return 0
    except (har.CsiConnectionError, RuntimeError, ValueError, OSError, EOFError) as exc:
        print("Session incomplete:", exc)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Completed captures are preserved; no model replacement was made.")
        return 1
    finally:
        if ser is not None:
            ser.close()


if __name__ == "__main__":
    raise SystemExit(main())
