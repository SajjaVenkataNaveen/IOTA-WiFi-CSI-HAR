import argparse
import ast
import hashlib
import inspect
import io
import json
import math
import time
from collections import Counter, deque
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import serial
from csi_serial import CsiConnectionError, open_csi_serial

from sklearn.decomposition import PCA
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# ESP32-C6 WI-FI CSI: 3-CLASS HUMAN ACTIVITY RECOGNITION
# Classes: EMPTY, SITTING, WALKING (filename retained for existing commands)
#
# Workflow:
#   1. Collect EMPTY BEFORE, SITTING, WALKING, EMPTY AFTER
#   2. Fit one StandardScaler -> PCA -> three-class Logistic Regression
#   3. Display smoothed EMPTY, SITTING or WALKING model scores
#
# Recommended team roles:
#   Member 1 performs the activity during each collection phase.
#   Member 2 operates the laptop and monitors the collection.
# ============================================================

WINDOW_SECONDS = 2.0
STRIDE_SECONDS = 0.5
MIN_PACKETS = 80

# Adjust collection durations if needed.
CALIBRATION_SECONDS = {
    "EMPTY": 30,
    "SITTING": 35,
    "WALKING": 45,
}

TRANSITION_SECONDS = 10
MIN_PACKETS_PER_CLASS = 700
MIN_CALIBRATION_RECALL = 0.80

CLASS_NAMES = ["EMPTY", "SITTING", "WALKING"]
LEGACY_CLASS_NAMES = ["EMPTY", "SITTING", "STANDING", "WALKING"]

# Temporal smoothing for live predictions.
SMOOTH_COUNT = 5
CONFIRM_WINDOWS = 3

# Options used only by the opt-in experimental comparison mode.
# Normal operation restores the original LR + PCA baseline.
DEFAULT_CLASSIFIER = "lr"
DEFAULT_PCA = "off"


# ============================================================
# CSI PARSING (same receiver CSV format as the previous code)
# ============================================================

def parse_csi_line(line):
    if not line.startswith("CSI_DATA"):
        return None

    parts = line.split(",", 14)
    if len(parts) != 15:
        return None

    try:
        rssi = float(parts[3])
        fft_gain = float(parts[6])
        agc_gain = float(parts[7])

        text = parts[14].strip()
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
            text = text[1:-1]

        raw = ast.literal_eval(text)
        raw = np.asarray(raw, dtype=np.float32).reshape(-1)

        if len(raw) < 4 or len(raw) % 2 != 0:
            return None

        i = raw[0::2]
        q = raw[1::2]
        amplitude = np.sqrt(i * i + q * q)

        if not np.all(np.isfinite(amplitude)):
            return None

        return {
            "amp": amplitude.astype(np.float32),
            "rssi": rssi,
            "fft_gain": fft_gain,
            "agc_gain": agc_gain,
        }
    except Exception:
        return None


# ============================================================
# USER PROMPTS / COUNTDOWN
# ============================================================

def countdown(seconds, message):
    print("\n" + message)
    for remaining in range(seconds, 0, -1):
        print(f"\rStarting in {remaining:2d}s...", end="", flush=True)
        time.sleep(1)
    print("\n")


def collect_packets(ser, seconds, phase_name, diagnostics=None):
    ser.reset_input_buffer()
    records = []
    start = time.monotonic()
    counts = Counter()

    print(f"Collecting {phase_name} for {seconds} seconds...")

    while time.monotonic() - start < seconds:
        raw_bytes = ser.readline()
        if not raw_bytes:
            continue

        counts["serial_lines"] += 1

        line = raw_bytes.decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is None:
            counts["rejected_csi" if line.startswith("CSI_DATA") else "other_lines"] += 1
            continue

        now = time.monotonic()
        records.append({
            "time": now - start,
            "amp": parsed["amp"],
            "rssi": parsed["rssi"],
            "fft_gain": parsed["fft_gain"],
            "agc_gain": parsed["agc_gain"],
        })

        if len(records) % 500 == 0:
            print(f"  {len(records)} valid packets")

    if records:
        length_counts = Counter(len(row["amp"]) for row in records)
        expected_length, _ = length_counts.most_common(1)[0]
        wrong_length = sum(count for length, count in length_counts.items()
                           if length != expected_length)
        if wrong_length:
            records = [row for row in records if len(row["amp"]) == expected_length]
            counts["wrong_length_csi"] = wrong_length
            counts["rejected_csi"] += wrong_length
            print(f"  rejected {wrong_length} CSI packet(s) with a truncated/inconsistent vector")

    print(f"{phase_name}: {len(records)} valid packets")
    counts["valid_packets"] = len(records)
    counts["elapsed_seconds"] = time.monotonic() - start
    print(f"  serial lines={counts['serial_lines']} rejected CSI={counts['rejected_csi']} "
          f"other lines={counts['other_lines']}")
    if diagnostics is not None:
        diagnostics[phase_name] = dict(counts)
    return records


# ============================================================
# ACTIVE SUBCARRIERS
# ============================================================

def determine_active_subcarriers(empty_records):
    if not empty_records:
        raise RuntimeError("No EMPTY CSI records were collected.")

    lengths = [len(r["amp"]) for r in empty_records]
    common_length = max(set(lengths), key=lengths.count)
    usable = [r for r in empty_records if len(r["amp"]) == common_length]

    matrix = np.stack([r["amp"] for r in usable])
    median_amp = np.median(matrix, axis=0)
    nonzero_fraction = np.mean(matrix > 0.5, axis=0)

    active = (median_amp > 1.0) & (nonzero_fraction > 0.90)
    count = int(np.sum(active))

    print(f"\nActive CSI carriers: {count}/{matrix.shape[1]}")
    if count < 40:
        raise RuntimeError(
            "Too few active CSI carriers. Check CSI output and ESP32 connection."
        )
    return active


# ============================================================
# FEATURE EXTRACTION (retained from the previous implementation)
# ============================================================

def extract_features(records, active, feature_set="baseline"):
    if len(records) < MIN_PACKETS:
        return None

    try:
        # Ignore packets with a different CSI vector length.
        expected = len(active)
        matching = [r for r in records if len(r["amp"]) == expected]
        if len(matching) < MIN_PACKETS:
            return None

        amp = np.stack([r["amp"] for r in matching])[:, active]

        rssi = np.asarray([r["rssi"] for r in matching], dtype=np.float32)
        agc = np.asarray([r["agc_gain"] for r in matching], dtype=np.float32)
        fft = np.asarray([r["fft_gain"] for r in matching], dtype=np.float32)

        db = 20.0 * np.log10(amp + 1e-3)

        profile = np.median(db, axis=0)
        relative_profile = profile - np.median(profile)
        temporal_std = np.std(db, axis=0)
        temporal_diff = np.mean(np.abs(np.diff(db, axis=0)), axis=0)

        globals_ = np.array([
            np.mean(profile), np.median(profile), np.std(profile),
            np.mean(temporal_std), np.median(temporal_std),
            np.percentile(temporal_std, 90),
            np.mean(temporal_diff), np.median(temporal_diff),
            np.percentile(temporal_diff, 90),
            np.mean(rssi), np.std(rssi),
            np.mean(agc), np.std(agc),
            np.mean(fft), np.std(fft),
        ], dtype=np.float32)

        features = np.concatenate([
            profile,
            relative_profile,
            temporal_std,
            temporal_diff,
            globals_,
        ]).astype(np.float32)

        if feature_set == "temporal":
            features = np.concatenate([features, temporal_features(matching, db)])
        elif feature_set != "baseline":
            raise ValueError(f"Unknown feature set: {feature_set}")

        if not np.all(np.isfinite(features)):
            return None
        return features
    except (ValueError, IndexError):
        return None


# ============================================================
# BUILD WINDOWS
# ============================================================

def temporal_features(records, db):
    """Eight experimental motion features; no phase or fabricated CSI values.

    Interpolation regularizes the actual arrivals for spectral/lag statistics.
    Common per-packet level is removed only for these additional features.
    """
    times = np.asarray([r["time"] for r in records], dtype=float)
    times -= times[0]
    unique = np.r_[True, np.diff(times) > 0]
    times, db = times[unique], db[unique]
    if len(times) < 2 or times[-1] < 1.5 or np.max(np.diff(times)) > 0.25:
        raise ValueError("Insufficient temporal coverage for motion features")
    grid = np.arange(100, dtype=float) / 50.0
    sampled = np.column_stack([np.interp(grid, times, db[:, k]) for k in range(db.shape[1])])
    relative = sampled - np.median(sampled, axis=1, keepdims=True)
    centered = relative - relative.mean(axis=0, keepdims=True)
    spread = relative.std(axis=0)
    speed = np.sqrt(np.mean((np.diff(relative, axis=0) * 50.0) ** 2, axis=0))
    autocorrelations = []
    for lag in (5, 12):  # About 0.10 and 0.24 seconds.
        a, b = centered[:-lag], centered[lag:]
        denominator = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
        correlation = np.divide(np.sum(a * b, axis=0), denominator,
                                out=np.zeros_like(denominator), where=denominator > 1e-9)
        autocorrelations.append(float(np.median(correlation)))
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(100)[:, None], axis=0)) ** 2
    frequency = np.fft.rfftfreq(100, d=1 / 50.0)
    total = spectrum[frequency > 0].sum(axis=0)
    ratios = []
    for low, high in ((0.5, 2.0), (2.0, 8.0)):
        power = spectrum[(frequency >= low) & (frequency < high)].sum(axis=0)
        ratios.append(float(np.median(np.divide(power, total, out=np.zeros_like(total),
                                               where=total > 1e-9))))
    return np.asarray([np.median(spread), np.percentile(spread, 90),
                       np.median(speed), np.percentile(speed, 90),
                       *autocorrelations, *ratios], dtype=np.float32)


def prepare_windows(records, expected_length, enforce_coverage=True):
    """One common set of timestamped windows for every candidate."""
    matching = [r for r in records if len(r["amp"]) == expected_length]
    groups, starts = [], []
    rejected = Counter()
    end_time = records[-1]["time"] if records else 0
    timestamps = np.asarray([r["time"] for r in matching])
    for start in np.arange(0, max(0, end_time - WINDOW_SECONDS) + 1e-9, STRIDE_SECONDS):
        if start + WINDOW_SECONDS > end_time:
            break
        left, right = np.searchsorted(timestamps, [start, start + WINDOW_SECONDS])
        group = matching[left:right]
        if len(group) < MIN_PACKETS:
            rejected["too_few_packets"] += 1
            continue
        t = timestamps[left:right]
        if enforce_coverage and (t[-1] - t[0] < 1.5 or np.max(np.diff(t)) > 0.25):
            rejected["arrival_gaps_or_burst"] += 1
            continue
        groups.append(group)
        starts.append(float(start))
    return groups, np.asarray(starts), dict(rejected)


def split_plan(starts):
    """Keep the original 70/30 split with four purged windows per side.

    Within the training prefix, use the same purged chronological split to
    reserve probability calibration. No overlapping packet windows cross splits.
    """
    train, validation = temporal_split(np.arange(len(starts)))
    fit_local, calibration_local = temporal_split(np.arange(len(train)))
    plan = {"fit": train[fit_local], "calibration": train[calibration_local],
            "validation": validation}
    if min(map(len, plan.values())) < 3:
        raise RuntimeError("Too few windows per split. Collect longer recordings (60s per class suggested).")
    for earlier, later in (("fit", "calibration"), ("calibration", "validation")):
        if starts[plan[earlier][-1]] + WINDOW_SECONDS > starts[plan[later][0]]:
            raise RuntimeError("Overlapping windows cross temporal splits.")
    return plan


def training_masks(collected, starts, plans, expected_length):
    """Fit carrier selection on base-model fitting packets only."""
    training = {}
    masks = {}
    for name in CLASS_NAMES:
        cutoff = starts[name][plans[name]["fit"][-1]] + WINDOW_SECONDS
        training[name] = [r for r in collected[name]
                          if r["time"] < cutoff and len(r["amp"]) == expected_length]
        matrix = np.stack([r["amp"] for r in training[name]])
        masks[name] = (np.median(matrix, axis=0) > 1.0) & (np.mean(matrix > 0.5, axis=0) > 0.90)
    empty_mask = determine_active_subcarriers(training["EMPTY"])
    union = np.logical_or.reduce(list(masks.values()))
    print("Carrier audit uses fitting packets only; calibration/validation are excluded.")
    print("EMPTY retained bins:", np.flatnonzero(empty_mask).tolist())
    print("EMPTY discarded bins:", np.flatnonzero(~empty_mask).tolist())
    for name in CLASS_NAMES:
        restored = np.flatnonzero(masks[name] & ~empty_mask).tolist()
        print(f"  {name}: {len(training[name])} fitting packets; stable bins excluded by EMPTY: {restored}")
    choices = {"empty": empty_mask}
    if not np.array_equal(empty_mask, union):
        choices["train_union"] = union
    else:
        print("Training-union mask equals EMPTY mask; duplicate comparison omitted.")
    return choices

def build_windows(records, active, *, return_starts=False, enforce_coverage=False):
    if not records:
        empty = np.empty((0, 0), dtype=np.float32)
        return (empty, np.empty(0)) if return_starts else empty

    final_time = records[-1]["time"]
    features = []
    starts = []
    start = 0.0

    while start + WINDOW_SECONDS <= final_time:
        end = start + WINDOW_SECONDS
        window = [r for r in records if start <= r["time"] < end]
        if enforce_coverage:
            window = [r for r in window if len(r["amp"]) == len(active)]
            times = np.asarray([r["time"] for r in window])
            if (len(times) < MIN_PACKETS or times[-1] - times[0] < 1.5
                    or np.max(np.diff(times)) > 0.25):
                start += STRIDE_SECONDS
                continue

        feature = extract_features(window, active)
        if feature is not None:
            features.append(feature)
            starts.append(start)

        start += STRIDE_SECONDS

    matrix = np.asarray(features, dtype=np.float32) if features else np.empty((0, 0), dtype=np.float32)
    return (matrix, np.asarray(starts)) if return_starts else matrix


# ============================================================
# TEMPORAL SPLIT: TRAIN EARLIER WINDOWS, VALIDATE LATER WINDOWS
# ============================================================

def temporal_split(X, train_fraction=0.70, purge=4):
    n = len(X)
    if n < 12:
        raise RuntimeError(
            f"Only {n} windows available for a class. "
            "Collect more data for each activity."
        )

    cut = int(n * train_fraction)
    train_end = max(1, cut - purge)
    val_start = min(n - 1, cut + purge)

    if train_end < 2 or val_start >= n:
        raise RuntimeError("Not enough windows for a safe temporal split.")

    return X[:train_end], X[val_start:]


# ============================================================
# MULTICLASS MODEL TRAINING + VALIDATION
# ============================================================

def ordered_probabilities(model, features):
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != set(range(len(CLASS_NAMES))):
        raise RuntimeError(f"Expected class IDs {list(range(len(CLASS_NAMES)))}, got {classes.tolist()}")
    order = [int(np.flatnonzero(classes == class_id)[0]) for class_id in range(len(CLASS_NAMES))]
    probabilities = np.asarray(model.predict_proba(features), dtype=float)[:, order]
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise RuntimeError("Invalid model probabilities")
    total = probabilities.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise RuntimeError("Model returned zero probability mass")
    return probabilities / total


def make_pipeline(classifier, use_pca, n_fit, dimensions):
    steps = [("scaler", StandardScaler())]
    if use_pca:
        components = min(15, n_fit - 2, dimensions)
        if components < 2:
            raise RuntimeError("Too few fitting windows for PCA")
        steps.append(("pca", PCA(n_components=components, svd_solver="full", random_state=42)))
    estimator = (LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000, random_state=42)
                 if classifier == "LR" else SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def validation_result(name, model, X, y):
    probabilities = ordered_probabilities(model, X)
    predicted = np.argmax(probabilities, axis=1)
    report = classification_report(y, predicted, labels=np.arange(len(CLASS_NAMES)), target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    recalls = [report[label]["recall"] for label in CLASS_NAMES]
    return {
        "name": name, "accuracy": float(accuracy_score(y, predicted)),
        "worst_recall": min(recalls), "macro_f1": report["macro avg"]["f1-score"],
        "balanced_accuracy": float(np.mean(recalls)), "classification_report": report,
        "confusion_matrix": confusion_matrix(y, predicted, labels=np.arange(len(CLASS_NAMES))).tolist(),
        "mean_probabilities_by_true_class": {
            label: probabilities[y == k].mean(axis=0).tolist() for k, label in enumerate(CLASS_NAMES)
        },
        "true_labels": y.tolist(), "predicted_labels": predicted.tolist(),
        "probabilities": probabilities.tolist(),
    }


def show_result(result):
    print(f"\n{result['name']}: validation accuracy={result['accuracy']:.3f}, "
          f"macro F1={result['macro_f1']:.3f}, worst recall={result['worst_recall']:.3f}")
    print("Class           precision  recall     F1  support")
    for label in CLASS_NAMES:
        row = result["classification_report"][label]
        print(f"{label:10}      {row['precision']:.3f}   {row['recall']:.3f}   "
              f"{row['f1-score']:.3f}  {row['support']:g}")
    print("Confusion matrix: rows=true, columns=predicted; order:", CLASS_NAMES)
    print(np.asarray(result["confusion_matrix"]))
    print("Mean predicted probabilities by TRUE class; same column order:")
    for label, probabilities in result["mean_probabilities_by_true_class"].items():
        print(f"  {label:10}: " + " ".join(f"{p:.3f}" for p in probabilities))


def train_baseline(collected, report_path, diagnostic=False):
    """Original amplitude -> scaler -> PCA15 -> LR, without extra calibration.

    Restore the original training-window allocation. The sole mask correction
    is learning it from the EMPTY training prefix, rather than its holdout.
    """
    missing = [name for name in CLASS_NAMES if name not in collected or not collected[name]]
    if missing:
        raise ValueError("Missing real activity recordings: " + ", ".join(missing))
    expected = Counter(len(r["amp"]) for r in collected["EMPTY"]).most_common(1)[0][0]
    groups, starts, splits = {}, {}, {}
    for name in CLASS_NAMES:
        groups[name], starts[name], _ = prepare_windows(collected[name], expected, enforce_coverage=False)
        splits[name] = temporal_split(np.arange(len(groups[name])))
    empty_fit, _ = splits["EMPTY"]
    cutoff = starts["EMPTY"][empty_fit[-1]] + WINDOW_SECONDS
    mask_records = [r for r in collected["EMPTY"] if r["time"] < cutoff and len(r["amp"]) == expected]
    active = determine_active_subcarriers(mask_records)
    fit_parts, val_parts, fit_labels, val_labels = [], [], [], []
    counts = {}
    for class_id, name in enumerate(CLASS_NAMES):
        vectors = [extract_features(group, active, "baseline") for group in groups[name]]
        if any(vector is None for vector in vectors):
            raise RuntimeError(f"Invalid baseline features in {name}; inspect the recording")
        X = np.stack(vectors)
        fit, validation = splits[name]
        fit_parts.append(X[fit])
        val_parts.append(X[validation])
        fit_labels.extend([class_id] * len(fit))
        val_labels.extend([class_id] * len(validation))
        counts[name] = {"raw_packets": len(collected[name]), "windows": len(groups[name]),
                        "train": len(fit), "validation": len(validation)}
        print(f"  {name:8}: {len(collected[name])} packets | {len(fit)} train / {len(validation)} validation windows")
    X_fit, X_val = np.vstack(fit_parts), np.vstack(val_parts)
    model = make_pipeline("LR", True, len(X_fit), X_fit.shape[1])
    model.fit(X_fit, np.asarray(fit_labels))
    result = validation_result("Original LR + PCA baseline", model, X_val, np.asarray(val_labels))
    result.update({"class_names": CLASS_NAMES, "counts": counts, "feature_set": "baseline", "dimensions": X_fit.shape[1],
                   "carrier_indices": np.flatnonzero(active).tolist(),
                   "profile": "original_lr_pca", "total_training_windows": len(X_fit),
                   "mask_fit": "EMPTY training prefix",
                   "warning": "Calibration holdout score is not live accuracy."})
    Path(report_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Model: original amplitude features + StandardScaler + PCA + Logistic Regression.")
    print(f"Saved-data validation: {result['accuracy']:.1%}; this is not live accuracy.")
    if diagnostic:
        show_result(result)
        print("Baseline report:", report_path)
    return model, active, "baseline"


def compare_models(collected, report_path, return_candidates=False,
                classifier_choice=DEFAULT_CLASSIFIER, pca_choice=DEFAULT_PCA):
    """Matched temporal comparisons. Validation selects; it is not a fresh test."""
    missing = [name for name in CLASS_NAMES if name not in collected or not collected[name]]
    if missing:
        raise ValueError("Real labelled recordings required for all three classes; missing: " + ", ".join(missing))
    expected_length = Counter(len(r["amp"]) for r in collected["EMPTY"]).most_common(1)[0][0]
    groups, starts, plans, counts = {}, {}, {}, {}
    print("\nClass order:", dict(enumerate(CLASS_NAMES)))
    for label in CLASS_NAMES:
        groups[label], starts[label], rejected = prepare_windows(collected[label], expected_length)
        plans[label] = split_plan(starts[label])
        counts[label] = {"raw_valid_packets": len(collected[label]), "valid_windows": len(groups[label]),
                         **{part: len(indices) for part, indices in plans[label].items()},
                         "rejected_windows": rejected,
                         "length_mismatches": sum(len(r["amp"]) != expected_length for r in collected[label])}
        counts[label]["training_pool"] = counts[label]["fit"] + counts[label]["calibration"]
        counts[label]["purged_windows"] = len(groups[label]) - sum(len(x) for x in plans[label].values())
        print(f"{label:10}: {counts[label]}")
    masks = training_masks(collected, starts, plans, expected_length)
    all_results, candidates = [], []
    split_rows = {key: [] for key in ("fit", "calibration", "validation")}
    labels, offset = [], 0
    for class_id, label in enumerate(CLASS_NAMES):
        labels.extend([class_id] * len(groups[label]))
        for key in split_rows:
            split_rows[key].extend((plans[label][key] + offset).tolist())
        offset += len(groups[label])
    y = np.asarray(labels)
    fit, calibration, validation = (np.asarray(split_rows[key]) for key in split_rows)
    pool = np.r_[fit, calibration]
    cv = [(np.arange(len(fit)), np.arange(len(fit), len(pool)))]
    print("\nEvery paired candidate uses identical fit, calibration and validation rows.")
    print("Reference: native LR probabilities. Paired candidates: chronological sigmoid calibration for BOTH LR/SVM.")
    for policy, active in masks.items():
        for feature_set in ("baseline", "temporal"):
            features = [extract_features(group, active, feature_set)
                        for label in CLASS_NAMES for group in groups[label]]
            if any(feature is None for feature in features):
                raise RuntimeError("A feature variant rejected a common window; refusing unmatched comparisons")
            X = np.stack(features)
            expected = 4 * int(active.sum()) + 15 + (8 if feature_set == "temporal" else 0)
            if X.shape[1] != expected or not np.isfinite(X).all():
                raise RuntimeError("Unexpected feature dimensions or nonfinite values")
            print(f"\n{policy}/{feature_set}: {active.sum()} carriers, {X.shape[1]} features; "
                  f"{np.sum(X[fit].std(axis=0) < 1e-9)} constant fitting columns")
            variants = [(classifier, pca) for classifier in ("LR", "RBF-SVM") for pca in (True, False)]
            if policy == "empty" and feature_set == "baseline":
                baseline = make_pipeline("LR", True, len(fit), X.shape[1]).fit(X[fit], y[fit])
                result = validation_result("REFERENCE empty/baseline/LR/PCA15/native-probabilities", baseline,
                                           X[validation], y[validation])
                result.update({"carrier_policy": policy, "feature_set": feature_set, "dimensions": X.shape[1],
                               "classifier": "LR", "pca": True, "calibrated": False})
                all_results.append(result)
                candidates.append((result, baseline, active, feature_set))
                show_result(result)
            for classifier, pca in variants:
                pipeline = make_pipeline(classifier, pca, len(fit), X.shape[1])
                model = CalibratedClassifierCV(pipeline, method="sigmoid", cv=cv, ensemble=True)
                model.fit(X[pool], y[pool])
                name = f"{policy}/{feature_set}/{classifier}/{'PCA15' if pca else 'no-PCA'}/temporal-calibration"
                result = validation_result(name, model, X[validation], y[validation])
                result.update({"carrier_policy": policy, "feature_set": feature_set, "dimensions": X.shape[1],
                               "classifier": classifier, "pca": pca, "calibrated": True})
                all_results.append(result)
                candidates.append((result, model, active, feature_set))
                recalls = [result["classification_report"][k]["recall"] for k in CLASS_NAMES]
                f1 = [result["classification_report"][k]["f1-score"] for k in CLASS_NAMES]
                print(f"{name}\n  worst recall={result['worst_recall']:.3f} macroF1={result['macro_f1']:.3f} "
                      f"recall={np.round(recalls, 3).tolist()} F1={np.round(f1, 3).tolist()}")
    def selection_key(candidate):
        return (candidate[0]["worst_recall"], candidate[0]["macro_f1"], candidate[0]["balanced_accuracy"])
    automatic = max(candidates, key=selection_key)
    eligible = [candidate for candidate in candidates
                if (classifier_choice == "auto" or candidate[0]["classifier"] == {"lr": "LR", "svm": "RBF-SVM"}.get(classifier_choice))
                and (pca_choice == "auto" or candidate[0]["pca"] == (pca_choice == "on"))]
    if not eligible:
        raise ValueError("No candidate matches classifier/PCA constraints")
    selected = max(eligible, key=selection_key)
    result, model, active, feature_set = selected
    show_result(result)
    print("Selection: highest worst-class recall, then macro F1, then balanced accuracy; exact ties keep earlier/simpler candidates.")
    if classifier_choice != "auto" or pca_choice != "auto":
        print(f"Selection constraints: classifier={classifier_choice}, PCA={pca_choice}. "
              f"Unconstrained validation winner: {automatic[0]['name']}")
    print("Selection-validation scores are optimistic after model choice. Test a separate session for generalization.")
    print("The selected model is kept as validated; no refitting on calibration/validation data.")
    report = {"class_names": CLASS_NAMES, "counts": counts, "window_seconds": WINDOW_SECONDS,
              "stride_seconds": STRIDE_SECONDS, "splits": {
                  label: {key: starts[label][indices].tolist() for key, indices in plans[label].items()}
                  for label in CLASS_NAMES},
              "masks": {policy: np.flatnonzero(mask).tolist() for policy, mask in masks.items()},
              "results": all_results, "selected": result["name"],
              "automatic_winner": automatic[0]["name"],
              "selection_constraints": {"classifier": classifier_choice, "pca": pca_choice},
              "selection_uses_validation": True}
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Comparison report:", report_path)
    if return_candidates:
        return model, active, feature_set, candidates
    return model, active, feature_set


# ============================================================
# LIVE MULTICLASS ACTIVITY RECOGNITION
# ============================================================

class PredictionSmoother:
    def __init__(self, smooth_count=SMOOTH_COUNT, confirmations=CONFIRM_WINDOWS):
        if smooth_count < 1 or confirmations < 1:
            raise ValueError("Smoothing and confirmation counts must be positive")
        self.history = deque(maxlen=smooth_count)
        self.confirmations = confirmations
        self.state = None
        self.candidate = None
        self.count = 0

    def update(self, probabilities):
        self.history.append(np.asarray(probabilities, dtype=float))
        smoothed = np.median(np.stack(self.history), axis=0)
        if smoothed.sum() <= 0:
            # A component-wise median of distinct one-hot vectors can be all zero.
            smoothed = np.mean(np.stack(self.history), axis=0)
        smoothed /= smoothed.sum()
        raw_id = int(np.argmax(probabilities))
        smooth_id = int(np.argmax(smoothed))
        self.count = self.count + 1 if smooth_id == self.candidate else 1
        self.candidate = smooth_id
        if self.count >= self.confirmations:
            self.state = smooth_id
        return raw_id, smooth_id, self.state, smoothed


def classify_live_window(model, smoother, feature):
    """Apply the model's strict or advisory input-support policy."""
    X = np.asarray(feature).reshape(1, -1)
    probabilities = ordered_probabilities(model, X)[0]
    distance, limit, supported = None, None, True
    if hasattr(model, "input_distances"):
        distance = float(model.input_distances(X)[0])
        limit = float(model.support_limit)
        supported = bool(np.isfinite(distance) and distance <= limit)
    rejected = not supported and getattr(model, "strict_input_check", True)
    if not rejected:
        raw_id, smooth_id, state, smoothed = smoother.update(probabilities)
        displayed = "STARTING" if state is None else CLASS_NAMES[state]
    else:
        raw_id = int(model.predict(X)[0])
        smooth_id, state, smoothed = None, None, None
        displayed = "UNCALIBRATED"
    return {"probabilities": probabilities, "raw_id": raw_id, "smooth_id": smooth_id,
            "state": state, "smoothed": smoothed, "displayed": displayed,
            "input_supported": supported, "input_rejected": rejected,
            "input_distance": distance, "input_limit": limit}


def live_detect(ser, model, active, feature_set="baseline", diagnostic=False,
                smooth_count=SMOOTH_COUNT, confirmations=CONFIRM_WINDOWS, log_path=None,
                max_seconds=None, online=None, multiclass_only=False,
                prediction_publisher=None):
    if multiclass_only:
        validate_model_input(model, active)
    print("\n" + "=" * 70)
    print("LIVE WI-FI CSI HUMAN ACTIVITY RECOGNITION")
    print("=" * 70)
    print("Classes: " + " | ".join(CLASS_NAMES))
    print("Test activities BETWEEN TX and RX, at the same positions used for calibration.")
    print("The operator may remain seated behind RX; activity labels refer to the separate participant.")
    print("Keep both ESP32-C6 boards fixed during testing.")
    print("score is a model probability, not measured accuracy.")
    if online:
        print("SUPERVISED ONLINE: E=EMPTY, S=SITTING, W=WALKING; labels do not force predictions.")
        print("F=freeze/resume learning, P=clear label, Q=stop. Press a label when the activity is established.")
        print("Allow 2 seconds after changing a label; mixed activity windows are not used for learning.")
        print("Input-distance checks are diagnostic during supervised online learning.")
    elif hasattr(model, "input_distances") and getattr(model, "strict_input_check", True):
        print("UNCALIBRATED means the input differs too much from saved calibration; no activity is inferred.")
    elif hasattr(model, "input_distances"):
        print("Input-distance checks are logged as diagnostics; activity predictions remain visible.")
    print("Press CTRL+C to stop.\n")

    ser.reset_input_buffer()
    buffer = deque()
    make_smoother = getattr(model, "make_smoother", PredictionSmoother)
    smoother = make_smoother(smooth_count, confirmations)
    counts = {key: Counter({label: 0 for label in CLASS_NAMES}) for key in ("raw", "smoothed", "displayed")}
    input_counts = Counter()
    prediction_number = 0
    last_prediction = time.monotonic()
    last_packet = last_prediction
    live_start = last_prediction
    waiting_for_csi = False
    if log_path:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "x", encoding="utf-8") if log_path else None
    if log_path:
        print("Saving actual live inputs and predictions:", log_path, flush=True)
    model_metadata = {"type": type(model).__name__,
                      "presence_threshold": getattr(model, "threshold", None),
                      "input_support_limit": getattr(model, "support_limit", None),
                      "activity_features": getattr(model, "activity_feature_set", None),
                      "supervised_online": online is not None,
                      "input_check_policy": "reject" if getattr(model, "strict_input_check", True) else "diagnostic",
                      "source_session": getattr(model, "source_session", None)}
    if diagnostic:
        print(f"Features={feature_set}; smoothing={smooth_count}; confirmations={confirmations}; "
              "probability column order=" + ",".join(CLASS_NAMES))

    def print_counts():
        print("Live prediction counts (inference windows, not labelled accuracy):")
        for key, counter in counts.items():
            print(f"  {key:9}: " + " ".join(f"{label}={counter[label]}" for label in CLASS_NAMES))
        print("  Input support:", dict(input_counts))

    try:
        while max_seconds is None or time.monotonic() - live_start < max_seconds:
            raw_bytes = ser.readline()
            now = time.monotonic()
            if online:
                online.poll_keys(now)
                if online.stop_requested:
                    break
            if now - last_packet > WINDOW_SECONDS and not waiting_for_csi:
                buffer.clear()
                smoother = make_smoother(smooth_count, confirmations)
                waiting_for_csi = True
                if online:
                    online.on_stream_gap(now)
                print("WAITING FOR CSI — check TX power and the power bank.", flush=True)
            if not raw_bytes:
                continue

            line = raw_bytes.decode("utf-8", errors="ignore").strip()
            parsed = parse_csi_line(line)
            if parsed is None:
                continue

            if waiting_for_csi:
                print("CSI resumed; collecting a full activity window.", flush=True)
                waiting_for_csi = False
            last_packet = now
            buffer.append({
                "time": now,
                "amp": parsed["amp"],
                "rssi": parsed["rssi"],
                "fft_gain": parsed["fft_gain"],
                "agc_gain": parsed["agc_gain"],
            })

            cutoff = now - WINDOW_SECONDS - 0.5
            while buffer and buffer[0]["time"] < cutoff:
                buffer.popleft()

            if now - last_prediction < STRIDE_SECONDS:
                continue

            if buffer[0]["time"] > now - WINDOW_SECONDS + 0.05:
                continue

            window_start = now - WINDOW_SECONDS
            current_records = [r for r in buffer if r["time"] >= window_start
                               and (not multiclass_only or r["time"] < now)]

            times = np.asarray([r["time"] for r in current_records])
            if len(times) < MIN_PACKETS or times[-1] - times[0] < 1.5 or np.max(np.diff(times)) > 0.25:
                continue
            feature = extract_features(current_records, active, feature_set)
            if feature is None:
                continue

            decision = classify_live_window(model, smoother, feature)
            probabilities = decision["probabilities"]
            raw_id, smooth_id, state, smoothed = (decision[key] for key in ("raw_id", "smooth_id", "state", "smoothed"))
            supported = decision["input_supported"]
            available = not decision["input_rejected"]
            current_state = decision["displayed"]
            input_counts["supported" if supported else "unsupported"] += 1
            if not available:
                smoother = make_smoother(smooth_count, confirmations)
            confidence = "--" if state is None else f"{smoothed[state]:.3f}"
            counts["raw"][CLASS_NAMES[raw_id]] += 1
            if available:
                counts["smoothed"][CLASS_NAMES[smooth_id]] += 1
            if state is not None:
                counts["displayed"][current_state] += 1

            prediction_number += 1
            probability_text = " | ".join(
                f"{name}:{smoothed[i]:.2f}"
                for i, name in enumerate(CLASS_NAMES)
            ) if available else ""
            ground_truth = online.label_for_window(window_start, now) if online else None
            online_version = online.version if online else None
            online_learning = online.learning if online else None
            label_text = ""
            if online:
                label_text = (" | label=" + (CLASS_NAMES[ground_truth] if ground_truth is not None else "--")
                              + f" learn={'ON' if online.learning else 'FROZEN'} updates={online.updates_this_run}")

            if not available:
                print(f"[{prediction_number:04d}] UNCALIBRATED  input distance={decision['input_distance']:.2f} "
                      f"> limit={decision['input_limit']:.2f}; activity unavailable", flush=True)
            elif multiclass_only:
                if state is not None:
                    print(f"PREDICTED ACTIVITY: {current_state} | model scores " +
                          " ".join(f"{label}: {smoothed[i]:.3f}" for i, label in enumerate(CLASS_NAMES)), flush=True)
                    if prediction_publisher is not None:
                        try:
                            prediction_publisher(
                                current_state,
                                float(smoothed[state]),
                                {label: float(smoothed[i]) for i, label in enumerate(CLASS_NAMES)},
                            )
                        except (OSError, RuntimeError, ValueError) as exc:
                            print(f"Dashboard publication warning: {exc}", flush=True)
                if diagnostic:
                    print("RAW MODEL SCORES: " + " ".join(
                        f"{label}: {probabilities[i]:.3f}" for i, label in enumerate(CLASS_NAMES)), flush=True)
            elif diagnostic:
                print(f"[{prediction_number:04d}] {current_state:<9} display_p={confidence} "
                      f"candidate={CLASS_NAMES[smooth_id]} confirm={min(smoother.count, confirmations)}/{confirmations} "
                      f"| smoothP {probability_text}{label_text}")
                raw_text = " | ".join(f"{label}:{probabilities[k]:.3f}" for k, label in enumerate(CLASS_NAMES))
                print(f"       raw={CLASS_NAMES[raw_id]} | rawP {raw_text} | "
                      f"smoothed={CLASS_NAMES[smooth_id]} displayed={current_state}")
                if hasattr(smoother, "presence_status"):
                    print("       " + smoother.presence_status())
            elif not multiclass_only:
                print(f"[{prediction_number:04d}] {current_state:<9} score={confidence}{label_text}", flush=True)
            if log_file:
                log_file.write(json.dumps({"time_monotonic": now,
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": now - live_start,
                    "window_seconds": WINDOW_SECONDS, "stride_seconds": STRIDE_SECONDS,
                    "smooth_count": smooth_count, "confirm_windows": confirmations,
                    "ground_truth": None if ground_truth is None else CLASS_NAMES[ground_truth],
                    "label_source": "operator_key" if ground_truth is not None else None,
                    "model_version": online_version, "online_learning": online_learning,
                    "raw": CLASS_NAMES[raw_id],
                    "model": model_metadata,
                    "input_supported": supported, "input_distance": decision["input_distance"],
                    "input_rejected": decision["input_rejected"],
                    "input_limit": decision["input_limit"],
                    "smoothed": CLASS_NAMES[smooth_id] if available else None, "displayed": current_state,
                    "probabilities": probabilities.tolist(), "smoothed_probabilities": smoothed.tolist() if available else None,
                    "class_names": CLASS_NAMES, "feature_set": feature_set,
                    "active_carriers": np.flatnonzero(active).tolist(),
                    "features": feature.tolist(), "packet_count": len(current_records),
                    "rssi_mean": float(np.mean([r['rssi'] for r in current_records])),
                    "rssi_std": float(np.std([r['rssi'] for r in current_records]))}) + "\n")
                log_file.flush()
            if diagnostic and prediction_number % 20 == 0:
                print_counts()

            last_prediction = now
            if online:
                online.observe_prediction(feature, window_start, now, decision)

    except KeyboardInterrupt:
        print("\nLive recognition stopped.")
    finally:
        if log_file:
            log_file.close()
        if diagnostic:
            print_counts()


# ============================================================
# MAIN
# ============================================================

def save_recording(collected, path, diagnostics, overwrite=False):
    """Persist real labelled packets without pickle or generated samples."""
    if set(collected) - set(CLASS_NAMES):
        raise ValueError("Only EMPTY, SITTING and WALKING can be saved in a three-class recording")
    arrays = {"metadata": np.asarray(json.dumps({"format_version": 1, "class_names": CLASS_NAMES,
                                               "diagnostics": diagnostics}))}
    for name, records in collected.items():
        lengths = np.asarray([len(r["amp"]) for r in records], dtype=np.int64)
        arrays[name + "_offsets"] = np.r_[0, np.cumsum(lengths)]
        arrays[name + "_amp"] = np.concatenate([r["amp"] for r in records]) if records else np.empty(0)
        for key in ("time", "rssi", "fft_gain", "agc_gain"):
            arrays[name + "_" + key] = np.asarray([r[key] for r in records], dtype=float)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as stream:
        np.savez_compressed(stream, **arrays)
    print("Saved actual labelled packets:", path)


def load_recording(path, require_all=True):
    """Read selected real classes; legacy STANDING packets are never relabelled."""
    collected = {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        source_classes = metadata.get("class_names")
        if metadata.get("format_version") != 1 or source_classes not in (CLASS_NAMES, LEGACY_CLASS_NAMES):
            raise ValueError("Unrecognized recording schema or class order")
        if source_classes == LEGACY_CLASS_NAMES:
            count = len(archive["STANDING_time"]) if "STANDING_time" in archive else 0
            print(f"Legacy four-class recording: excluding {count} STANDING packets; fitting only EMPTY, SITTING, WALKING.")
        for name in CLASS_NAMES:
            if name + "_time" not in archive:
                if require_all:
                    raise ValueError(f"Incomplete recording: {name} was not collected")
                continue
            values, offsets = archive[name + "_amp"], archive[name + "_offsets"]
            fields = {key: archive[name + "_" + key] for key in ("time", "rssi", "fft_gain", "agc_gain")}
            n = len(fields["time"])
            if (values.ndim != 1 or offsets.ndim != 1 or len(offsets) != n + 1
                    or not np.issubdtype(offsets.dtype, np.integer)
                    or offsets[0] != 0 or offsets[-1] != len(values) or np.any(np.diff(offsets) < 2)
                    or np.any(values < 0) or not np.isfinite(values).all()
                    or any(a.shape != (n,) or not np.isfinite(a).all() for a in fields.values())
                    or np.any(np.diff(fields["time"]) < 0) or np.any(fields["time"] < 0)):
                raise ValueError(f"Invalid packet arrays in {name}")
            collected[name] = [{**{key: float(a[k]) for key, a in fields.items()},
                                "amp": values[offsets[k]:offsets[k + 1]].astype(np.float32)} for k in range(n)]
    return collected, metadata.get("diagnostics", {})

# The normal three-class protocol follows the calibration design of old.py.
# Each block has its own packet timestamps and its own purged split.
REFERENCE_PHASES = [
    ("EMPTY", "EMPTY", 30,
     "Participant: wait at a fixed place OUTSIDE the sensing region; use this same waiting place whenever testing EMPTY.\n"
     "Operator: stay at the normal laptop position and use the keyboard/mouse naturally. Chair and boards stay fixed."),
    ("SITTING", "SITTING", 35,
     "Participant: sit naturally on the fixed chair BETWEEN TX and RX. Operator: remain at the laptop."),
    ("WALKING", "WALKING", 45,
     "Participant: walk naturally within the region BETWEEN the boards throughout capture."),
]
ACTIVE_REFERENCE_CONFIG = Path("active_har_session.json")


def remember_reference_session(folder):
    """Remember real captures so the normal command need not recollect them."""
    folder = Path(folder).resolve()
    try:
        stored = str(folder.relative_to(Path.cwd().resolve()))
    except ValueError:
        stored = str(folder)
    manifest = folder / "reference_session.json"
    value = {"format": "iota_active_three_class_v1", "session": stored,
             "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "model_signature": reference_signature()}
    ACTIVE_REFERENCE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_REFERENCE_CONFIG.write_text(json.dumps(value, indent=2), encoding="utf-8")


def remembered_reference_session():
    if not ACTIVE_REFERENCE_CONFIG.exists():
        return None
    value = json.loads(ACTIVE_REFERENCE_CONFIG.read_text(encoding="utf-8"))
    if value.get("format") != "iota_active_three_class_v1" or value.get("model_signature") != reference_signature():
        raise ValueError("Saved model configuration changed; select --session explicitly or use --calibrate")
    folder = Path(value["session"])
    if hashlib.sha256((folder / "reference_session.json").read_bytes()).hexdigest() != value.get("manifest_sha256"):
        raise ValueError("Saved capture manifest changed; select --session explicitly or use --calibrate")
    return folder


def activity_inputs(X, feature_set):
    """Use actual motion measurements for the conditional activity classifier."""
    X = np.asarray(X)
    if feature_set == "amplitude":
        return X
    if feature_set != "motion" or X.shape[1] <= 15 or (X.shape[1] - 15) % 4:
        raise ValueError("Invalid activity feature layout")
    k = (X.shape[1] - 15) // 4
    return np.column_stack([np.log1p(np.maximum(X[:, 2*k:4*k], 0)),
                            X[:, 4*k + np.asarray([3, 4, 5, 6, 7, 8, 10])]])


class ReferenceModel:
    """Binary presence LR followed by a separate seated/walking LR."""
    classes_ = np.arange(3)
    strict_input_check = False

    def __init__(self, presence, activity, threshold, activity_feature_set="amplitude"):
        self.presence = presence
        self.activity = activity
        self.threshold = float(threshold)
        self.enter_threshold = self.exit_threshold = self.threshold
        self.activity_feature_set = activity_feature_set
        self.n_features_in_ = presence.n_features_in_
        self.support_reference = None
        self.support_limit = None

    def input_distances(self, X):
        """Distance from real fitting inputs; not an activity probability."""
        if self.support_reference is None:
            raise RuntimeError("Input-support reference was not fitted")
        scaled = self.presence.named_steps["scaler"].transform(X)
        return np.array([np.sqrt(np.mean((self.support_reference - row) ** 2, axis=1)).min()
                         for row in scaled])

    def predict_proba(self, X):
        occupied = self.presence.predict_proba(X)[:, 1]
        activity = self.activity.predict_proba(activity_inputs(X, self.activity_feature_set))
        return np.column_stack([1 - occupied, occupied * activity[:, 0], occupied * activity[:, 1]])

    def predict(self, X):
        probabilities = self.predict_proba(X)
        occupied = probabilities[:, 1:].sum(axis=1) >= self.threshold
        return np.where(occupied, 1 + np.argmax(probabilities[:, 1:], axis=1), 0)

    def make_smoother(self, smooth_count=5, confirmations=3):
        return ReferenceSmoother(self.threshold, smooth_count, confirmations)


class ReferenceSmoother:
    """Confirm presence changes without an unbounded probability dead band."""
    def __init__(self, threshold, smooth_count=5, confirmations=3):
        if smooth_count < 1 or confirmations < 1:
            raise ValueError("Smoothing and confirmation counts must be positive")
        self.threshold = threshold
        self.enter_threshold = self.exit_threshold = threshold
        self.history = deque(maxlen=smooth_count)
        self.confirmations = confirmations
        self.state = None
        self.presence = None
        self.enter_count = self.exit_count = self.count = 0
        self.candidate = None
        self.occupied_probability = 0.0

    def update(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        self.history.append(p)
        history = np.stack(self.history)
        occupied_history = history[:, 1:].sum(axis=1)
        occupied = float(np.median(occupied_history))
        walking = float(np.median(np.divide(history[:, 2], occupied_history,
                         out=np.full(len(history), 0.5), where=occupied_history > 1e-12)))
        smoothed = np.array([1 - occupied, occupied * (1 - walking), occupied * walking])
        raw_id = 0 if p[1:].sum() < self.threshold else 1 + int(p[2] > p[1])
        activity_id = 1 + int(walking > 0.5)
        smooth_id = 0 if occupied < self.threshold else activity_id
        self.enter_count = self.enter_count + 1 if occupied >= self.enter_threshold else 0
        self.exit_count = self.exit_count + 1 if occupied < self.exit_threshold else 0
        if occupied >= self.threshold:
            self.count = self.count + 1 if activity_id == self.candidate else 1
            self.candidate = activity_id
        else:
            self.count = 0
            self.candidate = None
        if self.enter_count >= 4:
            self.presence = True
        elif self.exit_count >= 5:
            self.presence = False
        if self.presence is False:
            self.state = 0
        elif self.presence is True and self.count >= self.confirmations:
            self.state = activity_id
        self.occupied_probability = occupied
        return raw_id, smooth_id, self.state, smoothed

    def presence_status(self):
        return (f"P(OCCUPIED)={self.occupied_probability:.3f} "
                f"enter={self.enter_count}/4 (>={self.enter_threshold:.3f}) "
                f"exit={self.exit_count}/5 (<{self.exit_threshold:.3f})")


def reference_signature():
    functions = (extract_features, determine_active_subcarriers, prepare_windows,
                 temporal_split, make_pipeline, activity_inputs, ReferenceModel, ReferenceSmoother, train_reference_blocks)
    source = "\n".join(inspect.getsource(f) for f in functions)
    source += repr((CLASS_NAMES, WINDOW_SECONDS, STRIDE_SECONDS, MIN_PACKETS, REFERENCE_PHASES))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def train_reference_blocks(blocks, report_path=None, diagnostic=False):
    """Fit both classifiers on prefixes; use disjoint tails for threshold selection."""
    if set(label for _, label, _ in blocks) != set(CLASS_NAMES):
        raise ValueError("Real EMPTY, SITTING and WALKING blocks are all required")
    if len({name for name, _, _ in blocks}) != len(blocks):
        raise ValueError("Capture block names must be unique")
    empty = [r for _, label, rows in blocks if label == "EMPTY" for r in rows]
    if not empty or any(not rows for _, _, rows in blocks):
        raise ValueError("Every activity block must contain real CSI packets")
    expected = Counter(len(r["amp"]) for r in empty).most_common(1)[0][0]
    prepared, mask_records, counts = [], [], {}
    for name, label, rows in blocks:
        groups, starts, rejected = prepare_windows(rows, expected)
        fit, validation = temporal_split(np.arange(len(groups)), train_fraction=0.65)
        if not len(fit) or not len(validation):
            raise ValueError(f"Too few usable windows in {name}")
        if starts[fit[-1]] + WINDOW_SECONDS > starts[validation[0]]:
            raise RuntimeError(f"Training and validation overlap in {name}")
        if label == "EMPTY":
            cutoff = starts[fit[-1]] + WINDOW_SECONDS
            mask_records.extend(r for r in rows if r["time"] < cutoff and len(r["amp"]) == expected)
        prepared.append((name, label, groups, fit, validation))
        counts[name] = {"label": label, "raw_packets": len(rows), "valid_windows": len(groups),
                        "train": len(fit), "validation": len(validation), "rejected": rejected,
                        "fit_starts": starts[fit].tolist(),
                        "validation_starts": starts[validation].tolist(),
                        "last_fit_window_end": float(starts[fit[-1]] + WINDOW_SECONDS),
                        "first_validation_window_start": float(starts[validation[0]])}
    active = determine_active_subcarriers(mask_records)
    fit_parts, val_parts, fit_labels, val_labels = [], [], [], []
    for name, label, groups, fit, validation in prepared:
        vectors = [extract_features(group, active) for group in groups]
        if any(v is None for v in vectors):
            raise ValueError(f"Invalid actual CSI features in {name}")
        X = np.stack(vectors)
        fit_parts.append(X[fit])
        val_parts.append(X[validation])
        fit_labels.extend([CLASS_NAMES.index(label)] * len(fit))
        val_labels.extend([CLASS_NAMES.index(label)] * len(validation))
        print(f"  {name:26}: {counts[name]['raw_packets']} packets | {len(fit)} train / {len(validation)} validation windows")
    X_fit, X_val = np.vstack(fit_parts), np.vstack(val_parts)
    y_fit, y_val = np.asarray(fit_labels), np.asarray(val_labels)
    presence = make_pipeline("LR", True, len(X_fit), X_fit.shape[1])
    presence.fit(X_fit, (y_fit != 0).astype(int))
    occupied = y_fit != 0
    activity_candidates = []
    for feature_set in ("motion", "amplitude"):
        activity_X = activity_inputs(X_fit[occupied], feature_set)
        candidate = make_pipeline("LR", True, len(activity_X), activity_X.shape[1])
        candidate.fit(activity_X, y_fit[occupied] - 1)
        occupied_validation = y_val != 0
        activity_prediction = candidate.predict(activity_inputs(X_val[occupied_validation], feature_set))
        activity_report = classification_report(y_val[occupied_validation] - 1, activity_prediction,
            labels=[0, 1], target_names=["SITTING", "WALKING"], output_dict=True, zero_division=0)
        activity_candidates.append((candidate, feature_set, activity_report))
    activity, activity_feature_set, _ = max(activity_candidates, key=lambda item: (
        min(item[2][label]["recall"] for label in ("SITTING", "WALKING")),
        item[2]["macro avg"]["f1-score"], -item[0].n_features_in_))
    occupied_val = presence.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.10, 0.90, 161)
    scores = [0.5 * (np.mean(occupied_val[y_val == 0] < t) +
                     np.mean(occupied_val[y_val != 0] >= t)) for t in thresholds]
    best_indices = np.flatnonzero(np.isclose(scores, max(scores), rtol=0, atol=1e-12))
    best = int(min(best_indices, key=lambda i: abs(thresholds[i] - 0.5)))
    model = ReferenceModel(presence, activity, thresholds[best], activity_feature_set)
    model.support_reference = presence.named_steps["scaler"].transform(X_fit).astype(np.float32)
    support_distances = model.input_distances(X_val)
    model.support_limit = max(float(np.quantile(support_distances, 0.99) * 1.25), 1e-6)
    probabilities = model.predict_proba(X_val)
    predicted = model.predict(X_val)
    display_checks = {}
    offset = 0
    for name, label, _, _, validation in prepared:
        smoother = model.make_smoother()
        states = [smoother.update(p)[2] for p in probabilities[offset:offset + len(validation)]]
        offset += len(validation)
        display_checks[name] = {"expected": label,
                               "starting_windows": sum(state is None for state in states),
                               "displayed": dict(Counter(CLASS_NAMES[state] for state in states if state is not None))}
    classification = classification_report(y_val, predicted, labels=np.arange(3), target_names=CLASS_NAMES,
                                           output_dict=True, zero_division=0)
    counts_by_class = {label: {key: sum(row[key] for row in counts.values() if row["label"] == label)
                              for key in ("raw_packets", "valid_windows", "train", "validation")}
                       for label in CLASS_NAMES}
    report = {"profile": "binary_reference_three_class_v2", "class_names": CLASS_NAMES,
              "counts": counts, "counts_by_class": counts_by_class, "dimensions": int(X_fit.shape[1]),
              "active_carriers": np.flatnonzero(active).tolist(), "threshold": model.threshold,
              "activity_feature_set": activity_feature_set,
              "activity_dimensions": int(activity.n_features_in_),
              "input_support_limit": model.support_limit,
              "input_support_method": "nearest fitting-window RMS distance after presence StandardScaler",
              "calibration_supported_windows": int(np.sum(support_distances <= model.support_limit)),
              "calibration_validation_windows": len(X_val),
              "activity_feature_comparison": {name: result for _, name, result in activity_candidates},
              "enter_threshold": model.enter_threshold, "exit_threshold": model.exit_threshold,
              "presence_threshold_selection_balanced_accuracy": float(scores[best]),
              "classification_report": classification,
              "calibration_display_checks": display_checks,
              "confusion_matrix": confusion_matrix(y_val, predicted, labels=np.arange(3)).tolist(),
              "mean_probabilities_by_true_class": {label: probabilities[y_val == i].mean(axis=0).tolist()
                                                   for i, label in enumerate(CLASS_NAMES)},
              "validation_is_independent": False,
              "warning": "Disjoint calibration tails select the presence threshold; these scores are not independent live accuracy."}
    print(f"Model: binary presence LR + PCA; SITTING/WALKING LR + PCA using {activity_feature_set} features.")
    print(f"Presence entry >= {model.enter_threshold:.3f} for 4 windows; exit < {model.exit_threshold:.3f} for 5 windows.")
    print(f"Calibration threshold-selection score: {scores[best]:.1%}; this is not live accuracy.")
    print("Per-class calibration recall: " + " | ".join(
        f"{label}={classification[label]['recall']:.1%}" for label in CLASS_NAMES))
    for label in CLASS_NAMES:
        displayed = Counter()
        for result in display_checks.values():
            if result["expected"] == label:
                displayed.update(result["displayed"])
        print(f"  Expected {label:7} -> calibration displayed counts: {dict(displayed)}")
    if diagnostic:
        print("Confusion matrix: rows=true, columns=prediction;", CLASS_NAMES)
        print(np.asarray(report["confusion_matrix"]))
        print(classification_report(y_val, predicted, labels=np.arange(3), target_names=CLASS_NAMES, zero_division=0))
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    recalls = {label: float(report["classification_report"][label]["recall"])
               for label in CLASS_NAMES}
    failed = {label: value for label, value in recalls.items()
              if value < MIN_CALIBRATION_RECALL}
    if failed:
        details = ", ".join(f"{label}={value:.1%}" for label, value in failed.items())
        raise RuntimeError(
            f"Calibration rejected: per-class held-out recall below "
            f"{MIN_CALIBRATION_RECALL:.0%} ({details}). No live predictions were started. "
            "Keep the boards/chair fixed and follow each terminal activity prompt for the full capture."
        )
    return model, active, report


def load_reference_session(folder, diagnostic=False):
    folder = Path(folder)
    manifest = json.loads((folder / "reference_session.json").read_text(encoding="utf-8"))
    if (manifest.get("format") not in ("binary_reference_three_class_v1", "binary_reference_three_class_v2")
            or manifest.get("class_names") != CLASS_NAMES or not manifest.get("complete")):
        raise ValueError("Incomplete or incompatible binary-reference calibration")
    if manifest.get("signature") != reference_signature() and diagnostic:
        print("Rebuilding from verified raw captures with current code; old model scores do not apply.")
    phases = manifest.get("phases", [])
    if (set(p["label"] for p in phases) != set(CLASS_NAMES)
            or len({p["name"] for p in phases}) != len(phases)):
        raise ValueError("Saved captures must contain real EMPTY, SITTING and WALKING blocks")
    if manifest["format"] == "binary_reference_three_class_v1" and diagnostic:
        print("Rebuilding saved labelled captures with corrected code; previous model scores are not reused.")
    blocks = []
    for phase in manifest["phases"]:
        if Path(phase["file"]).name != phase["file"]:
            raise ValueError("Invalid capture filename")
        path = folder / phase["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != phase["sha256"]:
            raise ValueError(f"Recorded CSI changed: {path}")
        collected, _ = load_recording(path, require_all=False)
        if set(collected) != {phase["label"]}:
            raise ValueError(f"Unexpected labels in {path}")
        blocks.append((phase["name"], phase["label"], collected[phase["label"]]))
    if diagnostic:
        model, active, report = train_reference_blocks(blocks, diagnostic=True)
    else:
        with redirect_stdout(io.StringIO()):
            model, active, report = train_reference_blocks(blocks)
    model.source_session = str(folder.resolve())
    return model, active, report


def collect_reference_session(args):
    folder = args.recording or Path("recordings") / (
        "reference_3class_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC"))
    if folder.suffix == ".npz":
        folder = folder.with_suffix(".reference")
    if folder.exists():
        raise ValueError(f"Session already exists: {folder}; choose a new recording path")
    ser = open_csi_serial(args.port, args.baud, parse_csi_line)
    try:
        folder.mkdir(parents=True)
        manifest = {"format": "binary_reference_three_class_v2", "class_names": CLASS_NAMES,
                    "signature": reference_signature(), "complete": False, "phases": []}
        manifest_path = folder / "reference_session.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("\nBINARY-REFERENCE CALIBRATION: EMPTY | SITTING | WALKING")
        seconds_total = sum(seconds + 12 for _, _, seconds, _ in REFERENCE_PHASES)
        print(f"{len(REFERENCE_PHASES)} automatic phases, about {seconds_total / 60:.1f} minutes including preparation countdowns.")
        print("Operator stays behind RX at the laptop; participant performs activities BETWEEN the boards.")
        print("Leave the chair and boards fixed. Follow each phase; no Enter/ready prompts.")
        print("New session:", folder)
        blocks = []
        for i, (name, label, seconds, instruction) in enumerate(REFERENCE_PHASES, 1):
            countdown(12, f"\nPHASE {i}/{len(REFERENCE_PHASES)}: {name} ({seconds}s)\n{instruction}")
            diagnostics = {"protocol": {"block": name, "activity_label": label}}
            rows = collect_packets(ser, seconds, name, diagnostics)
            path = folder / f"phase_{i:02d}_{name}.npz"
            save_recording({label: rows}, path, diagnostics)
            manifest["phases"].append({"name": name, "label": label, "file": path.name,
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if len(rows) < MIN_PACKETS_PER_CLASS:
                raise RuntimeError(f"Too few real CSI packets in {name}: {len(rows)}. Capture saved; check TX power.")
            blocks.append((name, label, rows))
        manifest["complete"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("Reuse this calibration later with --session", folder)
        if args.collect_only:
            return
        model, active, _ = train_reference_blocks(blocks, folder / "reference_validation.json", args.diagnostic)
        model.source_session = str(folder.resolve())
        remember_reference_session(folder)
        if args.no_live:
            return
        countdown(12, "TRAINING COMPLETE. Return to the original EMPTY configuration before live testing.\n"
                  "Participant: leave the region and return to the SAME waiting place used for EMPTY calibration.\n"
                  "Operator: remain at the same laptop position. Then test EMPTY, SITTING and WALKING normally.")
        run_live(ser, args, model, active)
    finally:
        ser.close()
        print("Serial port closed.")


def fit_recording(collected, recording, args):
    if args.compare_models:
        print("Experimental model comparison enabled; its winner is not guaranteed to improve live recognition.")
        return compare_models(collected, recording.with_suffix(".3class.comparison.json"),
                           classifier_choice=args.classifier, pca_choice=args.pca)
    print("Using original LR + PCA baseline. Experimental model comparison is disabled.")
    return train_baseline(collected, recording.with_suffix(".3class.baseline.json"), args.diagnostic)


def run_live(ser, args, model, active, feature_set="baseline"):
    online = None
    strict = bool(getattr(args, "strict_input_check", False))
    if hasattr(model, "input_distances"):
        model.strict_input_check = strict
    if args.online:
        from online_har import OnlineLearner
        if not hasattr(model, "source_session") or not hasattr(model, "presence"):
            raise SystemExit("Online mode needs a reference calibration; use --calibrate --online first.")
        state_path = args.online_state or Path("recordings") / ("online_" + Path(model.source_session).name + ".npz")
        try:
            online = OnlineLearner(model, active, state_path=state_path,
                                   event_path=args.live_log.with_suffix(".labels.jsonl"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot start supervised online learning: {exc}") from None
        model = online.model
        model.strict_input_check = strict
    try:
        live_detect(ser, model, active, feature_set, args.diagnostic, args.smooth_count,
                    args.confirm_windows, args.live_log, args.live_seconds, online=online)
    finally:
        if online:
            online.close()


def legacy_main():
    parser = argparse.ArgumentParser(
        description="ESP32-C6 Wi-Fi CSI: EMPTY, SITTING and WALKING (3 classes)"
    )
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--calibrate", action="store_true", help="Collect only EMPTY, SITTING and WALKING again instead of reusing the saved calibration")
    parser.add_argument("--reuse", action="store_true", help="Explicitly reuse the remembered calibration; default collects fresh data like old.py")
    parser.add_argument("--online", action="store_true", help="Keep learning live from operator E/S/W labels while predicting")
    parser.add_argument("--online-state", type=Path, help="Saved operator-labelled online windows; requires --online")
    parser.add_argument("--diagnostic", action="store_true", help="Show raw and smoothed live predictions/probabilities")
    parser.add_argument("--strict-input-check", action="store_true", help="Opt in to UNCALIBRATED rejection; default only logs input distance")
    parser.add_argument("--smooth-count", type=int, default=SMOOTH_COUNT)
    parser.add_argument("--confirm-windows", type=int, default=CONFIRM_WINDOWS)
    parser.add_argument("--compare-models", action="store_true", help="Opt in to experimental LR/SVM/feature comparisons")
    parser.add_argument("--classifier", choices=("auto", "lr", "svm"),
                        help="Experimental selection constraint; requires --compare-models")
    parser.add_argument("--pca", choices=("auto", "on", "off"),
                        help="Experimental selection constraint; requires --compare-models")
    parser.add_argument("--recording", type=Path, help="New calibration directory; experimental comparison mode uses an NPZ file")
    parser.add_argument("--evaluate", type=Path, help="Compare a saved NPZ offline; serial is opened only with --live")
    parser.add_argument("--session", type=Path, help="Reuse a saved binary-reference or legacy block calibration")
    parser.add_argument("--live", action="store_true", help="With --evaluate, open serial for live testing after comparison")
    parser.add_argument("--live-seconds", type=float, help="Optional limit for live testing; default runs until Ctrl+C")
    parser.add_argument("--collect-only", action="store_true", help="Save labelled packets and exit without model fitting")
    parser.add_argument("--no-live", action="store_true", help="Collect and compare, then exit")
    parser.add_argument("--live-log", type=Path, help="New JSONL for actual live inputs/predictions; default: recordings/live_<UTC>.jsonl")
    args = parser.parse_args()
    if args.online_state and not args.online:
        parser.error("--online-state requires --online")
    if args.online and (args.evaluate or args.compare_models or args.collect_only):
        parser.error("--online uses reference calibration; it cannot combine with --evaluate, --compare-models or --collect-only")
    if args.calibrate and (args.session or args.evaluate):
        parser.error("--calibrate cannot be combined with --session or --evaluate")
    if args.reuse and (args.calibrate or args.session or args.evaluate or args.recording or args.collect_only):
        parser.error("--reuse cannot be combined with fresh collection or an explicit recording/session")
    if args.reuse:
        try:
            args.session = remembered_reference_session()
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Cannot reuse remembered calibration: {exc}")
        if args.session is None:
            parser.error("No remembered calibration exists; run without --reuse first")
    if args.live_log is None:
        args.live_log = Path("recordings") / (
            "live_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC") + ".jsonl")
    if not args.compare_models and (args.classifier is not None or args.pca is not None):
        parser.error("--classifier and --pca are experimental; add --compare-models to use them")
    args.classifier = args.classifier or DEFAULT_CLASSIFIER
    args.pca = args.pca or DEFAULT_PCA
    if args.smooth_count < 1 or args.confirm_windows < 1:
        parser.error("Smoothing and confirmation counts must be positive")
    if args.live_seconds is not None and (not np.isfinite(args.live_seconds) or args.live_seconds <= 0):
        parser.error("--live-seconds must be a finite positive number")
    if args.live and args.no_live:
        parser.error("--live and --no-live conflict")
    if args.live_log and args.live_log.exists():
        parser.error(f"Live log already exists: {args.live_log}; choose a new file")
    if args.session:
        if args.evaluate or args.recording or args.collect_only or args.compare_models:
            parser.error("--session cannot be combined with --evaluate, --recording, --collect-only or --compare-models")
        is_reference = (args.session / "reference_session.json").is_file()
        if args.online and not is_reference:
            parser.error("--online requires a reference session or --calibrate --online")
        try:
            if is_reference:
                model, active, report = load_reference_session(args.session, args.diagnostic)
                remember_reference_session(args.session)
            else:
                from calibrate_har_blocks import load_saved_session
                model, active, report = load_saved_session(args.session, allow_partial=True)
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"Cannot reuse saved session: {exc}") from None
        print("Using explicitly selected binary-reference calibration:" if is_reference else "Using explicitly selected legacy two-block calibration:", args.session)
        if is_reference:
            print("Reusing recorded CSI; no collection phases. Use --calibrate only for fresh EMPTY/SITTING/WALKING collection.")
        print("Class order:", ", ".join(CLASS_NAMES))
        print("Only operator-labelled past windows can update the online model." if args.online else "No test recordings are used for training.")
        if not is_reference and not report.get("complete"):
            for name in CLASS_NAMES:
                result = report.get("phases", {}).get(name)
                if result:
                    print(f"Separate {name} check: {result['correct_raw_windows']}/{result['windows']} raw windows correct.")
                else:
                    print(f"Separate {name} check: not completed for this model.")
        if args.diagnostic and not is_reference and report.get("complete"):
            print("Saved prompted-test confusion matrix:", report["confusion_matrix"])
        if args.no_live:
            return
        try:
            ser = open_csi_serial(args.port, args.baud, parse_csi_line)
        except (CsiConnectionError, serial.SerialException) as exc:
            raise SystemExit(f"\nCSI CONNECTION FAILED:\n{exc}") from None
        try:
            run_live(ser, args, model, active)
        finally:
            ser.close()
        return
    if args.evaluate:
        if args.collect_only:
            parser.error("--evaluate and --collect-only cannot be combined")
        collected, diagnostics = load_recording(args.evaluate)
        print("Using saved labelled recording:", args.evaluate)
        print("This reuses earlier calibration; omit --evaluate for fresh activity collection.")
        if args.diagnostic:
            print("Saved packet collection diagnostics:", diagnostics)
        model, active, feature_set = fit_recording(collected, args.evaluate, args)
        if args.live:
            try:
                ser = open_csi_serial(args.port, args.baud, parse_csi_line)
            except (CsiConnectionError, serial.SerialException) as exc:
                raise SystemExit(f"\nCSI CONNECTION FAILED:\n{exc}") from None
            try:
                run_live(ser, args, model, active, feature_set)
            finally:
                ser.close()
        return
    if not args.compare_models:
        try:
            collect_reference_session(args)
        except KeyboardInterrupt:
            print("\nCalibration stopped. Completed real capture blocks remain saved.")
        except (CsiConnectionError, serial.SerialException, ValueError, RuntimeError) as exc:
            raise SystemExit(f"\nREFERENCE CALIBRATION FAILED:\n{exc}") from None
        return
    recording = args.recording or Path("recordings") / (
        "har_3class_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC") + ".npz")
    if recording.exists():
        parser.error(f"Recording already exists: {recording}; choose a new file")

    print("=" * 70)
    print("ESP32-C6 WI-FI CSI HUMAN ACTIVITY RECOGNITION")
    print("=" * 70)
    print("Classes: " + ", ".join(CLASS_NAMES))
    print("\nTEAM ROLES:")
    print("Member 1: perform the activity during each collection phase.")
    print("Member 2: operate laptop and monitor CSI collection.")
    print("\nIMPORTANT:")
    print("Sensing region: TX ---- chair/person here ---- RX ---- laptop/operator")
    print("EMPTY means nobody BETWEEN the boards, even if someone is seated at the laptop behind RX.")
    print("For SITTING/WALKING, the participant must be BETWEEN the boards.")
    print("Place the chair there before EMPTY collection and leave it there for every class.")
    print("- Keep TX/RX positions and distance fixed.")
    print("- Only change the activity being collected.")
    print("- For EMPTY, nobody should be in the sensing region.")
    print("- During SITTING and WALKING, stay in the sensing region.")
    print("- WALK naturally within the defined sensing region.")
    print("- This script collects three activities, trains the original baseline, then tests live.")
    print("- Scores select models on validation data; test a separate session for final accuracy.")

    try:
        ser = open_csi_serial(args.port, args.baud, parse_csi_line)
    except (CsiConnectionError, serial.SerialException) as exc:
        raise SystemExit(f"\nCSI CONNECTION FAILED:\n{exc}") from None

    try:
        collected = {}
        diagnostics = {}
        saved = False

        # Collect EMPTY first so the receiver's active subcarriers can be selected.
        collection_order = CLASS_NAMES

        for class_name in collection_order:
            seconds = CALIBRATION_SECONDS[class_name]

            instructions = {
                "EMPTY": (
                    "PHASE 1: EMPTY\n"
                    "Clear the sensing region between the ESP32-C6 boards.\n"
                    "Leave the chair in place but unoccupied. No person should be inside that region.\n"
                    "The laptop operator may stay behind RX, outside the sensing region."
                ),
                "SITTING": (
                    "PHASE 2: SITTING\n"
                    "Member 1: sit on the chair BETWEEN TX and RX, not behind RX at the laptop.\n"
                    "Remain seated naturally during collection."
                ),
                "WALKING": (
                    "PHASE 3: WALKING\n"
                    "Member 1: walk naturally within the sensing region.\n"
                    "Repeat natural walking movement during collection."
                ),
            }

            countdown(TRANSITION_SECONDS, instructions[class_name])
            records = collect_packets(ser, seconds, class_name, diagnostics)
            collected[class_name] = records
            save_recording(collected, recording, diagnostics, overwrite=saved)
            saved = True

            if len(records) < MIN_PACKETS_PER_CLASS:
                raise RuntimeError(
                    f"Too few packets for {class_name}: {len(records)}. "
                    "Check ESP32 serial output and increase collection time."
                )

        if args.collect_only:
            return
        model, active, feature_set = fit_recording(collected, recording, args)
        if args.no_live:
            return

        countdown(
            5,
            "TRAINING COMPLETE.\n"
            "Test SITTING and WALKING BETWEEN the boards at the calibrated positions.\n"
            "Leave that region to test EMPTY; the chair stays in place."
        )

        run_live(ser, args, model, active, feature_set)

    finally:
        ser.close()
        print("Serial port closed.")


FOUR_PHASES = [
    ("EMPTY_BEFORE", "EMPTY", 30,
     "Participant: leave the region between TX and RX; stay at your fixed outside waiting place.\n"
     "Operator: remain at the laptop. Keep the chair in place and both boards fixed."),
    ("SITTING", "SITTING", 50,
     "Participant: sit on the fixed chair BETWEEN TX and RX. Include still sitting and small natural movements. Do not walk."),
    ("WALKING", "WALKING", 50,
     "Participant: repeatedly walk through the sensing region BETWEEN TX and RX. Do not sit during this phase."),
    ("EMPTY_AFTER", "EMPTY", 30,
     "Participant: leave the sensing region and return to the SAME outside waiting place. Leave the chair and boards fixed."),
]
FOUR_PHASE_FORMAT = "iota_four_phase_multiclass_v1"


def validate_model_input(model, active):
    expected = 4 * int(np.sum(active)) + 15
    if (not isinstance(model, ReferenceModel)
            or set(np.asarray(model.classes_).tolist()) != {0, 1, 2}
            or model.n_features_in_ != expected
            or list(model.presence.named_steps) != ["scaler", "pca", "classifier"]
            or list(model.activity.named_steps) != ["scaler", "pca", "classifier"]
            or not isinstance(model.presence.named_steps["classifier"], LogisticRegression)
            or not isinstance(model.activity.named_steps["classifier"], LogisticRegression)
            or model.presence.named_steps["scaler"].n_features_in_ != expected
            or model.activity.n_features_in_ != activity_inputs(
                np.zeros((1, expected)), model.activity_feature_set).shape[1]
            or not np.array_equal(getattr(model, "csi_active_mask_", None), active)
            or getattr(model, "csi_configuration_", None) != (
                WINDOW_SECONDS, STRIDE_SECONDS, MIN_PACKETS, "old_presence_plus_activity")
            or getattr(model, "csi_feature_signature_", None) != hashlib.sha256(
                inspect.getsource(extract_features).encode()).hexdigest()):
        raise ValueError("Model, class order or CSI feature dimensions are incompatible with live input")


def train_model(phase_records, report_path=None, diagnostic=False):
    """old.py presence detector plus occupied-only SITTING/WALKING classifier."""
    expected_phases = {name for name, _, _, _ in FOUR_PHASES}
    if set(phase_records) != expected_phases:
        raise ValueError("Real labelled recordings required for all four phases: " + ", ".join(sorted(expected_phases)))
    all_lengths = Counter()
    for name, _, _, _ in FOUR_PHASES:
        rows = phase_records[name]
        if len(rows) < MIN_PACKETS_PER_CLASS:
            raise ValueError(f"{name}: only {len(rows)} packets; need at least {MIN_PACKETS_PER_CLASS}")
        for row in rows:
            amp = np.asarray(row["amp"])
            if (amp.ndim != 1 or len(amp) < 2 or not np.isfinite(amp).all()
                    or np.any(amp < 0)
                    or not all(np.isfinite(row[key]) for key in ("time", "rssi", "fft_gain", "agc_gain"))):
                raise ValueError(f"{name}: invalid CSI packet values or dimensions")
            all_lengths[len(amp)] += 1

    expected_length, _ = all_lengths.most_common(1)[0]
    clean_records = {}
    for name, _, _, _ in FOUR_PHASES:
        rows = phase_records[name]
        clean = [row for row in rows if len(row["amp"]) == expected_length]
        dropped = len(rows) - len(clean)
        # A very small number of truncated serial frames must not waste an otherwise
        # complete multi-minute calibration. A larger mismatch still indicates an
        # incompatible capture and is rejected.
        tolerated = max(1, math.ceil(len(rows) * 0.001))
        if dropped > tolerated:
            raise ValueError(
                f"{name}: invalid CSI packet dimensions ({dropped}/{len(rows)} differ from "
                f"the expected length {expected_length})")
        if len(clean) < MIN_PACKETS_PER_CLASS:
            raise ValueError(f"{name}: only {len(clean)} usable packets; need at least {MIN_PACKETS_PER_CLASS}")
        if dropped:
            print(f"{name}: ignoring {dropped} isolated truncated CSI packet(s); "
                  f"using {len(clean)} packets of length {expected_length}.")
        clean_records[name] = clean

    blocks = [(name, label, clean_records[name]) for name, label, _, _ in FOUR_PHASES]
    model, active, report = train_reference_blocks(blocks, report_path=None,
                                                    diagnostic=diagnostic)
    model.csi_active_mask_ = active.copy()
    model.csi_configuration_ = (WINDOW_SECONDS, STRIDE_SECONDS, MIN_PACKETS,
                                "old_presence_plus_activity")
    model.csi_feature_signature_ = hashlib.sha256(
        inspect.getsource(extract_features).encode()).hexdigest()
    validate_model_input(model, active)
    phase_counts = {
        name: {**values, "windows": values["valid_windows"],
               "last_train_window_end": values["last_fit_window_end"]}
        for name, values in report["counts"].items()
    }
    report.update({
        "protocol": FOUR_PHASE_FORMAT,
        "architecture": "old.py EMPTY/OCCUPIED LR+PCA, then occupied-only SITTING/WALKING LR+PCA",
        "phase_counts": phase_counts,
        "class_windows": {label: values["valid_windows"]
                          for label, values in report["counts_by_class"].items()},
        "training_counts": [report["counts_by_class"][label]["train"] for label in CLASS_NAMES],
        "validation_counts": [report["counts_by_class"][label]["validation"] for label in CLASS_NAMES],
        "feature_dimensions": report["dimensions"],
        "active_mask": active.tolist(),
        "label_mapping": dict(zip(CLASS_NAMES, [0, 1, 2])),
    })
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return model, active, report


def train_multiclass_model_legacy(phase_records, report_path=None, diagnostic=False):
    """Retained only for offline regression checks; not used by the live command."""
    expected_phases = {name for name, _, _, _ in FOUR_PHASES}
    if set(phase_records) != expected_phases:
        raise ValueError("Real labelled recordings required for all four phases: " + ", ".join(sorted(expected_phases)))
    first = phase_records[FOUR_PHASES[0][0]]
    if not first:
        raise ValueError("EMPTY BEFORE contains no real CSI packets")
    expected_length = len(first[0]["amp"])
    plans, mask_packets = {}, []
    for name, label, _, _ in FOUR_PHASES:
        rows = phase_records[name]
        if len(rows) < MIN_PACKETS_PER_CLASS:
            raise ValueError(f"{name}: only {len(rows)} packets; need at least {MIN_PACKETS_PER_CLASS}")
        for row in rows:
            amp = np.asarray(row["amp"])
            if amp.ndim != 1 or len(amp) != expected_length:
                raise ValueError(f"{name}: inconsistent CSI vector dimensions; expected {expected_length}")
            if (not np.isfinite(amp).all() or np.any(amp < 0)
                    or not all(np.isfinite(row[key]) for key in ("time", "rssi", "fft_gain", "agc_gain"))):
                raise ValueError(f"{name}: invalid CSI packet values")
        times = np.asarray([row["time"] for row in rows])
        if np.any(times < 0) or np.any(np.diff(times) < 0):
            raise ValueError(f"{name}: invalid packet timestamp order")
        groups, starts, rejected = prepare_windows(rows, expected_length)
        if len(groups) < 20:
            raise ValueError(f"{name}: only {len(groups)} valid windows; need at least 20")
        fit, validation = temporal_split(np.arange(len(groups)), train_fraction=0.65, purge=4)
        if starts[fit[-1]] + WINDOW_SECONDS > starts[validation[0]]:
            raise RuntimeError(f"{name}: train/validation windows overlap")
        plans[name] = {"fit": fit, "validation": validation, "starts": starts, "rejected": rejected}
        if label == "EMPTY":
            cutoff = starts[fit[-1]] + WINDOW_SECONDS
            mask_packets.extend(row for row in rows if row["time"] < cutoff)
    active = determine_active_subcarriers(mask_packets)
    dimensions = 4 * int(active.sum()) + 15
    datasets, counts, fitting, heldout, fitting_y, heldout_y = {}, {}, [], [], [], []
    for name, label, _, _ in FOUR_PHASES:
        X, starts = build_windows(phase_records[name], active, return_starts=True, enforce_coverage=True)
        plan = plans[name]
        if (X.ndim != 2 or X.shape[1] != dimensions or not np.isfinite(X).all()
                or not np.array_equal(starts, plan["starts"])):
            raise ValueError(f"{name}: invalid feature dimensions/values or window alignment")
        datasets[name] = X
        fit, validation = plan["fit"], plan["validation"]
        fitting.append(X[fit]); heldout.append(X[validation])
        fitting_y.extend([CLASS_NAMES.index(label)] * len(fit))
        heldout_y.extend([CLASS_NAMES.index(label)] * len(validation))
        counts[name] = {"label": label, "packets": len(phase_records[name]), "windows": len(X),
                        "train": len(fit), "validation": len(validation), "rejected": plan["rejected"],
                        "fit_starts": starts[fit].tolist(), "validation_starts": starts[validation].tolist(),
                        "last_train_window_end": float(starts[fit[-1]] + WINDOW_SECONDS),
                        "first_validation_window_start": float(starts[validation[0]])}
        print(f"{name:13}: {len(phase_records[name])} valid packets | {len(X)} windows | "
              f"{len(fit)} train / {len(validation)} validation")
    X_empty_before = datasets["EMPTY_BEFORE"]
    X_sitting = datasets["SITTING"]
    X_walking = datasets["WALKING"]
    X_empty_after = datasets["EMPTY_AFTER"]
    X_empty = np.concatenate([X_empty_before, X_empty_after], axis=0)
    totals = {"EMPTY": len(X_empty), "SITTING": len(X_sitting), "WALKING": len(X_walking)}
    print("Total feature windows:", " | ".join(f"{label}={n}" for label, n in totals.items()))
    X_train, X_validation = np.vstack(fitting), np.vstack(heldout)
    y_train, y_validation = np.asarray(fitting_y), np.asarray(heldout_y)
    if set(y_train.tolist()) != {0, 1, 2} or set(y_validation.tolist()) != {0, 1, 2}:
        raise ValueError("Every class must occur in both training and validation")
    model = make_pipeline("LR", True, len(X_train), dimensions)
    model.fit(X_train, y_train)
    model.csi_active_mask_ = active.copy()
    model.csi_configuration_ = (WINDOW_SECONDS, STRIDE_SECONDS, MIN_PACKETS, "baseline")
    model.csi_feature_signature_ = hashlib.sha256(inspect.getsource(extract_features).encode()).hexdigest()
    validate_model_input(model, active)
    result = validation_result("Three-class calibration holdout", model, X_validation, y_validation)
    result.update({"protocol": FOUR_PHASE_FORMAT, "class_names": CLASS_NAMES,
                   "label_mapping": dict(zip(CLASS_NAMES, [0, 1, 2])), "phase_counts": counts,
                   "class_windows": totals, "feature_dimensions": dimensions,
                   "active_carriers": np.flatnonzero(active).tolist(),
                   "active_mask": active.tolist(), "window_seconds": WINDOW_SECONDS,
                   "stride_seconds": STRIDE_SECONDS, "minimum_packets_per_window": MIN_PACKETS,
                   "training_counts": np.bincount(y_train, minlength=3).tolist(),
                   "validation_counts": np.bincount(y_validation, minlength=3).tolist(),
                   "validation_method": "Each capture split chronologically, 65/35 with four windows purged per side",
                   "warning": "Calibration holdout, not live accuracy. Overlapping validation windows are correlated."})
    print(f"Model: StandardScaler -> PCA({model.named_steps['pca'].n_components_}) -> balanced Logistic Regression(C=0.5).")
    show_result(result)
    print(result["warning"])
    if report_path:
        Path(report_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return model, active, result


def load_four_phase_session(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "three_class_session.json").read_text(encoding="utf-8"))
    expected = [(name, label, seconds) for name, label, seconds, _ in FOUR_PHASES]
    phases = manifest.get("phases", [])
    if (manifest.get("format") != FOUR_PHASE_FORMAT or not manifest.get("collection_complete")
            or manifest.get("class_names") != CLASS_NAMES
            or [(p["name"], p["label"], p["requested_seconds"]) for p in phases] != expected):
        raise ValueError("This is not a complete EMPTY BEFORE / SITTING / WALKING / EMPTY AFTER session")
    records = {}
    for phase in phases:
        if Path(phase["file"]).name != phase["file"]:
            raise ValueError("Invalid capture filename")
        path = folder / phase["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != phase["sha256"]:
            raise ValueError(f"Recorded data changed: {path}")
        data, _ = load_recording(path, require_all=False)
        if set(data) != {phase["label"]}:
            raise ValueError(f"Incorrect activity labels in {path}")
        records[phase["name"]] = data[phase["label"]]
    return records


def load_partial_four_phase_session(folder):
    """Load and verify the completed prefix of an interrupted four-phase capture."""
    folder = Path(folder)
    manifest_path = folder / "three_class_session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("format") != FOUR_PHASE_FORMAT
            or manifest.get("class_names") != CLASS_NAMES
            or manifest.get("collection_complete")):
        raise ValueError("Resume requires an incomplete three-class session")
    phases = manifest.get("phases")
    if not isinstance(phases, list):
        raise ValueError("Invalid incomplete-session phase list")
    expected = [(name, label, seconds) for name, label, seconds, _ in FOUR_PHASES]
    actual = [(phase.get("name"), phase.get("label"), phase.get("requested_seconds"))
              for phase in phases]
    if actual != expected[:len(actual)]:
        raise ValueError("Incomplete session phases are not the required ordered prefix")
    records = {}
    for phase in phases:
        filename = phase.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("Invalid capture filename")
        path = folder / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != phase.get("sha256"):
            raise ValueError(f"Recorded data changed: {path}")
        data, _ = load_recording(path, require_all=False)
        if set(data) != {phase["label"]}:
            raise ValueError(f"Incorrect activity labels in {path}")
        rows = data[phase["label"]]
        if len(rows) != phase.get("packets") or len(rows) < MIN_PACKETS_PER_CLASS:
            raise ValueError(f"Incomplete or insufficient capture: {path}")
        records[phase["name"]] = rows
    return manifest, records


def collect_four_phase_session(ser, folder, resume=False):
    folder = Path(folder)
    manifest_path = folder / "three_class_session.json"
    if resume:
        manifest, phase_records = load_partial_four_phase_session(folder)
        print(f"\nRESUMING verified session after {len(phase_records)}/{len(FOUR_PHASES)} completed phases:", folder)
    else:
        folder.mkdir(parents=True, exist_ok=False)
        manifest = {"format": FOUR_PHASE_FORMAT, "class_names": CLASS_NAMES,
                    "collection_complete": False, "phases": []}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        phase_records = {}
    print("\nTHREE-CLASS CALIBRATION: four phases, about 3.5 minutes including countdowns.")
    print("Operator stays at the laptop; participant follows the activity prompts between the boards.")
    print("Keep the chair and both ESP32 boards fixed. Session:", folder)
    for i, (name, label, seconds, instruction) in enumerate(FOUR_PHASES, 1):
        if name in phase_records:
            print(f"PHASE {i}/4: {name.replace('_', ' ')} already captured and verified; reusing it.")
            continue
        countdown(TRANSITION_SECONDS, f"PHASE {i}/4: {name.replace('_', ' ')} ({seconds}s)\n{instruction}")
        diagnostics = {"phase": name, "label": label}
        rows = collect_packets(ser, seconds, name, diagnostics)
        path = folder / f"phase_{i:02d}_{name}.npz"
        save_recording({label: rows}, path, diagnostics)
        manifest["phases"].append({"name": name, "label": label, "requested_seconds": seconds,
                                    "file": path.name, "packets": len(rows),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if len(rows) < MIN_PACKETS_PER_CLASS:
            raise ValueError(f"{name}: insufficient CSI packets ({len(rows)}); completed data saved")
        phase_records[name] = rows
    manifest["collection_complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return phase_records


def guided_four_phase_validation(ser, model, active, folder):
    """Prompt actual activities and score captured test data without model updates."""
    sequence = ["EMPTY", "SITTING", "EMPTY", "WALKING", "EMPTY"]
    instructions = {"EMPTY": "Participant leaves the region and returns to the fixed waiting place.",
                    "SITTING": "Participant sits naturally on the fixed chair between the boards.",
                    "WALKING": "Participant repeatedly walks through the region between the boards."}
    folder = Path(folder) / ("hardware_test_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC"))
    folder.mkdir(parents=True)
    model_before = hashlib.sha256(model.presence.named_steps["classifier"].coef_.tobytes()
                                  + model.activity.named_steps["classifier"].coef_.tobytes()).hexdigest()
    smoother = model.make_smoother()
    truth, predicted, steps = [], [], []
    print("\nGUIDED HARDWARE TEST: test data are never fitted to the model.")
    for i, label in enumerate(sequence, 1):
        countdown(8, f"TEST {i}/5: {label}\n{instructions[label]}\nFollow this prompt throughout the next 15-second test.")
        diagnostics = {"purpose": "held-out prompted hardware test", "step": i,
                       "expected_activity": label, "model_updated": False}
        records = collect_packets(ser, 15, f"TEST_{i}_{label}", diagnostics)
        save_recording({label: records}, folder / f"test_{i:02d}_{label}.npz", diagnostics)
        X, starts = build_windows(records, active, return_starts=True, enforce_coverage=True)
        if not len(X):
            raise ValueError(f"Test {i}: no valid full CSI windows; no success result claimed")
        probabilities = ordered_probabilities(model, X)
        raw = np.argmax(probabilities, axis=1)
        displayed = [smoother.update(p)[2] for p in probabilities]
        expected = CLASS_NAMES.index(label)
        correct = int(np.sum(raw == expected))
        first_match = next((float(starts[j] + WINDOW_SECONDS) for j, state in enumerate(displayed) if state == expected), None)
        steps.append({"expected_activity": label, "packets": len(records), "windows": len(X),
                      "correct_raw_windows": correct, "raw_predictions": raw.tolist(),
                      "displayed_predictions": displayed, "probabilities": probabilities.tolist(),
                      "display_counts": dict(Counter(CLASS_NAMES[s] for s in displayed if s is not None)),
                      "first_display_match_seconds_from_stable_capture_start": first_match})
        truth.extend([expected] * len(X)); predicted.extend(raw.tolist())
        print(f"TEST {i}: expected {label}; raw correct {correct}/{len(X)}; displayed {steps[-1]['display_counts']}")
        current_hash = hashlib.sha256(model.presence.named_steps["classifier"].coef_.tobytes()
                                      + model.activity.named_steps["classifier"].coef_.tobytes()).hexdigest()
        if current_hash != model_before:
            raise RuntimeError("The model changed during validation")
        partial = {"complete": i == len(sequence), "class_names": CLASS_NAMES, "steps": steps,
                   "test_data_used_for_training": False,
                   "ground_truth_source": "participant follows the prompted activities; operator must confirm compliance",
                   "note": "Actual serial captures; overlapping windows are correlated. Transition latency excludes preparation countdowns."}
        (folder / "hardware_validation.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
    partial["classification_report"] = classification_report(truth, predicted, labels=[0, 1, 2],
        target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    partial["confusion_matrix"] = confusion_matrix(truth, predicted, labels=[0, 1, 2]).tolist()
    print("\nACTUAL PROMPTED HARDWARE TEST (not calibration accuracy)")
    print(classification_report(truth, predicted, labels=[0, 1, 2], target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix rows=true, columns=prediction;", CLASS_NAMES)
    print(np.asarray(partial["confusion_matrix"]))
    (folder / "hardware_validation.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
    print("Hardware test report:", folder / "hardware_validation.json")
    return partial


def main():
    parser = argparse.ArgumentParser(description="Four-phase Wi-Fi CSI training and EMPTY/SITTING/WALKING live recognition")
    parser.add_argument("--port", default="auto")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--recording", type=Path, help="New session directory for all four real capture blocks")
    parser.add_argument("--resume", type=Path, help="Continue a verified incomplete four-phase session")
    parser.add_argument("--evaluate", "--session", dest="evaluate", type=Path, help="Fit and validate a saved four-phase session offline")
    parser.add_argument("--live", action="store_true", help="With --evaluate, start live recognition afterward")
    parser.add_argument("--no-live", action="store_true", help="Finish after calibration/training and any explicitly requested guided test")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--guided-test", action="store_true", help="After fitting, record the held-out EMPTY/SITTING/EMPTY/WALKING/EMPTY hardware test")
    parser.add_argument("--diagnostic", action="store_true", help="Also print raw model scores")
    parser.add_argument("--live-seconds", type=float, help="Optional live recognition duration")
    parser.add_argument("--live-log", type=Path)
    parser.add_argument("--dashboard", action="store_true",
                        help="Serve the optional local real-time dashboard")
    parser.add_argument("--dashboard-port", type=int, default=8000,
                        help="Local dashboard port (default: 8000)")
    parser.add_argument("--calibrate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.baud != 921600:
        parser.error("The current RX firmware uses --baud 921600")
    if not 1 <= args.dashboard_port <= 65535:
        parser.error("--dashboard-port must be between 1 and 65535")
    if args.live_seconds is not None and (not np.isfinite(args.live_seconds) or args.live_seconds <= 0):
        parser.error("--live-seconds must be a finite positive number")
    if args.collect_only and (args.evaluate or args.live or args.guided_test):
        parser.error("--collect-only cannot combine with evaluation or live testing")
    if sum(option is not None for option in (args.evaluate, args.recording, args.resume)) > 1:
        parser.error("Choose only one of --evaluate, --recording or --resume")
    if args.live and args.no_live:
        parser.error("--live and --no-live conflict")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    folder = args.evaluate or args.resume or args.recording or Path("recordings") / ("har_three_class_" + stamp)
    if not args.evaluate and not args.resume and folder.exists():
        parser.error(f"Recording directory already exists: {folder}")
    if args.resume and not folder.is_dir():
        parser.error(f"Resume directory does not exist: {folder}")
    log_path = args.live_log or Path("recordings") / ("live_three_class_" + stamp + ".jsonl")
    if log_path.exists():
        parser.error(f"Live log already exists: {log_path}")
    ser = None
    dashboard_server = None
    if args.dashboard:
        try:
            from dashboard.server import start_dashboard
            dashboard_server = start_dashboard(port=args.dashboard_port)
            print(f"Dashboard available at {dashboard_server.url}", flush=True)
            dashboard_server.publish_lifecycle("connecting", "Connecting to the CSI receiver.")
        except (ImportError, OSError, ValueError) as exc:
            print(f"Dashboard unavailable ({exc}); recognition will continue in the terminal.", flush=True)
    try:
        if args.evaluate:
            if dashboard_server:
                dashboard_server.publish_lifecycle("training", "Rebuilding the model from verified calibration data.")
            phase_records = load_four_phase_session(folder)
            model, active, _ = train_model(phase_records, folder / ("evaluation_" + stamp + ".json"), args.diagnostic)
            if not args.live and not args.guided_test:
                if dashboard_server:
                    dashboard_server.publish_lifecycle("ready", "Model evaluation completed; live recognition was not requested.")
                return
            ser = open_csi_serial(args.port, args.baud, parse_csi_line)
        else:
            ser = open_csi_serial(args.port, args.baud, parse_csi_line)
            if dashboard_server:
                dashboard_server.publish_lifecycle("calibrating", "Follow the terminal prompts while calibration data are collected.")
            phase_records = collect_four_phase_session(ser, folder, resume=args.resume is not None)
            if args.collect_only:
                if dashboard_server:
                    dashboard_server.publish_lifecycle("ready", "Calibration capture completed; training was not requested.")
                return
            if dashboard_server:
                dashboard_server.publish_lifecycle("training", "Calibration complete. Training the activity model.")
            model, active, _ = train_model(phase_records, folder / "validation.json", args.diagnostic)
        if args.guided_test:
            if dashboard_server:
                dashboard_server.publish_lifecycle("validating", "Running the guided hardware evaluation from terminal prompts.")
            guided_four_phase_validation(ser, model, active, folder)
        if not args.no_live:
            if dashboard_server:
                dashboard_server.publish_lifecycle("waiting", "Model ready. Waiting for the first finalized prediction.")
            countdown(5, "TRAINING COMPLETE. The region was EMPTY in the last calibration phase.\n"
                      "Keep the operator/chair/boards fixed and test EMPTY, SITTING and WALKING.")
            if dashboard_server:
                dashboard_server.publish_lifecycle("live", "Live recognition is active.")
            live_detect(ser, model, active, diagnostic=args.diagnostic, log_path=log_path,
                        max_seconds=args.live_seconds, multiclass_only=True,
                        prediction_publisher=(dashboard_server.publish_prediction
                                              if dashboard_server else None))
    except KeyboardInterrupt:
        print("\nStopped. Completed real recordings remain saved.")
        if dashboard_server:
            dashboard_server.publish_lifecycle("stopped", "Recognition was stopped by the operator.")
    except (CsiConnectionError, serial.SerialException, OSError, ValueError, RuntimeError) as exc:
        if dashboard_server:
            dashboard_server.publish_lifecycle("error", str(exc))
        raise SystemExit(f"\nCSI HAR ERROR: {exc}") from None
    finally:
        if ser is not None:
            ser.close()
            print("Serial port closed.")
        if dashboard_server is not None:
            dashboard_server.stop()


if __name__ == "__main__":
    main()
