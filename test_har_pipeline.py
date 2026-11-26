"""Tests for split/mapping/smoothing logic and features on an actual CSI capture.

Probability vectors below test state logic only. No synthetic CSI or labelled
training samples are generated, and these tests do not measure HAR accuracy.
"""
import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import iota_csi_4class_har as har
import csi_serial
import guided_har_check
import calibrate_har_blocks


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class SerialFixture:
    def __init__(self, clock, chunks):
        self.clock = clock
        self.chunks = iter(chunks)
        self.reset_called = False
        self.closed = False

    def reset_input_buffer(self):
        self.reset_called = True

    def readline(self):
        delay, line = next(self.chunks, (0.25, b""))
        self.clock.value += delay
        return line

    def close(self):
        self.closed = True


class StreamFreshnessTests(unittest.TestCase):
    def actual_csi_line(self):
        path = Path(".build/powerbank_2m_30s.txt")
        if not path.exists():
            self.skipTest("Actual CSI fixture unavailable")
        return next(line for line in path.read_bytes().splitlines(keepends=True)
                    if line.startswith(b"CSI_DATA"))

    def test_buffered_burst_cannot_pass_sustained_stream_check(self):
        clock = Clock()
        stream = SerialFixture(clock, [(0.001, self.actual_csi_line())] * 10)
        port = SimpleNamespace(device="COM20", description="USB")
        with patch.object(csi_serial, "resolve_port", return_value=port), \
                patch.object(csi_serial.serial, "Serial", return_value=stream), \
                patch.object(csi_serial.time, "monotonic", side_effect=clock), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(csi_serial.CsiConnectionError, "no sustained live stream"):
                csi_serial.open_csi_serial("COM20", 921600, har.parse_csi_line, check_seconds=3)
        self.assertTrue(stream.reset_called)
        self.assertTrue(stream.closed)

    def test_sustained_actual_records_pass_after_input_flush(self):
        clock = Clock()
        stream = SerialFixture(clock, [(0.2, self.actual_csi_line())] * 12)
        port = SimpleNamespace(device="COM20", description="USB")
        with patch.object(csi_serial, "resolve_port", return_value=port), \
                patch.object(csi_serial.serial, "Serial", return_value=stream), \
                patch.object(csi_serial.time, "monotonic", side_effect=clock), redirect_stdout(io.StringIO()):
            result = csi_serial.open_csi_serial("COM20", 921600, har.parse_csi_line, check_seconds=3)
        self.assertIs(result, stream)
        self.assertTrue(stream.reset_called)
        self.assertFalse(stream.closed)

    def test_live_silence_reports_waiting_without_predicting_an_activity(self):
        clock = Clock()
        stream = SerialFixture(clock, [(1.0, b"")] * 6)
        output = io.StringIO()
        with patch.object(har.time, "monotonic", side_effect=clock), redirect_stdout(output):
            har.live_detect(stream, None, np.ones(62, dtype=bool), max_seconds=5)
        self.assertEqual(output.getvalue().count("WAITING FOR CSI"), 1)
        self.assertNotIn("score=", output.getvalue())

    def test_live_log_preserves_real_model_inputs_without_claiming_ground_truth(self):
        capture = Path(".build/powerbank_2m_30s.txt")
        source = Path("recordings/har_20261114_measured.npz")
        if not capture.exists() or not source.exists():
            self.skipTest("Actual CSI capture or labelled training recording unavailable")
        chunks, previous, first = [], None, None
        for line in capture.read_bytes().splitlines(keepends=True):
            if not line.startswith(b"CSI_DATA") or har.parse_csi_line(line.decode()) is None:
                continue
            timestamp = float(line.split(b",", 14)[9]) / 1e6
            first = timestamp if first is None else first
            if timestamp - first > 10:
                break
            chunks.append((0.001 if previous is None else timestamp - previous, line))
            previous = timestamp
        token = uuid.uuid4().hex
        log_path = Path(".build") / ("live_log_test_" + token + ".jsonl")
        report_path = Path(".build") / ("live_log_model_test_" + token + ".json")
        try:
            with redirect_stdout(io.StringIO()):
                collected, _ = har.load_recording(source)
                model, active, _ = har.train_baseline(collected, report_path)
                clock = Clock()
                stream = SerialFixture(clock, chunks)
                with patch.object(har.time, "monotonic", side_effect=clock):
                    har.live_detect(stream, model, active, log_path=log_path, max_seconds=11)
            events = [json.loads(line) for line in log_path.read_text().splitlines()]
            self.assertGreaterEqual(len(events), 3)
            for event in events:
                self.assertIsNone(event["ground_truth"])
                self.assertEqual(event["class_names"], ["EMPTY", "SITTING", "WALKING"])
                self.assertEqual(len(event["features"]), model.n_features_in_)
                self.assertGreaterEqual(event["packet_count"], har.MIN_PACKETS)
                expected = har.ordered_probabilities(model, np.asarray([event["features"]]))[0]
                np.testing.assert_allclose(event["probabilities"], expected, rtol=1e-6, atol=1e-6)
        finally:
            log_path.unlink(missing_ok=True)
            report_path.unlink(missing_ok=True)


class PipelineLogicTests(unittest.TestCase):
    def test_saved_session_mode_reuses_model_without_collection_or_serial_when_no_live(self):
        with patch("sys.argv", ["har", "--session", "saved_session", "--no-live"]), \
                patch.object(calibrate_har_blocks, "load_saved_session",
                             return_value=(object(), np.array([True]), {})) as load_session, \
                patch.object(har, "open_csi_serial") as open_serial, \
                patch.object(har, "collect_packets") as collect, \
                patch.object(har, "train_baseline") as fit, redirect_stdout(io.StringIO()):
            har.legacy_main()
        load_session.assert_called_once_with(Path("saved_session"), allow_partial=True)
        open_serial.assert_not_called()
        collect.assert_not_called()
        fit.assert_not_called()

    def test_incomplete_session_cannot_be_loaded_for_live_use(self):
        with patch.object(Path, "read_text", return_value=json.dumps({"complete": False})), \
                patch.object(calibrate_har_blocks, "fit_training_blocks") as fit:
            with self.assertRaisesRegex(ValueError, "complete independent validation"):
                calibrate_har_blocks.load_validated_session(Path("incomplete_session"))
            fit.assert_not_called()

    def test_normal_mode_uses_baseline_without_running_comparison(self):
        args = SimpleNamespace(compare_models=False, diagnostic=False)
        expected = (object(), np.array([True]), "baseline")
        with patch.object(har, "train_baseline", return_value=expected) as baseline, \
                patch.object(har, "train_model", side_effect=AssertionError("Comparison ran in normal mode")), \
                redirect_stdout(io.StringIO()):
            self.assertIs(har.fit_recording({}, Path("recording.npz"), args), expected)
        baseline.assert_called_once_with({}, Path("recording.3class.baseline.json"), False)

    def test_temporal_splits_share_no_packet_interval(self):
        starts = np.arange(100) * har.STRIDE_SECONDS
        plan = har.split_plan(starts)
        for earlier, later in (("fit", "calibration"), ("calibration", "validation")):
            self.assertLessEqual(starts[plan[earlier][-1]] + har.WINDOW_SECONDS,
                                 starts[plan[later][0]])
            self.assertFalse(set(plan[earlier]) & set(plan[later]))

    def test_too_short_split_fails(self):
        with self.assertRaises(RuntimeError):
            har.split_plan(np.arange(10) * 0.5)

    def test_probability_mapping_uses_model_class_order(self):
        class Reordered:
            classes_ = np.array([2, 0, 1])

            def predict_proba(self, X):
                return np.array([[0.1, 0.3, 0.6]])
        np.testing.assert_allclose(har.ordered_probabilities(Reordered(), [[0]]),
                                   [[0.3, 0.6, 0.1]])

    def test_missing_class_fails_instead_of_silently_remapping(self):
        class Missing:
            classes_ = np.array([0, 2])
        with self.assertRaises(RuntimeError):
            har.ordered_probabilities(Missing(), [[0]])

    def test_smoothing_filters_short_sitting_win_but_allows_sustained_sitting(self):
        smoother = har.PredictionSmoother(5, 3)
        walking = np.array([0.01, 0.01, 0.98])
        sitting = np.array([0.01, 0.98, 0.01])
        for _ in range(5):
            smoother.update(walking)
        raw, smooth, displayed, _ = smoother.update(sitting)
        self.assertEqual((raw, smooth, displayed), (1, 2, 2))
        for _ in range(6):
            _, _, displayed, _ = smoother.update(sitting)
        self.assertEqual(displayed, 1)
        self.assertEqual(har.PredictionSmoother(1, 1).update(sitting)[:3], (1, 1, 1))

    def test_zero_median_mass_is_handled(self):
        smoother = har.PredictionSmoother(5, 1)
        for probability in np.eye(len(har.CLASS_NAMES)):
            smoothed = smoother.update(probability)[3]
            self.assertTrue(np.isfinite(smoothed).all())
            self.assertAlmostEqual(smoothed.sum(), 1)

    def test_missing_real_class_recordings_refused(self):
        with self.assertRaisesRegex(ValueError, "Real labelled recordings"):
            har.train_model({}, "unused.json")


class RealCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capture = Path(".build/powerbank_2m_30s.txt")
        if not capture.exists():
            raise unittest.SkipTest("Local actual EMPTY capture is unavailable")
        cls.records = []
        for line in capture.read_text().splitlines():
            parsed = har.parse_csi_line(line)
            if parsed:
                parsed["time"] = int(line.split(",", 14)[9]) / 1e6
                cls.records.append(parsed)
        origin = cls.records[0]["time"]
        for record in cls.records:
            record["time"] -= origin
        cls.active = har.determine_active_subcarriers(cls.records)
        cls.groups, _, _ = har.prepare_windows(cls.records, len(cls.active))

    def test_dimensions_and_temporal_finiteness_on_real_csi(self):
        for group in self.groups:
            baseline = har.extract_features(group, self.active)
            motion = har.extract_features(group, self.active, "temporal")
            self.assertEqual(len(baseline), 4 * self.active.sum() + 15)
            self.assertEqual(len(motion), len(baseline) + 8)
            np.testing.assert_array_equal(motion[:-8], baseline)
            self.assertTrue(np.isfinite(motion).all())

    def test_baseline_features_match_original(self):
        path = Path(".build/before_classification_changes/iota_csi_4class_har.py")
        if not path.exists():
            self.skipTest("Original local source backup is unavailable")
        spec = importlib.util.spec_from_file_location("har_original_test", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        for group in self.groups:
            np.testing.assert_array_equal(har.extract_features(group, self.active),
                                          original.extract_features(group, self.active))

    def test_recording_preserves_actual_arrays_and_refuses_incomplete_three_class_training(self):
        Path(".build").mkdir(exist_ok=True)
        path = Path(".build") / ("har_archive_test_" + uuid.uuid4().hex + ".npz")
        try:
            har.save_recording({"EMPTY": self.records}, path, {})
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(json.loads(str(archive["metadata"].item()))["class_names"],
                                 ["EMPTY", "SITTING", "WALKING"])
                np.testing.assert_array_equal(archive["EMPTY_amp"],
                                              np.concatenate([r["amp"] for r in self.records]))
            with self.assertRaisesRegex(ValueError, "Incomplete recording"):
                har.load_recording(path)
            with self.assertRaises(FileExistsError):
                har.save_recording({"EMPTY": self.records}, path, {})
        finally:
            path.unlink(missing_ok=True)


class RealThreeClassTests(unittest.TestCase):
    def test_legacy_recording_excludes_standing_and_preserves_selected_real_packets(self):
        path = Path("recordings/har_20261115_080952_349448_UTC.npz")
        if not path.exists():
            self.skipTest("Actual legacy recording unavailable")
        with redirect_stdout(io.StringIO()):
            collected, _ = har.load_recording(path)
        self.assertEqual(list(collected), ["EMPTY", "SITTING", "WALKING"])
        with np.load(path, allow_pickle=False) as archive:
            self.assertGreater(len(archive["STANDING_time"]), 0)
            for name, rows in collected.items():
                self.assertEqual(len(rows), len(archive[name + "_time"]))
                np.testing.assert_array_equal(np.concatenate([r["amp"] for r in rows]),
                                              archive[name + "_amp"])
                np.testing.assert_array_equal([r["time"] for r in rows], archive[name + "_time"])
        with self.assertRaisesRegex(ValueError, "Only EMPTY"):
            har.save_recording({"STANDING": []}, ".build/must_not_save_standing.npz", {})

    def test_block_training_uses_two_actual_blocks_and_original_lr_pca(self):
        paths = [Path("recordings/har_20261114_measured.npz"),
                 Path("recordings/har_20261115_080952_349448_UTC.npz")]
        if not all(path.exists() for path in paths):
            self.skipTest("Two real calibration blocks unavailable")
        blocks = [har.load_recording(path)[0] for path in paths]
        with redirect_stdout(io.StringIO()):
            model, active, info = calibrate_har_blocks.fit_training_blocks(blocks)
        self.assertEqual(model.named_steps["classifier"].C, 0.5)
        self.assertEqual(model.named_steps["pca"].n_components, 15)
        self.assertEqual(info["fitted_rounds"], [1, 2])
        self.assertFalse(info["validation_round_used_in_fit"])
        self.assertEqual(info["feature_model_signature"], calibrate_har_blocks.profile_signature())
        self.assertEqual(info["total_windows"], sum(info["windows_by_class"].values()))
        for name in har.CLASS_NAMES:
            expected = sum(len(har.prepare_windows(block[name], len(active))[0]) for block in blocks)
            self.assertEqual(info["windows_by_class"][name], expected)

    def test_block_training_refuses_partial_or_extra_rounds(self):
        with self.assertRaisesRegex(ValueError, "Exactly two"):
            calibrate_har_blocks.fit_training_blocks([{}, {}, {}])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            calibrate_har_blocks.fit_training_blocks([{}, {}])

    def test_block_orders_preserve_all_three_real_classes(self):
        for order in calibrate_har_blocks.ROUND_ORDERS:
            self.assertEqual(sorted(order), sorted(har.CLASS_NAMES))
        self.assertNotEqual(calibrate_har_blocks.ROUND_ORDERS[0], calibrate_har_blocks.ROUND_ORDERS[1])

    def test_guided_phase_scores_actual_records_without_updating_the_model(self):
        source = Path("recordings/har_20261114_measured.npz")
        if not source.exists():
            self.skipTest("Actual four-class recording unavailable")
        collected, _ = har.load_recording(source)
        report_path = Path(".build") / ("guided_score_test_" + uuid.uuid4().hex + ".json")
        try:
            with redirect_stdout(io.StringIO()):
                model, active, _ = har.train_baseline(collected, report_path)
            coefficients = model.named_steps["classifier"].coef_.copy()
            result = guided_har_check.score_phase(collected["EMPTY"], model, active, 0)
            self.assertEqual(result["expected_activity"], "EMPTY")
            self.assertEqual(sum(result["raw_counts"].values()), result["windows"])
            self.assertEqual(np.asarray(result["probabilities"]).shape, (result["windows"], len(har.CLASS_NAMES)))
            np.testing.assert_array_equal(coefficients, model.named_steps["classifier"].coef_)
            with self.assertRaisesRegex(RuntimeError, "No usable"):
                guided_har_check.score_phase([], model, active, 0)
        finally:
            report_path.unlink(missing_ok=True)

    def test_restored_baseline_matches_original_on_actual_recording(self):
        recording = Path("recordings/har_20261114_measured.npz")
        original_path = Path(".build/before_classification_changes/iota_csi_4class_har.py")
        if not recording.exists() or not original_path.exists():
            self.skipTest("Actual recording or original source backup unavailable")
        collected, _ = har.load_recording(recording)
        spec = importlib.util.spec_from_file_location("har_rollback_reference", original_path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        original.CLASS_NAMES = har.CLASS_NAMES.copy()
        report_path = Path(".build") / ("har_baseline_test_" + uuid.uuid4().hex + ".json")
        try:
            with redirect_stdout(io.StringIO()):
                active_original = original.determine_active_subcarriers(collected["EMPTY"])
                windows = {name: original.build_windows(rows, active_original) for name, rows in collected.items()}
                # The old report hardcodes four labels; skip only that report.
                # Its actual feature extraction, splitting and estimator fit run unchanged.
                with patch.object(original, "classification_report", return_value=""):
                    original_model = original.train_model(windows)
                model, active, feature_set = har.train_baseline(collected, report_path)
            self.assertEqual(feature_set, "baseline")
            np.testing.assert_array_equal(active, active_original)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["class_names"], ["EMPTY", "SITTING", "WALKING"])
            np.testing.assert_array_equal(model.classes_, [0, 1, 2])
            for name in har.CLASS_NAMES:
                fit, validation = original.temporal_split(windows[name])
                self.assertEqual(report["counts"][name]["train"], len(fit))
                self.assertEqual(report["counts"][name]["validation"], len(validation))
                np.testing.assert_array_equal(model.predict(validation), original_model.predict(validation))
                np.testing.assert_allclose(model.predict_proba(validation), original_model.predict_proba(validation),
                                           atol=1e-8, rtol=1e-8)
        finally:
            report_path.unlink(missing_ok=True)

    def test_matched_model_comparison_and_constraints_on_actual_labelled_recording(self):
        recording = Path("recordings/har_20261114_measured.npz")
        if not recording.exists():
            self.skipTest("Actual guided four-class recording is unavailable")
        collected, _ = har.load_recording(recording)
        report_path = Path(".build") / ("har_comparison_test_" + uuid.uuid4().hex + ".json")
        try:
            with redirect_stdout(io.StringIO()):
                model, active, features, candidates = har.compare_models(
                    collected, report_path, return_candidates=True,
                    classifier_choice="lr", pca_choice="off")
            report = json.loads(report_path.read_text())
            self.assertEqual(report["class_names"], har.CLASS_NAMES)
            self.assertEqual(report["selection_constraints"], {"classifier": "lr", "pca": "off"})
            selected = next(row for row in report["results"] if row["name"] == report["selected"])
            self.assertEqual(selected["classifier"], "LR")
            self.assertFalse(selected["pca"])
            self.assertGreaterEqual(len(candidates), 9)
            for splits in report["splits"].values():
                self.assertLessEqual(splits["fit"][-1] + har.WINDOW_SECONDS, splits["calibration"][0])
                self.assertLessEqual(splits["calibration"][-1] + har.WINDOW_SECONDS, splits["validation"][0])
            groups, _, _ = har.prepare_windows(collected["WALKING"], len(active))
            vector = har.extract_features(groups[0], active, features)
            probabilities = har.ordered_probabilities(model, vector.reshape(1, -1))
            self.assertEqual(probabilities.shape, (1, len(har.CLASS_NAMES)))
            self.assertAlmostEqual(probabilities.sum(), 1)
        finally:
            report_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
