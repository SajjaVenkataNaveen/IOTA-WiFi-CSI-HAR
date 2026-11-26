"""Reference-pipeline logic and real-archive round trips; not live accuracy tests."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import numpy as np
import iota_csi_4class_har as har


class ReferenceLogicTests(unittest.TestCase):
    def test_presence_and_activity_probabilities_have_the_correct_three_class_mapping(self):
        # Probability fixtures test arithmetic only; no CSI samples are generated.
        presence = SimpleNamespace(n_features_in_=1,
            predict_proba=lambda X: np.array([[0.8, 0.2], [0.1, 0.9]]))
        activity = SimpleNamespace(predict_proba=lambda X: np.array([[0.75, 0.25], [0.2, 0.8]]))
        model = har.ReferenceModel(presence, activity, 0.5)
        np.testing.assert_allclose(model.predict_proba([[0], [1]]), [[0.8, 0.15, 0.05], [0.1, 0.18, 0.72]])
        np.testing.assert_array_equal(model.predict([[0], [1]]), [0, 2])
        self.assertEqual(model.enter_threshold, 0.5)
        self.assertEqual(model.exit_threshold, 0.5)

    def test_binary_hysteresis_can_enter_both_activities_and_return_to_empty(self):
        smoother = har.ReferenceSmoother(0.5)
        empty = np.array([0.98, 0.01, 0.01])
        sitting = np.array([0.01, 0.98, 0.01])
        walking = np.array([0.01, 0.01, 0.98])
        self.assertIsNone(smoother.state)
        for _ in range(10):
            smoother.update(empty)
        self.assertEqual(smoother.state, 0)
        smoother.update(sitting)
        self.assertEqual(smoother.state, 0)  # a single transient cannot enter
        for _ in range(10):
            smoother.update(sitting)
        self.assertEqual(smoother.state, 1)
        for _ in range(10):
            smoother.update(walking)
        self.assertEqual(smoother.state, 2)
        smoother.update(empty)
        self.assertEqual(smoother.state, 2)  # a single transient cannot exit
        for _ in range(10):
            smoother.update(empty)
        self.assertEqual(smoother.state, 0)

    def test_activity_changes_do_not_reduce_smoothed_presence_probability(self):
        smoother = har.ReferenceSmoother(0.5)
        for p in ([0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0]):
            smoothed = smoother.update(p)[3]
            self.assertAlmostEqual(smoothed[1:].sum(), 1)
            self.assertAlmostEqual(smoothed.sum(), 1)

    def test_empty_evidence_cannot_leave_an_occupied_state_latched_forever(self):
        smoother = har.ReferenceSmoother(0.5)
        for _ in range(10):
            smoother.update([0.01, 0.98, 0.01])
        self.assertEqual(smoother.state, 1)
        for _ in range(10):
            smoother.update([0.70, 0.29, 0.01])
        self.assertEqual(smoother.state, 0)

    def test_starting_only_occurs_at_startup_on_an_uninterrupted_stream(self):
        smoother = har.ReferenceSmoother(0.5)
        displayed = []
        for p in ([0.98, 0.01, 0.01], [0.01, 0.98, 0.01],
                  [0.01, 0.01, 0.98], [0.98, 0.01, 0.01]):
            for _ in range(12):
                displayed.append(smoother.update(p)[2])
        first = next(i for i, state in enumerate(displayed) if state is not None)
        self.assertTrue(all(state is not None for state in displayed[first:]))

    def test_legacy_reference_definition_is_preserved(self):
        self.assertEqual([(name, label) for name, label, _, _ in har.REFERENCE_PHASES],
                         [('EMPTY', 'EMPTY'), ('SITTING', 'SITTING'), ('WALKING', 'WALKING')])

    def test_legacy_command_keeps_its_reference_calibration(self):
        with patch('sys.argv', ['har', '--port', 'COM20']), \
                patch.object(har, 'collect_reference_session') as collect, \
                patch.object(har, 'remembered_reference_session', side_effect=AssertionError('silent reuse')), \
                patch.object(har, 'fit_recording', side_effect=AssertionError('legacy fit used')):
            har.legacy_main()
        self.assertEqual(collect.call_count, 1)
        self.assertEqual(collect.call_args.args[0].port, 'COM20')
        self.assertFalse(collect.call_args.args[0].online)
        self.assertFalse(collect.call_args.args[0].strict_input_check)


class ReferenceRealRecordingTests(unittest.TestCase):
    def test_train_reload_and_integrity_check_with_real_labelled_blocks(self):
        source = Path('recordings/har_3class_20261124_135031_981278_UTC.npz')
        if not source.exists():
            self.skipTest('Actual labelled three-class recording unavailable')
        collected, _ = har.load_recording(source)
        # These are explicitly the original class captures, not fabricated
        # operator-movement/post-occupancy recordings. The shorter protocol
        # fixture exercises collection, fitting, provenance and reload only.
        phases = [(f'SOURCE_{label}', label, 30, 'Existing real class capture') for label in har.CLASS_NAMES]
        folder = Path('.build') / ('reference_roundtrip_' + uuid.uuid4().hex)
        args = SimpleNamespace(recording=folder, port='COM20', baud=921600, collect_only=False,
                               no_live=True, diagnostic=False)
        stream = SimpleNamespace(close=Mock())
        def actual_capture(ser, seconds, phase, diagnostics):
            return collected[phase.removeprefix('SOURCE_')]
        try:
            with patch.object(har, 'REFERENCE_PHASES', phases), \
                    patch.object(har, 'ACTIVE_REFERENCE_CONFIG', folder / 'active_har_session.json'), \
                    patch.object(har, 'countdown'), \
                    patch.object(har, 'open_csi_serial', return_value=stream) as open_serial, \
                    patch.object(har, 'collect_packets', side_effect=actual_capture), \
                    redirect_stdout(io.StringIO()):
                har.collect_reference_session(args)
                stream.close.assert_called_once()
                manifest = json.loads((folder / 'reference_session.json').read_text())
                self.assertTrue(manifest['complete'])
                model, active, report = har.load_reference_session(folder)
                self.assertEqual(report['class_names'], ['EMPTY', 'SITTING', 'WALKING'])
                self.assertFalse(report['validation_is_independent'])
                for info in report['counts'].values():
                    self.assertLessEqual(info['last_fit_window_end'], info['first_validation_window_start'])
                for label in har.CLASS_NAMES:
                    groups, _, _ = har.prepare_windows(collected[label], len(active))
                    features = har.extract_features(groups[0], active).reshape(1, -1)
                    p = har.ordered_probabilities(model, features)
                    self.assertEqual(p.shape, (1, 3))
                    self.assertAlmostEqual(p.sum(), 1)
                # Reuse must fit only the saved prefixes, without serial capture.
                with patch('sys.argv', ['har', '--reuse', '--no-live']):
                    har.legacy_main()
                self.assertEqual(open_serial.call_count, 1)
                target = folder / manifest['phases'][0]['file']
                with target.open('ab') as out:
                    out.write(b'integrity-test')
                with self.assertRaisesRegex(ValueError, 'Recorded CSI changed'):
                    har.load_reference_session(folder)
        finally:
            # Only delete files in this exact, uniquely created test directory.
            self.assertEqual(folder.resolve().parent, Path('.build').resolve())
            if folder.exists():
                for path in folder.iterdir():
                    if path.is_file():
                        path.unlink()
                folder.rmdir()

    def test_missing_activity_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'all required'):
            har.train_reference_blocks([])

    def test_recorded_live_stream_has_bounded_exit_and_no_midstream_starting(self):
        folder = Path('recordings/reference_3class_20261124_143453_456720_UTC')
        live_path = Path('recordings/live_20261124_143453_456644_UTC.jsonl')
        if not folder.exists() or not live_path.exists():
            self.skipTest('Actual reported live run unavailable')
        with redirect_stdout(io.StringIO()):
            model, active, report = har.load_reference_session(folder)
        self.assertEqual(len(har.REFERENCE_PHASES), 3)
        self.assertEqual(len(report['counts']), 6)  # old captures remain usable
        self.assertEqual(set(report['counts_by_class']), set(har.CLASS_NAMES))
        smoother = model.make_smoother()
        started = False
        empty_evidence = 0
        observed_exits = 0
        for line in live_path.read_text().splitlines():
            event = json.loads(line)
            _, _, state, smoothed = smoother.update(event['probabilities'])
            if started:
                self.assertIsNotNone(state)
            started |= state is not None
            empty_evidence = empty_evidence + 1 if smoothed[1:].sum() < model.threshold else 0
            if empty_evidence >= 5:
                self.assertEqual(state, 0)
                observed_exits += 1
        self.assertGreater(observed_exits, 0)

    def test_confirmed_empty_failure_is_rejected_without_fitting_its_test_windows(self):
        folder = Path('recordings/reference_3class_20261124_143453_456720_UTC')
        live_path = Path('recordings/live_20261124_151040_789371_UTC.jsonl')
        if not folder.exists() or not live_path.exists():
            self.skipTest('Actual user-confirmed EMPTY failure unavailable')
        with redirect_stdout(io.StringIO()):
            model, active, report = har.load_reference_session(folder)
        self.assertEqual(report['calibration_supported_windows'], report['calibration_validation_windows'])
        model.strict_input_check = True  # strict rejection is now an explicit diagnostic option
        before = model.presence.named_steps['classifier'].coef_.copy()
        support = model.support_reference.copy()
        events = [json.loads(line) for line in live_path.read_text().splitlines()]
        smoother = model.make_smoother()
        self.assertEqual(len(events), 16)
        for event in events:
            decision = har.classify_live_window(model, smoother, np.asarray(event['features']))
            self.assertFalse(decision['input_supported'])
            self.assertEqual(decision['displayed'], 'UNCALIBRATED')
            self.assertEqual(decision['raw_id'], 2)  # preserve the actual failing model output in diagnostics
            self.assertIsNone(decision['smoothed'])
            self.assertGreater(decision['input_distance'], decision['input_limit'])
        np.testing.assert_array_equal(before, model.presence.named_steps['classifier'].coef_)
        np.testing.assert_array_equal(support, model.support_reference)


if __name__ == '__main__':
    unittest.main()
