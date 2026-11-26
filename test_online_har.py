"""Online learning timing and persistence on actual recorded CSI features."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import iota_csi_4class_har as har
from online_har import OnlineLearner, console_keys
from test_har_pipeline import Clock, SerialFixture


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path('recordings/reference_3class_20261124_143453_456720_UTC')
        cls.failure = Path('recordings/live_20261124_151040_789371_UTC.jsonl')
        if not cls.folder.exists() or not cls.failure.exists():
            raise unittest.SkipTest('Actual calibration and user-confirmed EMPTY failure unavailable')
        with redirect_stdout(io.StringIO()):
            cls.base, cls.active, _ = har.load_reference_session(cls.folder)
        cls.events = [json.loads(line) for line in cls.failure.read_text().splitlines()]

    def learner(self, **kwargs):
        return OnlineLearner(self.base, self.active, key_reader=lambda: [], restore=False, **kwargs)

    def replay(self, learner):
        smoother = learner.model.make_smoother()
        result = []
        for event in self.events:
            end = event['time_monotonic']
            start = end - har.WINDOW_SECONDS
            feature = np.asarray(event['features'], dtype=np.float32)
            decision = har.classify_live_window(learner.model, smoother, feature)
            result.append((learner.version, decision))
            learner.observe_prediction(feature, start, end, decision)
        return result

    def label_before_stream(self, learner):
        with redirect_stdout(io.StringIO()):
            learner.set_label(0, self.events[0]['time_monotonic'] - har.WINDOW_SECONDS - .001)

    def test_no_label_never_updates_and_advisory_distance_does_not_block_predictions(self):
        learner = self.learner()
        before = learner.model.model.presence.named_steps['classifier'].coef_.copy()
        results = self.replay(learner)
        self.assertEqual(learner.updates_this_run, 0)
        self.assertEqual(learner.trained_windows_this_run, 0)
        self.assertEqual(len(learner.pending), 0)
        self.assertTrue(all(not decision['input_rejected'] for _, decision in results))
        self.assertTrue(all(decision['displayed'] != 'UNCALIBRATED' for _, decision in results))
        np.testing.assert_array_equal(before, learner.model.model.presence.named_steps['classifier'].coef_)

    def test_nonblocking_keyboard_controls_labels_freezing_and_quit(self):
        learner = self.learner()
        learner.key_reader = lambda: ['E', 'f', 'S', 'q']
        with redirect_stdout(io.StringIO()):
            learner.poll_keys(100)
        self.assertEqual(learner.current_label, 1)
        self.assertFalse(learner.learning)
        self.assertTrue(learner.stop_requested)
        self.assertEqual(learner.updates_this_run, 0)

    @unittest.skipUnless(__import__('os').name == 'nt', 'Windows console controls')
    def test_windows_console_keys_are_read_without_enter(self):
        with patch('msvcrt.kbhit', side_effect=[True, True, False]), \
                patch('msvcrt.getwch', side_effect=['E', 's']):
            self.assertEqual(console_keys(), ['E', 's'])

    def test_label_does_not_force_prediction_and_updates_never_overlap_current_test_window(self):
        learner = self.learner()
        self.label_before_stream(learner)
        baseline = self.base.presence.named_steps['classifier'].coef_.copy()
        results = self.replay(learner)
        self.assertEqual(results[0][1]['raw_id'], 2)  # actual initial WALKING error, despite label E
        self.assertEqual(results[0][0], 0)
        self.assertGreater(learner.updates_this_run, 0)
        self.assertGreater(learner.trained_windows_this_run, 0)
        for update in learner.training_audit:
            self.assertTrue(all(end < update['prediction_window_start'] for end in update['training_window_ends']))
        samples = sorted(learner._samples(), key=lambda s: s['start'])
        self.assertTrue(all(left['end'] < right['start'] for left, right in zip(samples, samples[1:])))
        self.assertEqual(int(learner.metrics['learning'].sum()), len(self.events))
        np.testing.assert_array_equal(baseline, self.base.presence.named_steps['classifier'].coef_)

    def test_transition_windows_are_not_assigned_a_training_label(self):
        learner = self.learner()
        with redirect_stdout(io.StringIO()):
            learner.set_label(0, 10)
            learner.set_label(1, 15)
        self.assertIsNone(learner.label_for_window(9, 11))
        self.assertEqual(learner.label_for_window(11, 14), 0)
        self.assertIsNone(learner.label_for_window(14, 16))
        self.assertEqual(learner.label_for_window(16, 18), 1)

    def test_freezing_keeps_labelled_testing_without_model_updates(self):
        learner = self.learner()
        self.label_before_stream(learner)
        with redirect_stdout(io.StringIO()):
            learner.handle_key('f', self.events[0]['time_monotonic'] - 1)
        self.replay(learner)
        self.assertEqual(learner.version, 0)
        self.assertEqual(learner.updates_this_run, 0)
        self.assertEqual(int(learner.metrics['frozen'].sum()), len(self.events))
        self.assertEqual(int(learner.metrics['learning'].sum()), 0)

    def test_label_clear_and_stream_gap_cancel_pending_supervision(self):
        learner = self.learner()
        self.label_before_stream(learner)
        event = self.events[0]
        feature = np.asarray(event['features'])
        end = event['time_monotonic']
        decision = har.classify_live_window(learner.model, learner.model.make_smoother(), feature)
        learner.observe_prediction(feature, end - 2, end, decision)
        self.assertGreater(len(learner.pending), 0)
        with redirect_stdout(io.StringIO()):
            learner.handle_key('p', end + .01)
        self.assertIsNone(learner.current_label)
        self.assertFalse(learner.pending)
        with redirect_stdout(io.StringIO()):
            learner.set_label(2, end + 1)
            learner.on_stream_gap(end + 2)
        self.assertIsNone(learner.current_label)

    def test_bounded_real_history_saves_and_reloads_without_restoring_a_current_label(self):
        path = Path('.build') / ('online_state_test_' + uuid.uuid4().hex + '.npz')
        try:
            learner = self.learner(state_path=path, per_class_limit=2)
            self.label_before_stream(learner)
            self.replay(learner)
            self.assertLessEqual(len(learner.recent[0]), 2)
            self.assertTrue(path.exists())
            restored = OnlineLearner(self.base, self.active, state_path=path,
                                     key_reader=lambda: [], per_class_limit=2)
            self.assertIsNone(restored.current_label)
            self.assertEqual(restored.version, learner.version)
            X = np.asarray([event['features'] for event in self.events])
            np.testing.assert_allclose(restored.model.predict_proba(X), learner.model.predict_proba(X), atol=1e-8)
            with np.load(path, allow_pickle=False) as archive:
                self.assertTrue(np.all(archive['labels'] == 0))
                self.assertEqual(len(archive['features']), len(learner.recent[0]))
                arrays = {key: archive[key].copy() for key in archive.files}
            metadata = json.loads(str(arrays['metadata'].item()))
            metadata['label_source'] = 'model_prediction'
            arrays['metadata'] = np.asarray(json.dumps(metadata))
            with path.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
            with self.assertRaisesRegex(ValueError, 'operator-labelled'):
                OnlineLearner(self.base, self.active, state_path=path, key_reader=lambda: [])
        finally:
            path.unlink(missing_ok=True)
            path.with_name(path.name + '.tmp').unlink(missing_ok=True)

    def test_live_wiring_logs_no_ground_truth_or_updates_when_no_keys_are_pressed(self):
        source = Path('.build/powerbank_2m_30s.txt')
        if not source.exists():
            self.skipTest('Actual raw CSI packet fixture unavailable')
        chunks, previous, first = [], None, None
        for line in source.read_bytes().splitlines(keepends=True):
            if not line.startswith(b'CSI_DATA') or har.parse_csi_line(line.decode()) is None:
                continue
            timestamp = float(line.split(b',', 14)[9]) / 1e6
            first = timestamp if first is None else first
            if timestamp - first > 10:
                break
            chunks.append((.001 if previous is None else timestamp - previous, line))
            previous = timestamp
        token = uuid.uuid4().hex
        log = Path('.build') / ('online_live_test_' + token + '.jsonl')
        state = Path('.build') / ('online_live_state_' + token + '.npz')
        args = SimpleNamespace(online=True, online_state=state, live_log=log, live_seconds=11,
                               smooth_count=5, confirm_windows=3, diagnostic=False)
        clock = Clock()
        stream = SerialFixture(clock, chunks)
        try:
            with patch('online_har.console_keys', return_value=[]), \
                    patch.object(har.time, 'monotonic', side_effect=clock), redirect_stdout(io.StringIO()):
                har.run_live(stream, args, self.base, self.active)
            events = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertGreater(len(events), 0)
            self.assertTrue(all(event['ground_truth'] is None for event in events))
            self.assertTrue(all(event['model_version'] == 0 for event in events))
            self.assertTrue(all(not event['input_rejected'] for event in events))
            self.assertFalse(state.exists())
            self.assertTrue(log.with_suffix('.labels.jsonl').exists())
        finally:
            log.unlink(missing_ok=True)
            log.with_suffix('.labels.jsonl').unlink(missing_ok=True)
            state.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
