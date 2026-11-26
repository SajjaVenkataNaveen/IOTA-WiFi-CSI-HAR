"""Four-phase protocol checks using real recorded packets; not live accuracy claims."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import numpy as np
from sklearn.linear_model import LogisticRegression
import iota_csi_4class_har as har
from test_har_pipeline import Clock, SerialFixture


class FourPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path('recordings/reference_3class_20261124_143453_456720_UTC')
        if not cls.source.exists():
            raise unittest.SkipTest('Actual archived class captures unavailable')
        source_phases = {'EMPTY_BEFORE': 'phase_01_EMPTY_STILL.npz',
                         'SITTING': 'phase_03_SITTING.npz', 'WALKING': 'phase_04_WALKING.npz',
                         'EMPTY_AFTER': 'phase_06_EMPTY_AFTER_OCCUPANCY.npz'}
        cls.records = {}
        for name, label, _, _ in har.FOUR_PHASES:
            data, _ = har.load_recording(cls.source / source_phases[name], require_all=False)
            cls.records[name] = data[label]
        with redirect_stdout(io.StringIO()):
            cls.model, cls.active, cls.report = har.train_model(cls.records)

    def test_exact_requested_phase_order_durations_and_labels(self):
        self.assertEqual([(n, l, s) for n, l, s, _ in har.FOUR_PHASES],
                         [('EMPTY_BEFORE', 'EMPTY', 30), ('SITTING', 'SITTING', 50),
                          ('WALKING', 'WALKING', 50), ('EMPTY_AFTER', 'EMPTY', 30)])
        self.assertEqual(har.CLASS_NAMES, ['EMPTY', 'SITTING', 'WALKING'])

    def test_old_presence_plus_activity_pipelines_and_both_empty_blocks(self):
        self.assertIsInstance(self.model, har.ReferenceModel)
        self.assertEqual(list(self.model.presence.named_steps), ['scaler', 'pca', 'classifier'])
        self.assertEqual(list(self.model.activity.named_steps), ['scaler', 'pca', 'classifier'])
        self.assertIsInstance(self.model.presence.named_steps['classifier'], LogisticRegression)
        self.assertIsInstance(self.model.activity.named_steps['classifier'], LogisticRegression)
        np.testing.assert_array_equal(self.model.classes_, [0, 1, 2])
        self.assertEqual(self.model.presence.named_steps['classifier'].class_weight, 'balanced')
        self.assertEqual(self.model.enter_threshold, self.model.threshold)
        self.assertEqual(self.model.exit_threshold, self.model.threshold)
        self.assertEqual(self.report['class_windows']['EMPTY'],
                         self.report['phase_counts']['EMPTY_BEFORE']['windows'] +
                         self.report['phase_counts']['EMPTY_AFTER']['windows'])
        self.assertEqual(np.asarray(self.report['confusion_matrix']).shape, (3, 3))
        self.assertTrue(all(n > 0 for n in self.report['training_counts']))
        self.assertTrue(all(n > 0 for n in self.report['validation_counts']))

    def test_phase_boundaries_and_training_only_scaler_mask(self):
        fit_matrices = []
        expected_mask_ids = set()
        for name, label, _, _ in har.FOUR_PHASES:
            info = self.report['phase_counts'][name]
            self.assertLessEqual(info['last_train_window_end'], info['first_validation_window_start'])
            X, starts = har.build_windows(self.records[name], self.active,
                                          return_starts=True, enforce_coverage=True)
            fit_matrices.append(X[np.isin(starts, info['fit_starts'])])
            if label == 'EMPTY':
                expected_mask_ids.update(id(r) for r in self.records[name] if r['time'] < info['last_train_window_end'])
        np.testing.assert_allclose(self.model.presence.named_steps['scaler'].mean_, np.vstack(fit_matrices).mean(0, dtype=np.float64))
        original = har.determine_active_subcarriers
        with patch.object(har, 'determine_active_subcarriers', wraps=original) as mask, redirect_stdout(io.StringIO()):
            har.train_model(self.records)
        self.assertEqual({id(r) for r in mask.call_args.args[0]}, expected_mask_ids)

    def test_model_rejects_a_different_carrier_mask_even_if_feature_count_is_unchanged(self):
        wrong = self.active.copy()
        on, off = np.flatnonzero(wrong), np.flatnonzero(~wrong)
        wrong[on[0]], wrong[off[0]] = False, True
        self.assertEqual(wrong.sum(), self.active.sum())
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            har.validate_model_input(self.model, wrong)

    def test_missing_short_invalid_or_inconsistent_data_is_refused(self):
        incomplete = dict(self.records); incomplete.pop('WALKING')
        with self.assertRaisesRegex(ValueError, 'all four phases'):
            har.train_model(incomplete)
        short = dict(self.records); short['SITTING'] = short['SITTING'][:100]
        with self.assertRaisesRegex(ValueError, 'packets'):
            har.train_model(short)
        invalid = dict(self.records)
        invalid['SITTING'] = list(self.records['SITTING'])
        invalid['SITTING'][0] = {**invalid['SITTING'][0], 'rssi': float('nan')}
        with self.assertRaisesRegex(ValueError, 'invalid CSI'):
            har.train_model(invalid)
        invalid['SITTING'] = list(self.records['SITTING'])
        for index in range(10):
            invalid['SITTING'][index] = {**invalid['SITTING'][index], 'amp': np.zeros(4)}
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            har.train_model(invalid)

    def test_one_isolated_truncated_packet_does_not_waste_calibration(self):
        records = dict(self.records)
        records['EMPTY_AFTER'] = list(self.records['EMPTY_AFTER'])
        records['EMPTY_AFTER'][0] = {
            **records['EMPTY_AFTER'][0],
            'amp': records['EMPTY_AFTER'][0]['amp'][:-8],
        }
        with redirect_stdout(io.StringIO()) as output:
            model, active, report = har.train_model(records)
        self.assertIsInstance(model, har.ReferenceModel)
        self.assertEqual(len(active), len(self.records['EMPTY_AFTER'][1]['amp']))
        self.assertIn('ignoring 1 isolated truncated CSI packet', output.getvalue())
        self.assertEqual(report['class_names'], ['EMPTY', 'SITTING', 'WALKING'])

    def test_bad_per_class_calibration_is_rejected_before_live_use(self):
        bad = dict(self.records)
        bad['SITTING'] = self.records['WALKING']
        with self.assertRaisesRegex(RuntimeError, 'Calibration rejected'):
            with redirect_stdout(io.StringIO()):
                har.train_model(bad)

    def test_default_cli_is_automatic_four_phase_without_saved_reuse_or_online(self):
        ser = SimpleNamespace(close=Mock())
        args = ['har', '--port', 'COM20', '--collect-only', '--recording', '.build/not_created_by_cli_mock']
        with patch('sys.argv', args), patch.object(har, 'open_csi_serial', return_value=ser), \
                patch.object(har, 'collect_four_phase_session', return_value=self.records) as collect, \
                patch.object(har, 'remembered_reference_session', side_effect=AssertionError('silent reuse')), \
                patch.object(har, 'train_model', side_effect=AssertionError('collect only trained')), \
                redirect_stdout(io.StringIO()):
            har.main()
        self.assertEqual(collect.call_count, 1)
        ser.close.assert_called_once()

    def test_collect_save_reload_real_arrays_and_detect_tampering(self):
        folder = Path('.build') / ('four_phase_roundtrip_' + uuid.uuid4().hex)
        # The archived S/W examples are shorter than the newly requested 50s.
        # This isolated fixture uses their actual durations; it does not claim
        # that the new four-phase hardware collection has been performed.
        fixture_phases = [(n, l, int(round(self.records[n][-1]['time'])), message)
                          for n, l, _, message in har.FOUR_PHASES]
        def real_packets(ser, seconds, name, diagnostics):
            diagnostics['fixture_source'] = str(self.source)
            return self.records[name]
        try:
            with patch.object(har, 'FOUR_PHASES', fixture_phases), patch.object(har, 'countdown'), \
                    patch.object(har, 'collect_packets', side_effect=real_packets), redirect_stdout(io.StringIO()):
                har.collect_four_phase_session(object(), folder)
                restored = har.load_four_phase_session(folder)
                for name in restored:
                    np.testing.assert_array_equal(np.concatenate([r['amp'] for r in restored[name]]),
                                                  np.concatenate([r['amp'] for r in self.records[name]]))
                first = folder / 'phase_01_EMPTY_BEFORE.npz'
                with first.open('ab') as stream:
                    stream.write(b'integrity-test')
                with self.assertRaisesRegex(ValueError, 'data changed'):
                    har.load_four_phase_session(folder)
        finally:
            self.assertEqual(folder.resolve().parent, Path('.build').resolve())
            if folder.exists():
                for path in folder.iterdir():
                    if path.is_file():
                        path.unlink()
                folder.rmdir()

    def test_resume_reuses_verified_prefix_and_collects_only_missing_phases(self):
        folder = Path('.build') / ('four_phase_resume_' + uuid.uuid4().hex)
        fixture_phases = [(n, l, int(round(self.records[n][-1]['time'])), message)
                          for n, l, _, message in har.FOUR_PHASES]
        calls = []
        def actual_rows(ser, seconds, name, diagnostics):
            calls.append(name)
            return self.records[name]
        try:
            with patch.object(har, 'FOUR_PHASES', fixture_phases), patch.object(har, 'countdown'), \
                    patch.object(har, 'collect_packets', side_effect=actual_rows), redirect_stdout(io.StringIO()):
                folder.mkdir(parents=True)
                manifest = {'format': har.FOUR_PHASE_FORMAT, 'class_names': har.CLASS_NAMES,
                            'collection_complete': False, 'phases': []}
                first_path = folder / 'phase_01_EMPTY_BEFORE.npz'
                har.save_recording({'EMPTY': self.records['EMPTY_BEFORE']}, first_path, {'phase': 'EMPTY_BEFORE'})
                manifest['phases'].append({'name': 'EMPTY_BEFORE', 'label': 'EMPTY',
                    'requested_seconds': fixture_phases[0][2], 'file': first_path.name,
                    'packets': len(self.records['EMPTY_BEFORE']),
                    'sha256': __import__('hashlib').sha256(first_path.read_bytes()).hexdigest()})
                (folder / 'three_class_session.json').write_text(json.dumps(manifest), encoding='utf-8')
                restored = har.collect_four_phase_session(object(), folder, resume=True)
                self.assertEqual(calls, ['SITTING', 'WALKING', 'EMPTY_AFTER'])
                self.assertEqual(set(restored), {'EMPTY_BEFORE', 'SITTING', 'WALKING', 'EMPTY_AFTER'})
                self.assertTrue(json.loads((folder / 'three_class_session.json').read_text())['collection_complete'])
        finally:
            if folder.exists():
                for path in folder.iterdir():
                    path.unlink()
                folder.rmdir()

    def test_all_three_smoothed_transitions_are_possible(self):
        smoother = har.PredictionSmoother()
        for expected in (0, 1, 0, 2, 0):
            probability = np.full(3, .01); probability[expected] = .98
            for _ in range(10):
                _, _, state, _ = smoother.update(probability)
            self.assertEqual(state, expected)

    def test_live_replay_prints_only_the_three_activity_labels_and_model_scores(self):
        source = Path('.build/powerbank_2m_30s.txt')
        if not source.exists():
            self.skipTest('Actual raw packet capture unavailable')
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
        clock = Clock()
        output = io.StringIO()
        published = []
        with patch.object(har.time, 'monotonic', side_effect=clock), redirect_stdout(output):
            har.live_detect(SerialFixture(clock, chunks), self.model, self.active,
                            multiclass_only=True, max_seconds=11,
                            prediction_publisher=lambda activity, confidence, probabilities:
                            published.append((activity, confidence, probabilities)))
        text = output.getvalue()
        self.assertIn('PREDICTED ACTIVITY:', text)
        self.assertIn('model scores', text)
        self.assertTrue(published)
        for activity, confidence, probabilities in published:
            self.assertIn(f'PREDICTED ACTIVITY: {activity}', text)
            self.assertIn(activity, ('EMPTY', 'SITTING', 'WALKING'))
            self.assertAlmostEqual(confidence, probabilities[activity])
            self.assertEqual(set(probabilities), {'EMPTY', 'SITTING', 'WALKING'})
        for forbidden in ('STANDING', 'OCCUPIED', 'UNCALIBRATED', 'STARTING'):
            self.assertNotIn(forbidden, text)

    def test_guided_test_uses_real_recorded_samples_without_updating_the_model(self):
        folder = Path('.build') / ('four_phase_guided_' + uuid.uuid4().hex)
        folder.mkdir()
        labels = {'EMPTY': self.records['EMPTY_AFTER'], 'SITTING': self.records['SITTING'],
                  'WALKING': self.records['WALKING']}
        presence_weights = self.model.presence.named_steps['classifier'].coef_.copy()
        activity_weights = self.model.activity.named_steps['classifier'].coef_.copy()
        scaler = self.model.presence.named_steps['scaler'].mean_.copy()
        def actual_rows(ser, seconds, phase, diagnostics):
            return labels[phase.split('_', 2)[2]]
        try:
            with patch.object(har, 'countdown'), patch.object(har, 'collect_packets', side_effect=actual_rows), \
                    redirect_stdout(io.StringIO()):
                result = har.guided_four_phase_validation(object(), self.model, self.active, folder)
            self.assertTrue(result['complete'])
            self.assertFalse(result['test_data_used_for_training'])
            self.assertEqual([s['expected_activity'] for s in result['steps']],
                             ['EMPTY', 'SITTING', 'EMPTY', 'WALKING', 'EMPTY'])
            np.testing.assert_array_equal(presence_weights, self.model.presence.named_steps['classifier'].coef_)
            np.testing.assert_array_equal(activity_weights, self.model.activity.named_steps['classifier'].coef_)
            np.testing.assert_array_equal(scaler, self.model.presence.named_steps['scaler'].mean_)
        finally:
            self.assertEqual(folder.resolve().parent, Path('.build').resolve())
            for subfolder in folder.iterdir():
                self.assertTrue(subfolder.resolve().is_relative_to(folder.resolve()))
                for path in subfolder.iterdir():
                    path.unlink()
                subfolder.rmdir()
            folder.rmdir()


if __name__ == '__main__':
    unittest.main()
