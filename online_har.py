"""Supervised live updates from operator labels, with predict-before-learn timing."""
from collections import Counter, deque
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import iota_csi_4class_har as har


def reference_arrays(folder, active):
    """Recover only the original fitting prefixes, never calibration holdouts."""
    folder = Path(folder)
    manifest = json.loads((folder / 'reference_session.json').read_text(encoding='utf-8'))
    fit_X, fit_y, val_X = [], [], []
    for phase in manifest['phases']:
        source = folder / phase['file']
        if hashlib.sha256(source.read_bytes()).hexdigest() != phase['sha256']:
            raise ValueError('A seed recording changed after calibration')
        captured, _ = har.load_recording(source, require_all=False)
        groups, _, _ = har.prepare_windows(captured[phase['label']], len(active))
        X = np.stack([har.extract_features(g, active) for g in groups])
        fit, validation = har.temporal_split(np.arange(len(X)), train_fraction=0.65)
        fit_X.append(X[fit])
        fit_y.extend([har.CLASS_NAMES.index(phase['label'])] * len(fit))
        val_X.append(X[validation])
    return np.vstack(fit_X), np.asarray(fit_y, dtype=np.int64), np.vstack(val_X)


def console_keys():
    """Nonblocking console keys; the label operator uses the local terminal."""
    if os.name == 'nt':
        import msvcrt
        result = []
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ('\x00', '\xe0'):
                msvcrt.getwch()
            else:
                result.append(key)
        return result
    import select
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        return list(sys.stdin.readline().strip())
    return []


class OnlineModel:
    """The same two LR/PCA classifiers, refitted on trusted past inputs only."""
    strict_input_check = False
    classes_ = np.arange(3)

    def __init__(self, model):
        self.model = copy.deepcopy(model)

    @property
    def n_features_in_(self):
        return self.model.n_features_in_

    @property
    def threshold(self):
        return self.model.threshold

    @property
    def support_limit(self):
        return self.model.support_limit

    @property
    def activity_feature_set(self):
        return self.model.activity_feature_set

    @property
    def source_session(self):
        return self.model.source_session

    def input_distances(self, X):
        return self.model.input_distances(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)

    def make_smoother(self, smooth_count=5, confirmations=3):
        return self.model.make_smoother(smooth_count, confirmations)


class OnlineLearner:
    def __init__(self, model, active, *, state_path=None, event_path=None,
                 key_reader=None, per_class_limit=48, restore=True):
        self.model = OnlineModel(model)
        self.active = np.asarray(active, dtype=bool)
        self.seed_X, self.seed_y, self.validation_X = reference_arrays(model.source_session, active)
        scaled = model.presence.named_steps['scaler'].transform(self.seed_X)
        if not np.allclose(scaled, model.support_reference, atol=1e-5, rtol=1e-5):
            raise ValueError('Seed features do not match the loaded presence model')
        self.recent = {i: deque(maxlen=per_class_limit) for i in range(3)}
        self.pending = deque()
        self.labels = [(float('-inf'), None)]
        self.current_label = None
        self.learning = True
        self.stop_requested = False
        self.key_reader = console_keys if key_reader is None else key_reader
        self.version = 0
        self.updates_this_run = 0
        self.trained_windows_this_run = 0
        self.last_training_end = None
        self.training_audit = []
        self.metrics = {mode: np.zeros((3, 3), dtype=np.int64) for mode in ('learning', 'frozen')}
        self.display_metrics = {mode: Counter() for mode in ('learning', 'frozen')}
        self.state_path = Path(state_path) if state_path else None
        self.event_path = Path(event_path) if event_path else None
        source = Path(model.source_session) / 'reference_session.json'
        self.identity = {'format': 'iota_supervised_online_v1',
                         'seed_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'reference_signature': har.reference_signature(),
                         'active_carriers': np.flatnonzero(active).tolist(),
                         'dimensions': int(self.seed_X.shape[1]), 'class_names': har.CLASS_NAMES}
        self.event_file = None
        if restore and self.state_path and self.state_path.exists():
            self._restore()
        if self.event_path:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            self.event_file = self.event_path.open('x', encoding='utf-8')

    def _event(self, kind, **data):
        if self.event_file:
            self.event_file.write(json.dumps({'event': kind,
                'time_utc': datetime.now(timezone.utc).isoformat(), **data}) + '\n')
            self.event_file.flush()

    def poll_keys(self, now):
        for key in self.key_reader():
            self.handle_key(key, now)

    def handle_key(self, key, now):
        key = key.lower()
        if key in {'e', 's', 'w'}:
            self.set_label({'e': 0, 's': 1, 'w': 2}[key], now)
        elif key == 'p':
            self.set_label(None, now)
            self.pending.clear()
            print('Label cleared: predictions continue without labelled updates.', flush=True)
        elif key == 'f':
            self.learning = not self.learning
            if not self.learning:
                self.pending.clear()
            self._event('learning_mode', enabled=self.learning, time_monotonic=now)
            print('Learning ' + ('ON.' if self.learning else 'FROZEN: labels score predictions but do not train.'), flush=True)
        elif key == 'q':
            self.stop_requested = True
        elif key == '\x03':
            raise KeyboardInterrupt

    def set_label(self, label, now):
        if label not in (None, 0, 1, 2):
            raise ValueError('Operator label must be EMPTY, SITTING, WALKING or unset')
        if label == self.current_label:
            return
        self.current_label = label
        self.labels.append((float(now), label))
        self._event('operator_label', time_monotonic=now,
                    label=None if label is None else har.CLASS_NAMES[label], source='operator_key')
        if label is not None:
            print('Operator label: ' + har.CLASS_NAMES[label] + ' (predictions are not forced).', flush=True)

    def label_for_window(self, start, end):
        label = None
        for timestamp, value in self.labels:
            if timestamp <= start:
                label = value
            elif timestamp <= end:
                return None  # mixed/transition windows are not labelled or trained
            else:
                break
        return label

    def on_stream_gap(self, now):
        self.set_label(None, now)
        self.pending.clear()
        print('CSI gap: label cleared; use E/S/W when the activity is known again.', flush=True)

    def observe_prediction(self, feature, start, end, decision):
        """Called AFTER prediction/logging; only older nonoverlapping windows update."""
        label = self.label_for_window(start, end)
        mode = 'learning' if self.learning else 'frozen'
        if label is not None:
            self.metrics[mode][label, decision['raw_id']] += 1
            self.display_metrics[mode]['labelled'] += 1
            self.display_metrics[mode]['correct'] += int(decision['state'] == label)
        self._event('prediction_before_update', window_start=start, window_end=end,
                    model_version=self.version, learning=self.learning,
                    ground_truth=None if label is None else har.CLASS_NAMES[label],
                    raw=har.CLASS_NAMES[decision['raw_id']], displayed=decision['displayed'],
                    probabilities=decision['probabilities'].tolist(), features=np.asarray(feature).tolist())
        if not self.learning:
            return
        if label is not None:
            self.pending.append({'features': np.asarray(feature, dtype=np.float32).copy(),
                                 'label': label, 'start': float(start), 'end': float(end)})
        accepted = []
        while self.pending and self.pending[0]['end'] < start - 1e-9:
            sample = self.pending.popleft()
            if self.last_training_end is not None and sample['start'] <= self.last_training_end + 1e-9:
                continue  # also avoid duplicating overlapping training windows
            self.recent[sample['label']].append(sample)
            self.last_training_end = sample['end']
            accepted.append(sample)
        if accepted:
            self._refit()
            self.version += 1
            self.updates_this_run += 1
            self.trained_windows_this_run += len(accepted)
            audit = {'prediction_window_start': start, 'time_monotonic': end,
                     'training_window_ends': [s['end'] for s in accepted], 'model_version': self.version}
            self.training_audit.append(audit)
            self._event('supervised_update', **audit)
            self.save_state()

    def _samples(self):
        return [sample for label in range(3) for sample in self.recent[label]]

    def _refit(self):
        samples = self._samples()
        if not samples:
            return
        X = np.vstack([self.seed_X, np.stack([s['features'] for s in samples])])
        y = np.r_[self.seed_y, [s['label'] for s in samples]]
        candidate = copy.deepcopy(self.model.model)
        candidate.presence.fit(X, (y != 0).astype(int))
        occupied = y != 0
        candidate.activity.fit(har.activity_inputs(X[occupied], candidate.activity_feature_set), y[occupied] - 1)
        candidate.support_reference = candidate.presence.named_steps['scaler'].transform(X).astype(np.float32)
        distances = candidate.input_distances(self.validation_X)
        candidate.support_limit = max(float(np.quantile(distances, .99) * 1.25), 1e-6)
        self.model.model = candidate

    def save_state(self):
        if self.state_path is None or not self._samples():
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        samples = self._samples()
        metadata = {**self.identity, 'model_version': self.version, 'label_source': 'operator_key',
                    'note': 'Only real operator-labelled past windows; predictions never become training labels.'}
        temporary = self.state_path.with_name(self.state_path.name + '.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata)),
                features=np.stack([s['features'] for s in samples]),
                labels=np.asarray([s['label'] for s in samples], dtype=np.int64),
                starts=np.asarray([s['start'] for s in samples]), ends=np.asarray([s['end'] for s in samples]))
        temporary.replace(self.state_path)

    def _restore(self):
        with np.load(self.state_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata'].item()))
            if any(metadata.get(key) != value for key, value in self.identity.items()):
                raise ValueError('Online state belongs to a different seed/model; choose another --online-state path')
            if metadata.get('label_source') != 'operator_key':
                raise ValueError('Online state must contain operator-labelled inputs, not predicted labels')
            X, y, starts, ends = [archive[key].copy() for key in ('features', 'labels', 'starts', 'ends')]
        n = len(y)
        if (X.shape != (n, self.seed_X.shape[1]) or y.shape != (n,)
                or not np.issubdtype(y.dtype, np.integer) or not np.isin(y, [0, 1, 2]).all()
                or starts.shape != (n,) or ends.shape != (n,)
                or not all(np.isfinite(a).all() for a in (X, starts, ends))
                or np.any(ends <= starts)):
            raise ValueError('Invalid online state arrays')
        for x, label, start, end in zip(X, y, starts, ends):
            self.recent[int(label)].append({'features': x.astype(np.float32), 'label': int(label),
                                             'start': float(start), 'end': float(end)})
        self.version = int(metadata.get('model_version', 0))
        self._refit()

    def summary(self):
        return {'model_version': self.version, 'updates_this_run': self.updates_this_run,
                'trained_windows_this_run': self.trained_windows_this_run,
                'learning_raw_confusion': self.metrics['learning'].tolist(),
                'frozen_raw_confusion': self.metrics['frozen'].tolist(),
                'display_counts': {mode: dict(value) for mode, value in self.display_metrics.items()},
                'note': 'Predict-before-update counts from operator labels; overlapping prediction windows are correlated.'}

    def close(self):
        self.save_state()
        result = self.summary()
        self._event('summary', **result)
        if self.event_file:
            self.event_file.close()
            self.event_file = None
        print(f"Online updates this run: {self.updates_this_run}; real labelled training windows: {self.trained_windows_this_run}.")
        for mode, matrix in self.metrics.items():
            total = int(matrix.sum())
            if total:
                print(f"{mode.capitalize()} predict-before-update: {int(np.trace(matrix))}/{total} raw windows correct (operator labels).")
                print('  ' + ' | '.join(f"{name}={int(matrix[i,i])}/{int(matrix[i].sum())}"
                                        for i, name in enumerate(har.CLASS_NAMES)))
        if self.state_path and self._samples():
            print('Saved supervised online state:', self.state_path)
