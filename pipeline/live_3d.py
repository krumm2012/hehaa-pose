"""Single-producer, single-slot preview. Never enqueue images or wait for geometry."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time

SCHEMA = 'tennis.live-3d.v1'
MAX_AGE_MS = 750


def _write_latest(path, packet):
    encoded = json.dumps(packet, allow_nan=False, separators=(',', ':'))
    out = tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.live-3d-', delete=False)
    try:
        with out:
            out.write(encoded)
        os.replace(out.name, path)
    except OSError:
        Path(out.name).unlink(missing_ok=True)
        raise


def _observation(row, data, size, session_id):
    """Keep only scalar fields owned by this preview, even without a journal."""
    if row is None:
        from kinematic_sequence import serialize_kinematic_views
        pose = data.get('dual_pose_res')
        views = serialize_kinematic_views(pose, all_joints=True) if pose is not None else {}
        row = dict(session_id=session_id, frame_id=data['id'], source_time=data.get('source_time'),
                   source_frame_size=size, pose_observation_coordinate_space='original_source_pixels')
    else:
        views = {v: {k: p.copy() for k, p in joints.items()}
                 for v, joints in (row.get('pose_observations') or {}).items()}
    return dict(session_id=row.get('session_id'), frame_id=data.get('id', row['frame_id']),
                source_frame_size=list(row.get('source_frame_size') or (size if not views else [])),
                source_time=dict(row.get('source_time') or {}),
                pose_observation_coordinate_space=row.get('pose_observation_coordinate_space'),
                pose_observations=views)


class LivePreview:
    """One replaceable waiting frame, plus the one currently being projected."""

    def __init__(self, session, size, path):
        self.session_id = session['session_id']
        self.size = list(size)
        self.geometry_sha256 = (session.get('camera_geometry') or {}).get('sha256')
        self.path = Path(path)
        self._condition = threading.Condition()
        self._pending = None
        self._done = False
        self._submitted = 0
        self._worker = threading.Thread(target=self._run, args=(session,), daemon=True,
                                        name='live-3d-preview')
        self._worker.start()

    def submit(self, row, data):
        if self._done:
            return
        try:
            started = time.perf_counter_ns()
            captured = data.get('captured_at_unix_ns') or time.time_ns()
            sample = _observation(row, data, self.size, self.session_id)
            # No work, I/O or condition waits in this critical section.
            with self._condition:
                self._submitted += 1
                self._pending = self._submitted, sample, captured, started
                self._condition.notify()
        except Exception:
            # A malformed optional observation cannot interrupt scoring.
            self._stop()
            print('⚠️ [Live-3D] 观测格式异常，已停止三维预览')

    def _stop(self):
        with self._condition:
            self._done = True
            self._condition.notify()

    def close(self):
        self._stop()
        self._worker.join(timeout=.20)

    def _run(self, session):
        try:
            from pipeline.live_skeleton import LiveSkeleton
            try:
                model = LiveSkeleton(session, self.size)
            except (KeyError, ValueError, TypeError, ArithmeticError, IndexError):
                model = None
            self._consume(model)
        except Exception as exc:
            self._stop()
            print(f'⚠️ [Live-3D] 三维预览已停用 ({type(exc).__name__})')

    def _consume(self, model):
        processed = passed = errors = 0
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._done)
                if self._pending is None:
                    return
                sequence, sample, captured, started = self._pending
                self._pending = None
            received = time.perf_counter_ns()
            processed += 1
            try:
                frame = model.update(sample) if model else None
            except Exception:
                model.reset()
                errors += 1
                frame = None
            if frame is None:
                frame = dict(frame_id=sample['frame_id'], joints={}, continuous=False, rejections={},
                             accuracy_validated=False, coach_eligible=False, anchor_px=None,
                             reason='invalid_calibration' if model is None else 'invalid_observation')
            passed += int(bool(frame['joints']))
            packet = dict(frame, schema=SCHEMA, session_id=self.session_id,
                          geometry_sha256=self.geometry_sha256, source_frame_size=self.size,
                          captured_at_ms=captured//1_000_000, published_at_ms=time.time_ns()//1_000_000,
                          queue_ms=round((received-started)/1e6, 3),
                          compute_ms=round((time.perf_counter_ns()-received)/1e6, 3),
                          stats=dict(submitted=sequence, processed=processed, skipped=sequence-processed,
                                     passed=passed, errors=errors))
            _write_latest(self.path, packet)
