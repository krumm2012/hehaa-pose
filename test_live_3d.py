"""Current-frame geometry, backpressure, source provenance and HTTP isolation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from camera_geometry import applied_camera_geometry
from control_panel.http_handler import _dashboard_status
from control_panel.settings import ControlSettings
from pipeline.cli import build_argument_parser
from pipeline.live_3d import MAX_AGE_MS, SCHEMA, LivePreview, _observation, _write_latest
from pipeline.live_skeleton import MAX_IDENTITY_HOLD, LiveSkeleton, _torso_length
from reader_runtime import SourceMediaClock
from scripts.compare_live_3d import _card_changes, _event_data, _frame_data, mixed_views
import test_local_control_panel


SIZE = [2560, 1440]


def example_session():
    config = yaml.safe_load((Path(__file__).parent/'configs/yolo26_tennis_config.yaml').read_text())
    roi = SimpleNamespace(stream_id='court01-main', match_method='stream_id', matched=True, enabled=True,
                          has_mirror_view=False, points=[], exclusion_polygons=[],
                          frame_size=SIZE, configured_frame_size=SIZE)
    manager = SimpleNamespace(front_default_roi_norm=[0, 0, 1, 1], front_bbox_padding=0.,
                              front_target_size=[540, 720], mirror_reflection_roi_norm=[0, 0, 1, 1],
                              mirror_polygon_norm=np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
                              mirror_mask_polygon_norm=None, mirror_padding=0., mirror_flip=True,
                              mirror_target_size=[540, 720])
    geometry = applied_camera_geometry(roi, config, manager, target_stream_id=roi.stream_id)
    return dict(session_id='test', stream_id=roi.stream_id, camera_geometry=geometry)


def skeleton():
    result = {}
    for side, sign in [('left_', 1), ('right_', -1)]:
        for name, x, z in [('shoulder', .2, -1.45), ('hip', .15, -.95), ('knee', .16, -.52),
                           ('ankle', .18, -.08), ('elbow', .28, -1.16), ('wrist', .38, -.94)]:
            result[side+name] = np.array([1.6+sign*x, 1.4, z])
    return result


def observation(camera, i, positions=None, confidence=.95):
    views = {}
    for v, view in enumerate(('front', 'back')):
        views[view] = {}
        for k, p in (positions or skeleton()).items():
            x, y = camera.project(p, v)
            views[view][k] = dict(x=float(x), y=float(y), confidence=confidence, observed=True,
                                  source_frame_id=i, confidence_source='model')
    return dict(session_id='test', frame_id=i, source_frame_size=SIZE.copy(), pose_observations=views,
                pose_observation_coordinate_space='original_source_pixels',
                source_time=SourceMediaClock(25, 'video_file').observe(i, i*40))


class LiveGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = example_session()

    def setUp(self):
        self.live = LiveSkeleton(self.session, SIZE)
        self.cam = self.live.camera

    def test_subpixel_stereo_matches_scalar_and_does_not_modify_source(self):
        row = observation(self.cam, 3)
        before = deepcopy(row)
        frame = self.live.update(row)
        self.assertEqual(before, row)
        self.assertEqual(frame['joints'].keys(), skeleton().keys())
        for k, point in skeleton().items():
            np.testing.assert_allclose(frame['joints'][k], point, atol=1.e-8)
        self.assertFalse(frame['coach_eligible'] or frame['accuracy_validated'])
        self.assertEqual(frame['source_time'], row['source_time'])
        for count in (0, 1, 2, 12):
            xyz = list(skeleton().values())[:count]
            a, b = ({i: self.cam.project(p, v) for i, p in enumerate(xyz)} for v in (0, 1))
            got = self.cam.triangulate_many(a, b)
            self.assertEqual(len(got), count)
            for i in got:
                expected, error = self.cam.triangulate(a[i], b[i])
                np.testing.assert_allclose(got[i][0], expected, atol=1.e-10)
                self.assertAlmostEqual(got[i][1], error)

    def test_missing_or_conflicting_bindings_and_derived_points(self):
        row = observation(self.cam, 10)
        for override in (dict(session_id='old'), dict(source_frame_size=[1280, 720]),
                         dict(pose_observation_coordinate_space='crop_px'), dict(source_time=None),
                         dict(source_time=dict(row['source_time'], source_frame_id=9))):
            self.assertFalse(self.live.update(dict(row, **override))['joints'])
        for bad in (dict(observed=False), dict(is_recovered=True), dict(recovered_from_mirror=True),
                    dict(confidence=.49), dict(source_frame_id=9), dict(source='cached'),
                    dict(source='interpolated'), dict(source='predicted'), dict(x=float('nan'))):
            copy = deepcopy(row)
            copy['pose_observations']['back']['right_elbow'].update(bad)
            out = self.live.update(copy)
            self.assertNotIn('right_elbow', out['joints'])
            self.assertNotIn('right_wrist', out['joints'])
            self.assertIn('left_wrist', out['joints'])
        self.assertEqual(LiveSkeleton({'session_id': 'test'}, SIZE).update(row)['reason'], 'no_calibration')
        with self.assertRaises(ValueError):
            LiveSkeleton(dict(self.session, stream_id='court02-main'), SIZE)

    def test_torso_switch_and_anatomical_outlier(self):
        self.live.update(observation(self.cam, 0))
        row = observation(self.cam, 1)
        for k in row['pose_observations']['back'].values():
            k['x'] += 145
        rejected = self.live.update(row)
        self.assertEqual(rejected['reason'], 'mirror_jump')
        self.assertFalse(rejected['joints'])
        self.assertFalse(self.live.update(observation(self.cam, 2))['continuous'])
        posed = skeleton()
        posed['right_elbow'] = posed['right_shoulder']+[.025, 0., .01]
        frame = self.live.update(observation(self.cam, 3, posed))
        self.assertEqual(frame['rejections']['right_elbow'], 'bone_outlier')
        self.assertNotIn('right_wrist', frame['joints'])
        self.assertIn('left_wrist', frame['joints'])

    def test_jump_requires_weak_evidence_both_joints_and_adjacent_pts(self):
        moved = skeleton()
        moved['right_elbow'] = moved['right_shoulder'] - [.29, 0., 0.]
        moved['right_wrist'] = moved['right_elbow'] - [.22, 0., 0.]
        self.live.update(observation(self.cam, 0))
        out = self.live.update(observation(self.cam, 1, moved, .65))
        self.assertEqual(out['rejections'].get('right_elbow'), 'arm_jump')
        self.assertNotIn('right_wrist', out['joints'])
        self.live.update(observation(self.cam, 2))
        self.assertIn('right_wrist', self.live.update(observation(self.cam, 3, moved))['joints'])
        self.assertIn('right_wrist', self.live.update(observation(self.cam, 5, confidence=.65))['joints'])
        wrist = skeleton()
        wrist['right_wrist'] = wrist['right_elbow']+[.2, 0., -.14]
        self.assertIn('right_wrist', self.live.update(observation(self.cam, 6, wrist, .52))['joints'])

    def test_no_temporal_comparison_across_invalid_clock_or_stream_estimate(self):
        for kind, basis, q, seconds in [('video_file','media_pts','reported',2.),
                                       ('video_file','media_pts','duplicate',0.),
                                       ('video_file','media_pts','discontinuous',.04),
                                       ('stream','nominal_fps','estimated',.04),
                                       ('stream','unavailable','unavailable',None)]:
            self.live.update(observation(self.cam, 0))
            row = observation(self.cam, 1)
            row['source_time'].update(source_kind=kind, basis=basis, quality=q, timestamp_seconds=seconds)
            out = self.live.update(row)
            self.assertTrue(out['joints'])
            self.assertFalse(out['continuous'])
            self.assertEqual(out['source_time'], row['source_time'])

    def test_uncalibrated_or_swapped_mirror_never_uses_front_only(self):
        row = observation(self.cam, 9)
        row['pose_observations']['back'] = deepcopy(row['pose_observations']['front'])
        self.assertFalse(self.live.update(row)['joints'])
        row = observation(self.cam, 10)
        self.live.polygon *= .001
        self.assertEqual(self.live.update(row)['reason'], 'outside_mirror')

    def test_mask_removes_only_obscured_distal_points_and_head_needs_both_ears(self):
        positions = skeleton()
        positions.update(left_ear=np.array([1.68, 1.4, -1.62]), right_ear=np.array([1.52, 1.4, -1.62]))
        row = observation(self.cam, 3, positions)
        p = row['pose_observations']['back']['right_wrist']
        self.live.mask = np.array([[p['x']+x, p['y']+y] for x, y in
                                   [(-2, -2), (2, -2), (2, 2), (-2, 2)]], dtype=np.float32)
        frame = self.live.update(row)
        self.assertEqual(frame['rejections']['right_wrist'], 'outside_mirror')
        self.assertIn('right_elbow', frame['joints'])
        self.assertEqual(frame['head_marker']['method'], 'paired_ears')
        self.assertFalse(frame['head_marker']['estimated'])
        del row['pose_observations']['back']['left_ear']
        self.assertNotIn('head_marker', self.live.update(row))

    def test_swap_rejects_wrong_arm_even_without_a_clock_history(self):
        row = observation(self.cam, 9)
        row['source_time'] = SourceMediaClock(25, 'stream', allow_stream_nominal_fps=True).observe(9)
        mirror = row['pose_observations']['back']
        for name in ['elbow', 'wrist']:
            a, b = 'left_'+name, 'right_'+name
            mirror[a], mirror[b] = mirror[b], mirror[a]
        result = self.live.update(row)
        self.assertIn('right_shoulder', result['joints'])
        self.assertNotIn('right_wrist', result['joints'])

    def test_small_mirror_only_switch_on_a_live_stream_is_an_identity_veto_only(self):
        clock = SourceMediaClock(25, 'stream', allow_stream_nominal_fps=True)
        for i in (0, 1, 2):
            row = observation(self.cam, i)
            row['source_time'] = clock.observe(i)
            if i == 2:
                back = row['pose_observations']['back']
                scale = _torso_length({k: (p['x'], p['y']) for k, p in back.items()})
                for p in back.values():
                    p['y'] += .12 * scale
                self.assertTrue(LiveSkeleton(self.session, SIZE).update(row)['joints'])
            out = self.live.update(row)
            self.assertFalse(out['continuous'])
            self.assertFalse(out['coach_eligible'])
            self.assertEqual(out['reason'], 'mirror_jump' if i == 2 else None)
        self.assertFalse(out['joints'])

    def test_stream_gap_or_clock_change_severs_the_anchor(self):
        for fid, rate in ((2, 25), (1, 30)):
            row = observation(self.cam, 0)
            row['source_time'] = SourceMediaClock(25, 'stream', True).observe(0)
            self.live.update(row)
            row = observation(self.cam, fid)
            row['source_time'] = SourceMediaClock(rate, 'stream', True).observe(fid)
            for p in row['pose_observations']['back'].values():
                p['y'] += 14
            self.assertTrue(self.live.update(row)['joints'])

    def test_a_real_lateral_step_in_both_views_is_not_a_switch(self):
        self.live.update(observation(self.cam, 0))
        moved = {k:p+[.105, 0., 0.] for k, p in skeleton().items()}
        self.assertIn('right_wrist', self.live.update(observation(self.cam, 1, moved))['joints'])

    def test_consecutive_replacements_do_not_become_the_new_anchor(self):
        for kind in ('video_file', 'stream'):
            self.live.reset()
            clock = SourceMediaClock(25, kind, True)
            for i in range(MAX_IDENTITY_HOLD+1):
                row = observation(self.cam, i)
                row['source_time'] = clock.observe(i, 40*i)
                if i:
                    for p in row['pose_observations']['back'].values():
                        p['y'] += 16
                frame = self.live.update(row)
                self.assertEqual(frame['reason'], 'mirror_jump' if i else None)
                if i:
                    self.assertFalse(frame['joints'])
                    self.assertFalse(frame['continuous'])
            self.assertIsNone(self.live.identity)
            clean = self.live.update(observation(self.cam, MAX_IDENTITY_HOLD+1))
            self.assertTrue(clean['joints'])
            self.assertFalse(clean['continuous'])


class PreviewDeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root/'latest.json'
        self.session = example_session()
        self.cam = LiveSkeleton(self.session, SIZE).camera

    def test_optional_no_journal_and_no_reference_to_mutable_frame(self):
        row = observation(self.cam, 4)
        sample = _observation(row, {}, SIZE, 'test')
        row['source_time'].clear()
        row['pose_observations']['back']['right_wrist'].clear()
        self.assertTrue(sample['source_time'])
        self.assertTrue(sample['pose_observations']['back']['right_wrist'])
        with patch('kinematic_sequence.serialize_kinematic_views', return_value=sample['pose_observations']):
            without = _observation(None, dict(id=4, source_time=sample['source_time'],
                                              dual_pose_res=object()), SIZE, 'test')
        self.assertEqual(without, sample)

    def test_slow_writer_replaces_only_pending_frame_and_never_bridges_gap(self):
        started, release = threading.Event(), threading.Event()
        frames = []
        def stalled_writer(path, packet):
            frames.append(packet)
            started.set()
            release.wait(3)
        with patch('pipeline.live_3d._write_latest', stalled_writer):
            worker = LivePreview(self.session, SIZE, self.path)
            try:
                worker.submit(observation(self.cam, 0), {})
                self.assertTrue(started.wait(2))
                for index in range(1, 11):
                    worker.submit(observation(self.cam, index), {})
                self.assertEqual(len(frames), 1)
            finally:
                release.set()
                worker.close()
        self.assertEqual([p['frame_id'] for p in frames], [0, 10])
        self.assertEqual(frames[-1]['stats'], dict(submitted=11, processed=2, skipped=9, passed=2, errors=0))
        self.assertFalse(frames[-1]['continuous'])

    def test_broken_camera_or_writer_cannot_break_producer(self):
        invalid = deepcopy(self.session)
        invalid['camera_geometry']['sha256'] = 'bad'
        worker = LivePreview(invalid, SIZE, self.path)
        worker.submit(observation(self.cam, 1), {})
        worker.close()
        self.assertEqual(json.loads(self.path.read_bytes())['reason'], 'invalid_calibration')
        worker = LivePreview(self.session, SIZE, self.root/'missing'/'latest.json')
        worker.submit(observation(self.cam, 2), {})
        worker.close()
        self.assertFalse(worker._worker.is_alive())
        worker.submit(observation(self.cam, 3), {})

    def test_default_off_and_does_not_require_log_or_change_inference_mode(self):
        controller = test_local_control_panel.LocalControlPanelTests().make_controller(self.root)
        cli = build_argument_parser()
        self.assertFalse(cli.parse_args([]).live_3d_preview)
        self.assertTrue(cli.parse_args(['--live-3d-preview']).live_3d_preview)
        for enabled in (False, True):
            payload = dict(stream_id='court01-main', algo2_dual_view=True, evidence_bundle=False,
                           realtime_coach=False, realtime_swing_events=False, realtime_frame_output=False)
            if enabled:
                payload['live_3d_preview'] = True
            settings = ControlSettings.from_payload(payload)
            cmd, artifacts = controller._build_command(settings, self.root/'test.yaml', self.root/'sessions')
            self.assertEqual('--live-3d-preview' in cmd, enabled)
            self.assertEqual('live_3d_path' in artifacts, enabled)
            self.assertNotIn('--realtime-frame-output', cmd)
            self.assertIn('--algo2-dual-view', cmd)
            self.assertEqual(bool(_dashboard_status(dict(artifacts=artifacts))['artifacts'].get('live_3d_enabled')), enabled)
            if enabled:
                self.assertEqual(Path(artifacts['output_video']).with_suffix('').as_posix()+'_3d_latest.json',
                                 artifacts['live_3d_path'])

    def test_http_payload_is_fresh_and_bound_to_the_running_session(self):
        ctl = test_local_control_panel.LocalControlPanelTests().make_controller(self.root)
        ctl._artifacts.update(session_id='test', live_3d_path=self.path.name)
        self.assertEqual(ctl.live_3d_snapshot(), {'state':'inactive'})
        ctl._state = 'running'
        self.assertEqual(ctl.live_3d_snapshot()['state'], 'waiting')
        packet = dict(schema=SCHEMA, session_id='test', frame_id=12,
                      captured_at_ms=time.time_ns()//1_000_000, joints={'right_wrist':[1, 2, 3]})
        _write_latest(self.path, packet)
        self.assertEqual(ctl.live_3d_snapshot()['state'], 'live')
        for override, outcome in [(dict(session_id='prior'), 'unavailable'),
                                  (dict(captured_at_ms=packet['captured_at_ms']-MAX_AGE_MS-10), 'stale'),
                                  (dict(captured_at_ms=packet['captured_at_ms']+10000), 'stale')]:
            _write_latest(self.path, dict(packet, **override))
            status = ctl.live_3d_snapshot()
            self.assertEqual(status['state'], outcome)
            self.assertNotIn('joints', status)
        self.path.write_bytes(b'{')
        self.assertEqual(ctl.live_3d_snapshot()['state'], 'unavailable')
        _write_latest(self.path, packet)
        ctl._state = 'stopping'
        self.assertEqual(ctl.live_3d_snapshot()['state'], 'inactive')

    def test_wait_for_next_frame_does_not_hold_the_controller_lock(self):
        ctl = test_local_control_panel.LocalControlPanelTests().make_controller(self.root)
        ctl._artifacts.update(session_id='test', live_3d_path=self.path.name)
        ctl._state = 'running'
        packet = dict(schema=SCHEMA, session_id='test', frame_id=12,
                      captured_at_ms=time.time_ns()//1_000_000)
        _write_latest(self.path, packet)
        def replace(_):
            self.assertFalse(ctl._lock._is_owned())
            _write_latest(self.path, dict(packet, frame_id=13))
            return False
        with patch.object(ctl._server_stop_event, 'wait', side_effect=replace):
            self.assertEqual(ctl.live_3d_snapshot('12')['frame_id'], 13)


class PreviewComparisonTests(unittest.TestCase):
    def test_report_hud_timing_separately_but_keep_source_outputs_and_advice(self):
        row = dict(frame_id=200, source_time={'source_frame_id': 200}, timing={'wait': 1},
                   racket_pose={'timing': 5, 'tip': [1.25, 2.5]},
                   render_features={'coach': True, 'telemetry_card': True, 'joint_racket_2d_live': True})
        other = deepcopy(row)
        other['timing']['wait'] = 2
        other['racket_pose']['timing'] = 7
        other['render_features'].update(coach=False, telemetry_card=False)
        self.assertEqual(_frame_data(row), _frame_data(other))
        self.assertEqual(_card_changes([row], [other]), [
            {'frame_id': 200, 'off': {'coach': True, 'telemetry_card': True},
             'on': {'coach': False, 'telemetry_card': False}}])
        for section, key in [('source_time', 'source_frame_id'), ('racket_pose', 'tip'),
                             ('render_features', 'joint_racket_2d_live')]:
            modified = deepcopy(other)
            del modified[section][key]
            self.assertNotEqual(_frame_data(row), _frame_data(modified))
        self.assertNotEqual(_event_data([dict(coaching=['a'])]), _event_data([dict(coaching=['b'])]))

    def test_cross_clip_probe_counts_both_directions_and_does_not_mutate_inputs(self):
        session = dict(example_session(), models={'pose': 'test'})
        camera = LiveSkeleton(session, SIZE).camera
        def bundle(name):
            meta = dict(size=SIZE, hashes={'video': name, 'camera': 'same'}, hand='right')
            return meta, [observation(camera, i) for i in range(7)], session, camera, None

        a, b = bundle('a'), bundle('b')
        before = deepcopy([a[1], b[1]])
        with patch('scripts.compare_live_3d.load_bundle', side_effect=[a, b, a, a]):
            report = mixed_views('a', 'b')
            with self.assertRaises(ValueError):
                mixed_views('a', 'a')
        self.assertEqual([a[1], b[1]], before)
        for span in ('1', '5'):
            # Identical poses in different clips cannot be separated by geometry.
            self.assertEqual(report[span], {'tested': 14, 'visible': 14, 'visible_arm': 14})


if __name__ == '__main__':
    unittest.main()
