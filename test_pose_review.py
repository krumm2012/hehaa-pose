"""Offline pose cascade tests use known stereo projections and no installed models."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from control_panel.motion_3d import render
from reconstruction import pose_models, pose_review, rtmpose_asset, wrist
from reconstruction.body import reconstruct_body
from reconstruction.camera import frozen_camera
from reconstruction.observations import JOINTS, VIEWS, points
from reconstruction.pose_models import COCO, InsufficientROI, Unavailable
from reconstruction.pose_review import coverage, quality, review_poses
from reconstruction.supplement import ARM_PASS, ARM_STAGE, CONTACT_PASS, DEPTH_PASS, supplement
from scripts.compare_pose_review import _errors, _wrist_series
from test_live_3d import SIZE, example_session, observation, skeleton


def make_crops():
    return {v: dict(source_crop=[0, 0, *SIZE], coordinate_size=[540, 720], pixels_size=SIZE.copy(),
                    crop_size=SIZE.copy(), source_pixels=True, player_search=False) for v in VIEWS}


def decoder(video, meta, frames):
    for i, _ in enumerate(frames):
        yield i, None, 25.


class PoseReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = example_session()
        cls.camera = frozen_camera(cls.frozen, SIZE)

    def setUp(self):
        self.session = deepcopy(self.frozen)
        self.session['models'] = {'pose': 'yolo26n-pose.mlpackage'}
        self.meta = dict(size=SIZE.copy(), source_kind='video_file', hashes={'video_role': 'source_video'},
                         hand='right', events=[])
        self.rows = [dict(observation(self.camera, i), pose_input_geometry=make_crops()) for i in range(7)]
        self.good = [deepcopy(row['pose_observations']) for row in self.rows]
        self.m = Mock(info={'model': 'M'})
        self.x = Mock(info={'model': 'X'})
        self.m.infer.side_effect = self.x.infer.side_effect = self.repair
        self.broken_time = set()

    def repair(self, image, row, continuous, **kw):
        return deepcopy(self.good[row['frame_id']])

    def miss(self, i, joint='right_wrist'):
        self.rows[i]['pose_observations']['back'].pop(joint)

    def solve(self, mode='cascade', read=decoder):
        frames = []
        for i, row in enumerate(self.rows):
            body = {v: points(row['pose_observations'][v], JOINTS, row['frame_id'], SIZE)[0] for v in VIEWS}
            frames.append(dict(frame_id=row['frame_id'], body=body, shoes={}, rejected={},
                               pts=row['source_time'].get('timestamp_seconds'),
                               continuous=i > 0 and i not in self.broken_time))
        baseline = reconstruct_body(self.camera, frames)
        snapshot = deepcopy(self.rows)
        with patch.object(pose_review, 'decoded', side_effect=read) as self.decode, \
             patch.object(pose_review, 'YoloM', return_value=self.m) as self.load_m, \
             patch.object(pose_review, 'RTMPoseX', return_value=self.x) as self.load_x:
            audit = review_poses(self.meta, self.session, self.rows, self.camera, None, frames, baseline, mode)
        self.assertEqual(self.rows, snapshot)
        self.assertEqual(audit['bone_priors_m'], baseline['bone_priors_m'])
        self.fs = frames
        return self.meta['pose_review']

    def test_complete_frames_and_recorded_mode_do_not_decode_or_load_engines(self):
        info = self.solve()
        self.assertEqual(info['triggered'], 0)
        self.miss(3)
        self.assertEqual(self.solve('recorded')['changed'], 0)
        self.decode.assert_not_called()
        self.load_m.assert_not_called()
        self.load_x.assert_not_called()
        self.assertEqual(self.fs[3]['pose_review']['source'], 'recorded')

    def test_m_success_skips_x_and_preserves_original_evidence(self):
        self.miss(3)
        info = self.solve()
        self.assertEqual(info['before']['arm']['frames'], 6)
        self.assertEqual(info['before']['arm']['links'], 4)
        self.assertEqual(info['after']['arm']['links'], 6)
        self.assertEqual(info['after']['arm']['longest'], 7)
        self.assertEqual(info['changed'], 1)
        self.assertEqual(info['m']['calls'], 1)
        self.assertEqual(info['m']['selected'], 1)
        self.assertEqual(self.fs[3]['pose_review']['source'], 'm')
        self.assertNotIn('right_wrist', self.fs[3]['pose_review']['original']['body']['back'])
        self.assertNotIn('right_wrist', self.fs[3]['estimated'])
        self.load_x.assert_not_called()
        self.m.close.assert_called_once()

    def test_x_runs_after_m_only_for_remaining_gaps_and_never_mixes_views(self):
        for i in (1, 3, 4):
            self.miss(i)
        def first(image, row, continuous):
            views = self.repair(image, row, continuous)
            if row['frame_id'] != 1:
                views['front'].pop('right_elbow')
            return views
        self.m.infer.side_effect = first
        info = self.solve()
        self.assertEqual([c.args[2] for c in self.m.infer.call_args_list], [False, False, True])
        self.assertEqual([c.args[1]['frame_id'] for c in self.x.infer.call_args_list], [3, 4])
        self.assertEqual(info['x']['selected'], 2)
        self.assertEqual(self.fs[3]['pose_review']['x']['localized_by'], 'm')
        self.assertIn('right_elbow', self.fs[3]['body']['front'])
        self.assertEqual(info['after']['arm']['frames'], len(self.rows))
        self.assertEqual(info['x']['retries'], 0)

    def test_recorded_m_reuse_and_qualified_wide_retry_only_at_gap_edges(self):
        self.session['models']['pose'] = 'models/yolo26m-pose.mlpackage'
        for i in (2, 3, 4):
            self.miss(i)
        self.broken_time.add(5)
        def retry(image, row, continuous, *, wider=False):
            return self.repair(image, row, continuous) if wider else row['pose_observations']
        self.x.infer.side_effect = retry
        info = self.solve()
        self.load_m.assert_not_called()
        self.assertEqual(info['reused_m'], 3)
        self.assertEqual(info['x']['calls'], 4)
        self.assertEqual(info['x']['retries'], 1)
        self.assertEqual(self.fs[2]['pose_review']['selected_step'], 'x_context')
        self.assertEqual(self.fs[2]['pose_review']['x']['neighbor_frame'], 1)
        self.assertNotIn('x_context', self.fs[3]['pose_review'])
        self.assertNotIn('x_context', self.fs[4]['pose_review'])
        self.assertEqual(info['after']['arm']['links'], 3)
        self.assertEqual(info['after']['intervals'], 5)
        self.solve('m')
        self.decode.assert_not_called()
        self.load_x.assert_not_called()

    def test_identity_mismatch_and_wrong_frame_rejected(self):
        self.miss(1)
        def impostor(image, row, continuous, **kw):
            positions = {k: x+np.array([.33, 0., 0.]) for k, x in skeleton().items()}
            return observation(self.camera, 1, positions)['pose_observations']
        self.m.infer.side_effect = impostor
        self.x.infer.side_effect = lambda *_: self.good[2]
        info = self.solve()
        self.assertEqual(info['changed'], 0)
        for stage in ('m', 'x'):
            self.assertEqual(info[stage]['reasons']['identity_mismatch'], 1)
        self.assertEqual(self.fs[1]['pose_review']['x']['localized_by'], 'recorded')
        self.assertEqual(info['x']['retries'], 0)

    def test_no_gaining_torso_at_cost_of_current_complete_arm(self):
        self.miss(2, 'left_hip')
        def lost_wrist(image, row, continuous):
            v = self.repair(image, row, continuous)
            v['back'].pop('right_wrist')
            return v
        self.m.infer.side_effect = lost_wrist
        info = self.solve('m')
        self.assertEqual(info['changed'], 0)
        self.assertEqual(info['m']['reasons']['would_lose_support'], 1)
        self.assertTrue(self.fs[2]['pose_review']['before']['arm'])
        self.load_x.assert_not_called()

    def test_left_hand_and_derived_wrist_not_counted(self):
        self.meta['hand'] = 'left'
        self.miss(2, 'left_wrist')
        def derived(image, row, continuous):
            v = self.repair(image, row, continuous)
            v['back']['left_wrist']['recovered_from_mirror'] = True
            return v
        self.m.infer.side_effect = derived
        info = self.solve()
        self.assertFalse(self.fs[2]['pose_review']['before']['arm'])
        self.assertEqual(info['m']['selected'], 0)
        self.assertEqual(info['x']['selected'], 1)

    def test_frozen_bone_limits_survive_x_and_wider_retry(self):
        self.session['models']['pose'] = 'yolo26m-pose.mlpackage'
        self.miss(3)
        positions = skeleton()
        positions['right_wrist'] = positions['right_elbow'] + [0., 0., .38]
        self.x.infer.side_effect = lambda *a, **kw: observation(self.camera, 3, positions)['pose_observations']
        info = self.solve()
        self.assertEqual(info['changed'], 0)
        self.assertEqual(info['x']['retries'], 1)
        self.assertEqual(self.fs[3]['pose_review']['x_context']['wrist_rejection'], 'bone_outlier')

    def test_no_model_without_original_dual_source_geometry_or_identity(self):
        self.miss(2)
        self.rows[2]['pose_input_geometry']['front']['source_crop'][0] = -1
        self.miss(3)
        self.rows[3]['source_time']['timestamp_seconds'] = None
        self.broken_time.update([3, 4])
        self.miss(4, 'left_shoulder')
        self.miss(4, 'left_hip')
        info = self.solve()
        self.assertEqual(info['skipped'], {'no_pts': 1, 'invalid_crops': 1, 'insufficient_identity': 1})
        self.decode.assert_not_called()
        self.load_m.assert_not_called()
        self.load_x.assert_not_called()

    def test_annotated_stream_mask_and_unknown_model_do_not_trigger_inference(self):
        self.miss(1)
        self.meta['hashes']['video_role'] = 'annotated_video'
        self.assertEqual(self.solve()['reason'], 'no_original')
        self.meta['hashes']['video_role'] = 'source_video'
        self.session['camera_geometry']['dual_view']['mirror_view']['mask_polygon'] = [[0, 0], [1, 1], [1, 0]]
        self.assertEqual(self.solve()['reason'], 'unsupported_mirror')
        self.session['models']['pose'] = '/unknown/another-model.mlpackage'
        self.assertEqual(self.solve()['reason'], 'unknown_recording')
        self.m.infer.assert_not_called()
        self.x.infer.assert_not_called()

    def test_engine_unavailable_preserves_prior_and_never_bypasses_m(self):
        self.miss(0)
        self.miss(5)
        self.m.infer.side_effect = Unavailable('coreml_unavailable')
        info = self.solve()
        self.load_x.assert_not_called()
        self.assertEqual(info['m']['unavailable'], 'coreml_unavailable')
        self.assertEqual(info['m']['calls'], 1)
        self.assertEqual(info['changed'], 0)
        self.session['models']['pose'] = 'yolo26m-pose.mlpackage'
        self.x.infer.side_effect = Unavailable('runtime_missing')
        self.assertEqual(self.solve()['x']['unavailable'], 'runtime_missing')
        self.x.infer.assert_called_once()

    def test_bad_video_evidence_is_fatal_and_releases_model(self):
        self.miss(1)
        def changed(*args):
            yield from decoder(*args)
            raise ValueError('changed source')
        with self.assertRaisesRegex(ValueError, 'changed source'):
            self.solve(read=changed)
        self.m.close.assert_called_once()

    def test_inconsistent_frame_numbers_and_pts_are_never_linked(self):
        frames = [dict(frame_id=i, continuous=True, pts=t) for i, t in [(3, 0.), (4, .04), (6, .08),
                                                                       (7, .08), (8, None)]]
        q = quality(skeleton(), 'right')
        result = coverage(frames, [q]*len(frames))
        self.assertEqual(result['intervals'], 1)
        self.assertEqual(result['arm']['links'], 1)
        self.assertEqual(result['skeleton']['longest'], 2)

    def test_invalid_review_mode_rejected_before_spawn(self):
        with patch('control_panel.motion_3d.subprocess.Popen') as spawn:
            for invalid in (['m'], None, True, 'x', 'm --refine-racket'):
                with self.assertRaisesRegex(ValueError, '姿态'):
                    render(Mock(), Path.cwd(), 0, pose_review=invalid)
            spawn.assert_not_called()

    def arm_retry(self, fn, joint='right_wrist'):
        self.miss(3, joint)
        self.m.infer.side_effect = lambda image, row, continuous: row['pose_observations']

        def refine(image, row, continuous, *, wider=False, recipe=None):
            return fn(recipe) if recipe else row['pose_observations']
        self.x.infer.side_effect = refine

    def test_arm_preserves_successful_cascade_and_does_not_need_models_for_complete_rows(self):
        info = self.solve('arm')
        self.decode.assert_not_called()
        self.load_m.assert_not_called()
        self.load_x.assert_not_called()
        self.assertEqual(info['arm_review']['baseline'], info['after'])
        self.miss(3)
        info = self.solve('arm')
        self.assertEqual(info['arm_review']['frames'], 0)
        self.assertTrue(self.fs[3]['pose_review']['cascade']['arm'])
        self.assertEqual(self.fs[3]['pose_review']['source'], 'm')
        self.load_x.assert_not_called()

    def test_arm_retry_only_for_unresolved_frame_keeps_both_views_and_original(self):
        self.meta['hand'] = 'left'
        updated = observation(self.camera, 3, {k: p+[.01, 0., 0.] for k, p in skeleton().items()})
        self.arm_retry(lambda recipe: updated['pose_observations'], 'left_wrist')
        info = self.solve('arm')
        detail = info['arm_review']
        self.assertEqual((detail['frames'], detail['calls'], detail['accepted']), (1, 1, 1))
        self.assertEqual(detail['baseline']['arm']['frames'], 6)
        self.assertEqual(info['after']['arm']['frames'], 7)
        self.assertEqual(info['x']['selected'], 1)
        self.assertEqual(self.decode.call_count, 2)
        f = self.fs[3]
        self.assertFalse(f['pose_review']['cascade']['arm'])
        self.assertEqual(f['pose_review']['selected_step'], 'x_torso')
        self.assertNotIn('left_wrist', f['pose_review']['original']['body']['back'])
        for v in VIEWS:
            self.assertEqual(f['body'][v], points(updated['pose_observations'][v], JOINTS, 3, SIZE)[0])

    def test_isolated_arm_needs_matching_second_crop_and_never_links_across_invalid_time(self):
        self.broken_time.update((3, 4))
        wrong = skeleton()
        wrong['right_elbow'] += [.06, 0., 0.]
        different = observation(self.camera, 3, wrong)['pose_observations']
        self.arm_retry(lambda name: different if name.startswith('check_') else self.good[3])
        info = self.solve('arm')
        self.assertEqual(info['arm_review']['accepted'], 0)
        detail = self.fs[3]['pose_review']['arm_review']
        self.assertFalse(detail['anchored'])
        self.assertEqual(detail['attempts']['torso']['result'], 'unconfirmed')
        self.assertFalse(any(k.startswith('contrast') for k in detail['attempts']))
        self.x.infer.side_effect = lambda image, row, continuous, **kw: (
            self.good[3] if kw.get('recipe') else row['pose_observations'])
        info = self.solve('arm')
        self.assertEqual(info['arm_review']['accepted'], 1)
        self.assertEqual(self.fs[3]['pose_review']['arm_review']['confirmed_by'], 'check_box')
        self.assertEqual(info['after']['arm']['links'], info['arm_review']['baseline']['arm']['links'])
        self.assertNotIn('wrist_adjustment', self.fs[3]['pose_review'])

    def test_arm_retry_cannot_override_low_score_identity_or_mirror_recovery(self):
        wrong = observation(self.camera, 3, {k: p+[.35, 0., 0.] for k, p in skeleton().items()})
        def bad(recipe):
            if recipe == 'torso':
                return wrong['pose_observations']
            result = deepcopy(self.good[3])
            if recipe.startswith('contrast_'):
                result['front']['right_wrist']['recovered_from_mirror'] = True
            else:
                result['back']['right_wrist']['confidence'] = .49
            return result
        self.arm_retry(bad)
        info = self.solve('arm')
        self.assertEqual(info['changed'], 0)
        detail = self.fs[3]['pose_review']['arm_review']
        self.assertEqual(detail['attempts']['torso']['result'], 'identity_mismatch')
        self.assertEqual(detail['attempts']['flip']['wrist_reason'], 'missing_pair')
        self.assertIn('contrast_flip', detail['attempts'])
        self.assertEqual(info['after']['arm']['frames'], 6)

    def test_arm_retry_source_change_is_fatal_even_after_successful_candidate(self):
        self.arm_retry(lambda recipe: self.good[3])
        reads = []
        def changed(*args):
            reads.append(1)
            yield from decoder(*args)
            if len(reads) == 2:
                raise ValueError('changed source')
        with self.assertRaisesRegex(ValueError, 'changed source'):
            self.solve('arm', read=changed)
        self.m.close.assert_called_once()
        self.x.close.assert_called_once()

    def test_arm_retry_model_error_leaves_baseline_and_no_stabilization(self):
        def fail(recipe):
            raise Unavailable('invalid_output')
        self.arm_retry(fail)
        info = self.solve('arm')
        self.assertEqual(info['arm_review']['baseline'], info['after'])
        self.assertEqual(info['arm_review']['calls'], 1)
        self.assertEqual(info['x']['unavailable'], 'invalid_output')
        self.assertNotIn('stabilization', info)

    def test_arm_mode_disables_all_new_work_for_ineligible_source(self):
        self.miss(1)
        self.meta['hashes']['video_role'] = 'annotated_video'
        info = self.solve('arm')
        self.assertEqual(info['reason'], 'no_original')
        self.assertEqual(info['before'], info['after'])
        self.assertNotIn('stabilization', info)
        self.decode.assert_not_called()
        self.load_x.assert_not_called()
        self.load_m.assert_not_called()

    @patch('reconstruction.supplement.supported', return_value=True)
    @patch('reconstruction.supplement._detector')
    @patch('reconstruction.supplement.observe', return_value={})
    @patch('reconstruction.supplement.decoded')
    def test_new_wrist_only_rechecks_failed_non_contact_fits_without_leaking_options(self, decode, *mocks):
        body = {v: dict(right_wrist=[1300.25, 810.4]) for v in VIEWS}
        frames = [dict(frame_id=i, pts=i*.04, geometry_ok=True, continuous=i>0,
                       reuse_mode='hidden', joints={}, estimated=[], body=body, _options=dict(front=[], back=[]),
                       pose_review=dict(arm_review=dict(selected='torso'))) for i in range(6)]
        frames[2]['pose_review'] = {}
        meta = dict(size=SIZE, hand='right', events=[dict(contact_frame=5)])
        decode.return_value = [(i, None, 25.) for i in range(6)]
        def mark(options, *args, stage, **kw):
            options['front'].append(stage)
        def resolve(frame, stage, *, options=None):
            if stage == ARM_STAGE:
                self.assertEqual(frame['frame_id'], 0)
                self.assertEqual(options['front'].count(ARM_STAGE), len(ARM_PASS))
                return True
            return frame['frame_id'] == 1
        with patch('reconstruction.supplement.add_region', side_effect=mark):
            stats = supplement(None, [{}]*6, frames, meta, {}, resolve)
        self.assertEqual(stats['arm_recheck']['frames'], 1)
        self.assertEqual(stats['arm_recheck']['stereo'], 1)
        self.assertEqual(stats['contact_window']['frames'], 3)
        self.assertFalse(any(ARM_STAGE in f['_options']['front'] for f in frames))

    @patch('reconstruction.supplement.supported', return_value=True)
    @patch('reconstruction.supplement._detector')
    @patch('reconstruction.supplement.observe', return_value={})
    @patch('reconstruction.supplement.decoded')
    def test_new_depth_keeps_contact_search_but_only_uses_selected_view_coordinates(self, decode, observe, *_):
        meta = dict(size=SIZE, hand='right', events=[dict(contact_frame=10)])
        current = {v: dict(right_wrist=[1200.25, 801.4]) for v in VIEWS}
        old = {v: dict(right_wrist=[1180.5, 803.5]) for v in VIEWS}
        frames = [dict(frame_id=10+i, geometry_ok=True, pts=.04*i, continuous=i>0, body=current,
                       reuse_mode='hidden', joints={'right_wrist': [1., 2., -1.]}, estimated=[],
                       _options=dict(front=[], back=[])) for i in range(3)]
        for f in frames:
            f['pose_review'] = dict(source='x', original=dict(body=deepcopy(old), geometry_ok=True,
                                    joint_rejections={'right_wrist': 'reprojection'}))
        frames[1]['pose_review']['original']['joint_rejections'].clear()
        frames[2]['pose_review']['original']['body']['back'].clear()
        decode.return_value = [(i, None, 25.) for i in range(3)]
        with patch('reconstruction.supplement.add_region') as add:
            stats = supplement(None, [{}]*3, frames, meta, {}, lambda f, stage: False)
        detail = stats['contact_window']
        self.assertEqual(detail['restored_wrist_frames'], 1)
        self.assertEqual(detail['depth_frames'], 1)
        self.assertEqual(detail['crops'], 3*len(CONTACT_PASS)+len(DEPTH_PASS))
        self.assertTrue(all(c.args[2] is current for c in add.call_args_list))
        self.assertEqual(stats['crops'], observe.call_count)


class WristTest(unittest.TestCase):
    def test_report_uses_source_intervals_and_never_spans_a_missing_arm(self):
        frames = []
        for i, t in enumerate([.01, .04, .09, .13, .17, .21, .26, .30, .34]):
            frames.append(dict(pts=t, frame_id=i+100, continuous=i!=7,
                               joints=dict(right_wrist=[t, 0., 0.], right_elbow=[t, .2, 0.]),
                               residuals_px=dict(front=dict(right_wrist=.4), back=dict(right_wrist=1.2)),
                               pose_review=dict(after=dict(arm=i!=4))))
        series = _wrist_series(frames, 'right')
        self.assertEqual(set(series['speed_m_s']), {101, 102, 103, 106, 108})
        self.assertEqual(set(series['jerk_m_s3']), {103})
        self.assertAlmostEqual(series['jerk_m_s3'][103], 0.)
        self.assertEqual(series['wrist_reprojection_px'][102], 1.2)
        chords = _errors(frames, [f['pose_review']['after'] for f in frames], 'right_wrist')
        self.assertEqual(set(chords), {101, 102})
        self.assertAlmostEqual(max(chords.values()), 0.)

    def test_irregular_time_velocity_and_fixed_peak(self):
        t = np.array([0., .03, .08, .12, .16, .19, .23])
        path = np.stack([t, -.3*t, t+1.], axis=1)
        fitted, _, locked = wrist._target(path, np.diff(t))
        np.testing.assert_allclose(fitted, path, atol=1e-12)
        self.assertFalse(locked.any())
        path[3:, 1] += .34
        fitted, cap, locked = wrist._target(path, np.diff(t))
        np.testing.assert_array_equal(np.flatnonzero(locked), [2, 3])
        np.testing.assert_array_equal(fitted[locked], path[locked])
        self.assertTrue((cap[locked] == 0).all())

    def test_only_three_consecutive_direct_observations_can_form_a_window(self):
        keys = {'shoulder', 'elbow', 'wrist'}
        frames = [dict(frame_id=i, pts=.04*i, continuous=True, pose_review=dict(after=dict(arm=True)),
                       estimated=[], raw=dict.fromkeys(keys), joints=dict.fromkeys(keys)) for i in range(16)]
        frames[3]['estimated'] = ['wrist']
        frames[6]['pts'] = None
        frames[9]['continuous'] = False
        frames[12]['raw'].pop('elbow')
        frames[-1]['frame_id'] += 1
        spans = [[f['frame_id'] for f in run] for run in wrist._runs(frames, keys)]
        self.assertEqual(spans, [[0, 1, 2], [9, 10, 11]])

    def test_stabilized_joint_keeps_its_measured_raw_pair_and_image_bounds(self):
        camera = frozen_camera(example_session(), SIZE)
        key, parent = 'right_wrist', 'right_elbow'
        length = np.linalg.norm(skeleton()[key]-skeleton()[parent])
        frames = []
        for i in range(7):
            joints = skeleton()
            joints[key][1] += .012*(-1)**i
            body = {v: {key: camera.project(joints[key], j)} for j, v in enumerate(VIEWS)}
            frames.append(dict(pts=.04*i, frame_id=i, continuous=True, body=body, raw=deepcopy(joints),
                               estimated=[], joints=joints, pair_errors_px={key: 0.},
                               pose_review=dict(after=dict(arm=True))))
        result = wrist.stabilize(camera, frames, dict(elbow_wrist=length), 'right')
        self.assertGreater(result['adjusted'], 0)
        self.assertLess(result['max_change_mm'], 25.001)
        for f in frames:
            self.assertLess(abs(f['joints'][key][1]-1.4), .012)
            np.testing.assert_array_equal(f['raw'][key], f['pose_review']['wrist_adjustment']['before_m'])
            for j, v in enumerate(VIEWS):
                delta = camera.project(f['joints'][key], j)-f['body'][v][key]
                self.assertLessEqual(np.linalg.norm(delta), .5*camera.scale)


class ModelAdapterTest(unittest.TestCase):
    def test_tilted_flip_restores_handedness_and_subpixel_location_in_each_view(self):
        row = observation(frozen_camera(example_session(), SIZE), 3)
        image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        for hand in ('left', 'right'):
            _, inv = zip(*(pose_models._prepare(image, row, v, recipe='tilt_left', hand=hand) for v in VIEWS))
            x, y = np.zeros((2, 17, 576)), np.zeros((2, 17, 768))
            x[:, COCO.index('left_wrist'), 311] = .91
            y[:, COCO.index('left_wrist'), 417] = .82
            out = pose_models._decode((x, y), inv, 3, flipped=True)
            for i, view in enumerate(VIEWS):
                self.assertNotIn('left_wrist', out[view])
                point = out[view]['right_wrist']
                self.assertEqual(point['source_frame_id'], 3)
                self.assertEqual(point['confidence'], .82)
                np.testing.assert_allclose([point['x'], point['y']], inv[i] @ [155.5, 208.5, 1.])
            self.assertLess(inv[0][0, 0], 0)
            self.assertGreater(inv[1][0, 0], 0)

    def test_consistent_subpixel_crop_and_simcc_two_view_mapping(self):
        row = dict(frame_id=9, source_frame_size=[640, 480], pose_observations={})
        for view in VIEWS:
            row['pose_observations'][view] = {
                k: dict(x=200.25+10*i, y=100.125+40*i, observed=True, source_frame_id=9, confidence=.9)
                for i, k in enumerate(COCO[:6])
            }
        image = np.full((480, 640, 3), [20, 40, 60], np.uint8)
        data, inv = zip(*(pose_models._prepare(image, row, v) for v in VIEWS))
        self.assertEqual(data[0].shape, (3, 384, 288))
        np.testing.assert_allclose(data[0][:, 192, 144], ([60, 40, 20]-pose_models.MEAN)/pose_models.STD)
        x, y = np.zeros((2, 17, 576)), np.zeros((2, 17, 768))
        x[:, :, 288], y[:, :, 384] = 1.2, 1.1
        y[0, 9, 384] = .49
        out = pose_models._decode((x, y), inv, 9)
        self.assertAlmostEqual(out['front']['nose']['x'], 225.25)
        self.assertAlmostEqual(out['back']['nose']['x'], 224.25)
        self.assertAlmostEqual(out['back']['nose']['y'], 200.125)
        self.assertLess(inv[1][0, 0], 0)
        self.assertGreater(inv[0][0, 0], 0)
        self.assertEqual(out['back']['nose']['source_frame_id'], 9)
        self.assertEqual(out['front']['nose']['confidence'], 1.)
        self.assertFalse(out['front']['left_wrist']['observed'])
        with self.assertRaises(Unavailable):
            pose_models._decode((x[:1], y[:1]), inv, 9)
        x[1, 0, 2] = float('nan')
        with self.assertRaises(Unavailable):
            pose_models._decode((x, y), inv, 9)
        for p in row['pose_observations']['back'].values():
            p['source'] = 'cached'
        with self.assertRaises(InsufficientROI):
            pose_models._prepare(image, row, 'back')

    def test_asset_digest_mismatch_cannot_load_overwrite_or_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rtmpose_asset, 'MODEL', Path(tmp)/'weights.onnx'), \
                patch('urllib.request.urlopen') as network:
            with self.assertRaisesRegex(Unavailable, 'model_missing'):
                pose_models.RTMPoseX({}, {})
            rtmpose_asset.MODEL.write_bytes(b'other model')
            with self.assertRaisesRegex(Unavailable, 'digest_mismatch'):
                pose_models.RTMPoseX({}, {})
            with self.assertRaises(ValueError):
                rtmpose_asset.install()
            self.assertEqual(rtmpose_asset.MODEL.read_bytes(), b'other model')
            rtmpose_asset.MODEL.unlink()
            archive = Path(tmp)/'bad.zip'
            archive.write_bytes(b'not verified')
            with self.assertRaises(ValueError):
                rtmpose_asset.install(archive)
            self.assertFalse(rtmpose_asset.MODEL.exists())
            network.assert_not_called()

    def test_yolo_package_is_fixed_and_only_verified_m_can_load(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pose_models, 'M_PACKAGE', Path(tmp)/'fixed.mlpackage'):
            with self.assertRaisesRegex(Unavailable, 'model_missing'):
                pose_models.YoloM({}, {})
            pose_models.M_PACKAGE.mkdir()
            with self.assertRaisesRegex(Unavailable, 'digest_mismatch'):
                pose_models.YoloM({}, {})

    def test_only_matching_source_pixel_crops_allowed(self):
        dual = example_session()['camera_geometry']['dual_view']
        row = dict(pose_observation_coordinate_space='original_source_pixels', pose_input_geometry=make_crops())
        self.assertTrue(pose_models.valid_crops(row, dual, SIZE))
        for change in (dict(source_pixels=False), dict(coordinate_size=[720, 540]), dict(pixels_size=[12, 2]),
                       dict(source_crop=[0., 0, *SIZE]), dict(source_crop=[True, 0, *SIZE]), dict(crop_size=None)):
            altered = deepcopy(row)
            altered['pose_input_geometry']['back'].update(change)
            self.assertFalse(pose_models.valid_crops(altered, dual, SIZE))


if __name__ == '__main__':
    unittest.main()
