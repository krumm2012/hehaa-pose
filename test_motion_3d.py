"""Mirror reconstruction contracts. All test measurements and video are synthetic."""
import base64
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from camera_geometry import applied_camera_geometry
from control_panel.motion_3d import render
from joint_racket_2d_analysis import RACKET_POINTS
from reconstruction.__main__ import dumps, export
from reconstruction.body import reconstruct_body
from reconstruction.camera import frozen_camera
from reconstruction.evidence import load_bundle
from reconstruction.head import estimate, head_markers
from reconstruction.observations import observations, points
from reconstruction.preview import _grips
from reconstruction.racket import DEFAULT_LENGTH_M, TEMPLATE, reconstruct_rackets
from reconstruction.recovery import (
    _along_arm, _alternative, _change, _confirm_single_view, _corroborated, _independent_stereo, _overlap,
    _refine_window, _review_step, _window_change, recover, review_trails, trail_break,
)
from reconstruction.replay import _motion, _project, build
from reconstruction.supplement import (
    CONTACT_PASS, DEPTH_PASS, DIGEST, MAX_WINDOW_FRAMES, PASSES, SETTINGS, _window_budget,
    contact_window, observe, supplement, supported,
)
from racket_pose_regions import SourceRegion
from test_racket_identity import point
from session_evidence_bundle import sha256_file, write_session_evidence_manifest
from scripts.compare_motion_3d import check as check_comparison, compare as compare_exports
from test_racket_speed_region import META, sample


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = yaml.safe_load((Path(__file__).parent/'configs/yolo26_tennis_config.yaml').read_text())
        cls.size = [2560, 1440]
        roi = SimpleNamespace(stream_id='court01-main', match_method='stream_id', matched=True,
                              enabled=True, has_mirror_view=False, points=[], exclusion_polygons=[],
                              frame_size=cls.size, configured_frame_size=cls.size)
        geometry = applied_camera_geometry(roi, config, target_stream_id=roi.stream_id)
        cls.session = dict(stream_id=roi.stream_id, camera_geometry=geometry)
        cls.cam = frozen_camera(cls.session, cls.size)

    @staticmethod
    def body():
        result = {}
        for side, sign in [('left_', 1), ('right_', -1)]:
            for name, x, z in [('shoulder', .2, -1.45), ('hip', .15, -.95), ('knee', .16, -.52),
                               ('ankle', .18, -.08), ('elbow', .28, -1.16), ('wrist', .38, -.94)]:
                result[side+name] = np.array([1.6+sign*x, 1.4, z])
        return result

    def frame(self, i=0):
        joints = self.body()
        frame = dict(frame_id=i, pts=.04*i, continuous=i>0, body={}, shoes={}, racket_sources={},
                     observations={}, joints=joints, estimated=[], geometry_ok=True)
        rotation = cv2.Rodrigues(np.array([.63, .28, 1.37]))[0]
        racket = DEFAULT_LENGTH_M*TEMPLATE @ rotation.T + joints['right_wrist']
        for v, name in enumerate(('front', 'back')):
            frame['body'][name] = {k: self.cam.project(x, v).tolist() for k, x in joints.items()}
            frame['observations'][name] = dict(zip(RACKET_POINTS, self.cam.project(racket, v).tolist()))
            frame['racket_sources'][name] = dict(source='full', track_id=111+v)
        return frame, racket

    def test_frozen_binding(self):
        self.assertIsNone(frozen_camera({}, self.size))
        with self.assertRaises(ValueError):
            frozen_camera(self.session, [1280, 720])
        with self.assertRaises(ValueError):
            frozen_camera(dict(self.session, stream_id='court02-main'), self.size)
        invalid = copy.deepcopy(self.session)
        invalid['camera_geometry']['swing_camera']['intrinsics']['f_px'] += 1
        with self.assertRaisesRegex(ValueError, '摘要'):
            frozen_camera(invalid, self.size)

    def test_real_and_virtual_views_match_independent_seven_mark_projection(self):
        c = self.cam
        self.assertAlmostEqual(np.linalg.det(c.R[0]), 1.)
        self.assertAlmostEqual(np.linalg.det(c.R[1]), -1.)
        obs = c.profile['observations']
        marks = np.array([[x, y, 0] for x, y in c.audit['footprint_m']])
        residuals = []
        for v, name, keys in [(0, 'front_px', 'ABC'), (1, 'mirror_px', 'ABCD')]:
            for i, k in enumerate(keys):
                residuals.append(math.dist(c.project(marks[i], v), obs[name][k]))
        self.assertAlmostEqual(max(residuals), c.audit['max_reprojection_px'])
        self.assertAlmostEqual(np.sqrt(np.mean(np.square(residuals))), c.audit['rms_reprojection_px'])
        for point in [[1.232, .8, -1.321], [2.43, 2., -.3], [.86, 1., -1.85]]:
            x, err = c.triangulate(c.project(point), c.project(point, 1))
            np.testing.assert_allclose(x, point, atol=1e-8)
            self.assertLess(err, 1e-8)
        self.assertIsNone(c.triangulate([0., 0.], None))
        self.assertIsNone(c.triangulate([-1., 0.], [100., 100.]))
        self.assertFalse(c.visible(c.C[1]))

    def test_body_estimate_cannot_replace_a_conflicting_mirror_point(self):
        fs = [self.frame(i)[0] for i in range(11)]
        del fs[3]['body']['back']['left_wrist']
        fs[5]['body']['back']['right_wrist'][0] += 130
        for v in ('front', 'back'):
            del fs[7]['body'][v]['right_knee']
        audit = reconstruct_body(self.cam, fs)
        self.assertIsNone(audit['reason'])
        self.assertIn('left_wrist', fs[3]['estimated'])
        self.assertNotIn('left_wrist', fs[3]['raw'])
        self.assertNotIn('right_wrist', fs[5]['joints'])
        self.assertNotIn('right_knee', fs[7]['joints'])
        for k, p in fs[0]['joints'].items():
            np.testing.assert_allclose(p, self.body()[k], atol=1e-7)

    def test_no_rescue_using_todays_profile_or_switched_views(self):
        frames = [self.frame(i)[0] for i in range(5)]
        for f in frames:
            for px in f['body']['back'].values():
                px[0] += 120
        self.assertEqual(reconstruct_body(self.cam, frames)['reason'], 'geometry_conflict')
        self.assertTrue(all(not f['joints'] for f in frames))
        self.assertEqual(reconstruct_body(None, frames)['reason'], 'no_snapshot')
        reconstruct_rackets(None, frames)
        self.assertTrue(all(f['racket'] is None for f in frames))

    def test_display_marker_never_inserts_ears_or_uses_a_rejected_pair(self):
        f, _ = self.frame()
        center = np.array([1.6, 1.4, -1.63])
        for name, sign in [('left_ear', 1), ('right_ear', -1)]:
            p = center + [sign*.085, 0., 0.]
            f['joints'][name] = p
            for v, view in enumerate(('front', 'back')):
                f['body'][view][name] = self.cam.project(p, v).tolist()
        prior = head_markers(self.cam, [copy.deepcopy(f) for _ in range(8)])
        self.assertEqual(prior['n'], 8)
        self.assertFalse(estimate(self.cam, f, prior)['estimated'])
        del f['joints']['right_ear']
        self.assertIsNone(estimate(self.cam, f, prior))
        del f['body']['front']['right_ear']
        self.assertEqual(estimate(self.cam, f, prior)['method'], 'ear_depth')
        del f['body']['back']['left_ear'], f['joints']['left_ear']
        self.assertIsNone(estimate(self.cam, f, None))
        marker = estimate(self.cam, f, prior)
        self.assertTrue(marker['estimated'])
        self.assertEqual(marker['method'], 'opposite_ear_rays')
        np.testing.assert_allclose(marker['center_m'], center, atol=.001)
        self.assertNotIn('left_ear', f['joints'])
        self.assertNotIn('right_ear', f['joints'])
        f['body']['back'].clear()
        self.assertIsNone(estimate(self.cam, f, prior))

    def test_rim_permutation_and_held_out_sweet_spot(self):
        f, expected = self.frame()
        back = f['observations']['back']
        back['frame_left'], back['frame_right'] = back['frame_right'], back['frame_left']
        back['sweet_spot'][0] += 18.5
        reconstruct_rackets(self.cam, [f])
        r = f['racket']
        self.assertEqual(r['mode'], 'stereo')
        self.assertTrue(r['rim_swap'])
        self.assertAlmostEqual(r['withheld_px']['back'], 18.5, places=4)
        np.testing.assert_allclose(r['points'], expected, atol=1e-5)
        self.assertAlmostEqual(math.dist(*r['points'][[0, 4]]), DEFAULT_LENGTH_M)
        _project(f, self.cam)
        np.testing.assert_allclose(f['reprojected']['back']['frame_left'], back['frame_left'], atol=.01)

    def test_incompatible_hands_and_contradictory_partial_views_are_rejected(self):
        f, _ = self.frame()
        f['body']['back']['right_wrist'] = [5, 5]
        f['body']['back']['left_wrist'] = f['observations']['back']['grip_center']
        reconstruct_rackets(self.cam, [f])
        self.assertEqual(f['racket_reason'], 'hand_conflict')
        f, _ = self.frame()
        back = f['observations']['back']
        back['head_top'][0] += 125
        f['observations']['back'] = {k: back[k] for k in ('head_top','grip_center')}
        reconstruct_rackets(self.cam, [f])
        self.assertEqual(f['racket_reason'], 'view_conflict')

    def test_monocular_estimates_require_paired_wrist_and_a_rim(self):
        for view, missing in [('back', 'front'), ('front', 'back')]:
            f, expected = self.frame()
            f['observations'][missing] = {}
            reconstruct_rackets(self.cam, [f])
            self.assertEqual(f['racket']['mode'], 'anchored')
            self.assertEqual(list(f['racket']['fit']), [view])
            self.assertLess(f['racket']['fit'][view]['rms_px'], .01)
            np.testing.assert_allclose(f['racket']['points'], expected, atol=1e-5)
            f['estimated'] = ['right_wrist']
            reconstruct_rackets(self.cam, [f])
            self.assertEqual(f['racket_reason'], 'no_wrist_depth')
            f['estimated'] = []
            del f['observations'][view]['frame_right'], f['observations'][view]['frame_left']
            reconstruct_rackets(self.cam, [f])
            self.assertEqual(f['racket_reason'], 'insufficient_shape')
        with self.assertRaises(ValueError):
            reconstruct_rackets(self.cam, [], length=float('nan'))

    def test_never_fabricate_a_pose_or_join_a_trail_across_a_break(self):
        fs = [self.frame(i)[0] for i in range(9)]
        fs[3]['observations'] = {'front': {}, 'back': {}}
        fs[5]['continuous'] = False
        fs[6]['racket_sources']['front']['track_id'] = 22
        fs[8]['observations']['back']['head_top'][0] += 200
        reconstruct_rackets(self.cam, fs)
        _motion(fs)
        self.assertTrue(fs[2]['trail_link'])
        self.assertIsNotNone(fs[2]['shaft_accel_rad_s2'])
        self.assertIsNone(fs[3]['racket'])
        self.assertEqual(fs[8]['racket_reason'], 'view_conflict')
        for f in fs[3:]:
            self.assertFalse(f['trail_link'])
            self.assertIsNone(f['shaft_accel_rad_s2'])

    def test_reuse_only_can_upgrade_and_cannot_replace_frozen_stereo(self):
        first, expected = self.frame(0)
        second, _ = self.frame(1)
        for f in (first, second):
            f['_options'] = {v: [(p, dict(f['racket_sources'][v], confidence=.9))]
                             for v, p in f['observations'].items()}
        second['_options']['back'][0][1]['source'] = 'front_crop'
        second['observations']['back'] = {}
        del second['racket_sources']['back']
        frames = [first, second]
        reconstruct_rackets(self.cam, frames, keep_candidates=True)
        _motion(frames)
        before = dumps(first['racket'])
        self.assertEqual(second['racket']['mode'], 'anchored')
        with patch('reconstruction.recovery.supplement') as extra:
            recover(self.cam, frames, DEFAULT_LENGTH_M, [], None, {'hand': 'right'}, {}, False)
            extra.assert_not_called()
        self.assertEqual(dumps(first['racket']), before)
        self.assertEqual(second['racket']['mode'], 'stereo')
        self.assertEqual(second['before']['mode'], 'anchored')
        self.assertEqual(second['reuse_mode'], 'stereo')
        np.testing.assert_allclose(second['racket']['points'], expected, atol=1e-5)
        _motion(frames)
        self.assertFalse(second['trail_link'])
        self.assertEqual(review_trails(frames)['stereo_links'], 1)
        self.assertTrue(second['display_link'])
        self.assertIsNone(second['shaft_accel_rad_s2'])

    def test_review_only_link_requires_identity_time_and_plausible_motion(self):
        a, b = (self.frame(i)[0] for i in (0, 1))
        reconstruct_rackets(self.cam, [a, b])
        self.assertIsNone(trail_break(a, b))
        for change in (dict(pts=None), dict(pts=0.), dict(continuous=False), dict(frame_id=3)):
            self.assertEqual(trail_break(a, dict(b, **change)), 'source_time')
        self.assertEqual(trail_break(a, dict(b, racket=None)), 'missing')
        self.assertEqual(trail_break(a, dict(b, racket_sources={})), 'identity')
        self.assertEqual(trail_break(a, dict(b, racket=dict(b['racket'], wrist='left_wrist'))), 'identity')
        shift = dict(b['racket'], points=b['racket']['points']+[.31, 0, 0])
        self.assertEqual(trail_break(a, dict(b, racket=shift)), 'displacement')
        shift = dict(b['racket'], points=b['racket']['points']+[.18, 0, 0])
        self.assertEqual(trail_break(a, dict(b, racket=shift)), 'grip')
        flipped = dict(b['racket'], points=-b['racket']['points'])
        self.assertEqual(trail_break(a, dict(b, racket=flipped)), 'angle')

    def test_reverse_arm_and_duplicate_contour_do_not_count_as_new_evidence(self):
        frame = dict(body=dict(front=dict(right_wrist=[90., 110.], right_elbow=[90., 70.],
                                         right_shoulder=[95., 30.])))
        arm = dict(grip_center=[90., 109.], head_top=[92., 30.])
        self.assertTrue(_along_arm(frame, 'front', 'right_wrist', arm, .5))
        self.assertFalse(_along_arm(frame, 'front', 'right_wrist', dict(arm, head_top=[92., 190.]), .5))
        self.assertTrue(_overlap(arm, dict(arm, grip_center=[106., 109.]), .5))

    def test_fast_branches_use_media_time_without_relaxing_display_limits(self):
        def pose(deg, pts):
            matrix = cv2.Rodrigues(np.array([0., 0., math.radians(deg)]))[0]
            return dict(mode='stereo', points=DEFAULT_LENGTH_M*TEMPLATE @ matrix.T, wrist='right_wrist',
                        _sources={}, _pts=pts)
        a, b, c = pose(0, 0.), pose(53, .048), pose(79, .048)
        # A large grip translation plus a fast turn used to flatten both
        # transition costs. Test the angle cut separately at fixed grip.
        previous = dict(a, points=a['points']-[.36, 0., 0.])
        self.assertEqual(_change(previous, b), _change(previous, c))
        self.assertLess(_window_change(previous, b), _window_change(previous, c))
        self.assertLess(_window_change(a, b), _window_change(a, dict(b, _pts=.032)))
        fs = [dict(frame_id=i, pts=r['_pts'], continuous=bool(i), racket=r, racket_sources={},
                   joints={}, before=dict(mode='hidden', trail_link=False), reuse_mode='hidden')
              for i, r in enumerate([a, c])]
        review_trails(fs)
        self.assertEqual(fs[1]['display_break'], 'angle')
        self.assertAlmostEqual(_review_step(*fs)[0], 79.)
        self.assertAlmostEqual(_review_step(dict(fs[0], racket=previous), fs[1])[1], .36)
        fs[1]['racket'] = b
        review_trails(fs)
        self.assertTrue(fs[1]['display_link'])
        fs[1]['continuous'] = False
        review_trails(fs)
        self.assertEqual(_review_step(*fs), (None, None))

    def window_frame(self, i=0):
        f, reference = self.frame(i)
        proposals = {}
        for v, pts in f['observations'].items():
            src = dict(f['racket_sources'][v], source='offline_crop', rotation_ccw_deg=15,
                       confidence=.9, stage=3)
            proposals[v] = [(pts, src), (dict(pts, throat=np.add(pts['throat'], .1).tolist()),
                                         dict(src, rotation_ccw_deg=45))]
        f.update(observations=dict(front={}, back={}), racket=None, racket_review={},
                 _window_options=proposals, _options=dict(front=[], back=[]))
        return f, reference

    def test_window_rejects_self_confirmation_other_player_and_shifted_contours(self):
        f, _ = self.window_frame()
        f['_options'] = f['_window_options']
        a, b = f['_options']['front']
        def checked(other):
            f['_options']['front'] = [a, other]
            return _corroborated(f, 'right_wrist', 'front', 1.)
        self.assertEqual(len(checked(b)), 2)
        self.assertFalse(checked((b[0], a[1])))
        self.assertFalse(checked((b[0], dict(b[1], track_id=73))))
        self.assertFalse(checked((dict(b[0], head_top=[100., 800.]), b[1])))

    def test_window_requires_independent_stereo_for_missing_wrist_depth(self):
        f, expected = self.window_frame()
        del f['joints']['right_wrist']
        single = copy.deepcopy(f)
        single['_window_options']['back'].clear()
        _refine_window(self.cam, [single], DEFAULT_LENGTH_M, 'right_wrist')
        self.assertIsNone(single['racket'])
        _refine_window(self.cam, [f], DEFAULT_LENGTH_M, 'right_wrist')
        r = f['racket']
        self.assertEqual(r['mode'], 'stereo')
        self.assertIsNone(r['grip_gap_m'])
        self.assertNotIn('right_wrist', f['joints'])
        self.assertEqual(f['racket_review']['window']['previous'], 'hidden')
        self.assertTrue(f['racket_review']['window']['changed'])
        np.testing.assert_allclose(r['points'], expected, atol=1e-4)

    def test_new_wrist_requires_same_corroborated_pair_with_and_without_depth(self):
        f, _ = self.window_frame()
        f['pose_review'] = dict(source='x', original=dict(body=copy.deepcopy(f['body']), geometry_ok=True,
                                                         joint_rejections={'right_wrist': 'reprojection'}))
        trial = copy.deepcopy(f)
        _refine_window(self.cam, [trial], DEFAULT_LENGTH_M, 'right_wrist')
        candidate = trial['racket']
        raw = dict(f, _options=f['_window_options'])
        back = copy.deepcopy(candidate['_sources']['back'])
        anchor = dict(mode='anchored', wrist='right_wrist', views=('back',), _sources={'back': back},
                      _obs={'back': candidate['_obs']['back']}, grip_gap_m=.08)
        def test():
            return _independent_stereo(self.cam, raw, DEFAULT_LENGTH_M, 'right_wrist', anchor, [candidate])
        self.assertFalse(test())  # a known new front ID cannot attach to an anonymous track
        for item in raw['_options']['front']:
            item[1]['track_id'] = None
        candidate['_sources']['front']['track_id'] = None
        raw['racket_sources']['front']['track_id'] = None
        self.assertEqual(len(test()), 1)
        candidate['grip_gap_m'] = .15
        self.assertFalse(test())
        candidate['grip_gap_m'] = .05
        raw['pose_review']['original']['geometry_ok'] = False
        self.assertFalse(test())
        raw['pose_review']['original']['geometry_ok'] = True
        raw['pose_review']['original']['body']['front']['right_wrist'][0] += 130
        self.assertFalse(test())

    def test_two_new_single_views_cannot_validate_one_another(self):
        frames = [self.window_frame(i)[0] for i in range(2)]
        for f in frames:
            f['_window_options']['back'].clear()
        _refine_window(self.cam, frames, DEFAULT_LENGTH_M, 'right_wrist')
        self.assertFalse(any(f['racket'] for f in frames))

    def test_window_cannot_trade_image_agreement_or_identity_for_continuity(self):
        old = dict(views=('front', 'back'), wrist='right_wrist', grip_gap_m=.075,
                   _sources=dict(front=dict(track_id=17)),
                   fit=dict(front=dict(rms_px=6.), back=dict(rms_px=8.)))
        better = dict(old, fit=dict(front=dict(rms_px=2.), back=dict(rms_px=7.)))
        self.assertTrue(_alternative(old, better))
        for change in (dict(wrist='left_wrist'), dict(_sources={}), dict(views=('front',)),
                       dict(grip_gap_m=.12), dict(grip_gap_m=None),
                       dict(fit=dict(front=dict(rms_px=2.), back=dict(rms_px=8.1)))):
            self.assertFalse(_alternative(old, dict(better, **change)))

    def test_isolated_crop_cannot_confirm_itself_or_propagate_across_a_gap(self):
        def sequence():
            frames = [self.frame(i)[0] for i in range(4)]
            for i, f in enumerate(frames):
                p = f['observations']['front']
                src = dict(source='full' if i == 0 else 'offline_crop')
                pose = dict(_obs=dict(front=p), _sources=dict(front=src),
                            views=['front'], mode='anchored', wrist='right_wrist')
                f.update(_poses=[pose], _options=dict(front=[(p, src)]))
            return frames
        fs = sequence()
        _confirm_single_view(fs, 1.)
        self.assertEqual([bool(f['_poses']) for f in fs], [True, True, False, False])
        self.assertEqual(fs[2]['racket_reason'], 'single_unconfirmed')
        fs = sequence()
        fs[1]['continuous'] = fs[2]['continuous'] = False
        p, src = fs[3]['_options']['front'][0]
        fs[3]['_options']['front'].append((p, dict(src, rotation_ccw_deg=90)))
        _confirm_single_view(fs, 1.)
        self.assertEqual([bool(f['_poses']) for f in fs], [True, False, True, True])


class ObservationTests(unittest.TestCase):
    def test_reuse_independently_associates_mirror_inside_front_region(self):
        def fixture():
            row = sample(1)
            full = row['racket_pose']
            full['candidates'] = full['candidates'][1:]
            for c in full['speed_observation']['candidates']:
                p = c['keypoints']
                y = p['grip_center']['y']
                p.update(butt_cap=point(1, 101., y), throat=point(1, 145., y),
                         frame_left=point(1, 185., y-20.), frame_right=point(1, 185., y+20.))
            return row

        def back(row):
            return observations([row], [1280, 720], META, 'right', collect=True)[0]['_options']['back']

        row = fixture()
        copy_before = copy.deepcopy(row)
        choices = back(row)
        self.assertEqual(row, copy_before)
        self.assertEqual(len(choices), 1)
        self.assertEqual(choices[0][0]['grip_center'][1], 220)
        self.assertEqual(choices[0][1]['source'], 'front_crop')
        for change in (dict(frame_id=12), dict(source_time={}), dict(model_sha256='0'*64),
                       dict(input_region={}), dict(coordinate_space='crop'), dict(is_recovered=True)):
            row = fixture()
            row['racket_pose']['speed_observation'].update(change)
            self.assertFalse(back(row), change)
        for change in (dict(is_recovered=True), dict(input_region={}), dict(view='front'),
                       dict(source_frame_id=12), dict(confidence=.24)):
            row = fixture()
            row['racket_pose']['speed_observation']['candidates'][1].update(change)
            self.assertFalse(back(row), change)
        row = fixture()
        row['racket_pose']['speed_observation']['candidates'][1]['keypoints']['head_top']['x'] = 705.
        self.assertFalse(back(row))
    def test_closeups_preserve_native_source_resolution_only_when_observed(self):
        image = np.zeros((1440, 2560, 3), np.uint8)
        f = dict(observations=dict(front={'grip_center': [256.73, 483.25]}, back={}),
                 reprojected=dict(back={'grip_center': [632.7, 876.1]}))
        crops = _grips(image, f)
        self.assertEqual(list(crops), ['front'])
        left, top, right, bottom = crops['front']['rect']
        self.assertAlmostEqual((left+right)/2, 256.73, delta=.5)
        self.assertAlmostEqual((top+bottom)/2, 483.25, delta=.5)
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(crops['front']['jpeg']), np.uint8), 1)
        self.assertEqual(decoded.shape, (bottom-top, right-left, 3))

    def test_only_direct_subpixel_points(self):
        p = dict(x=104.375, y=53.001, confidence=.92, source_frame_id=4, observed=True)
        def accepted(**changes):
            return points({'pt': dict(p, **changes)}, ['pt'], 4, [200, 100])[0]
        self.assertEqual(accepted()['pt'], [104.375, 53.001])
        for change in [dict(x=200), dict(source_frame_id=3), dict(is_recovered=True),
                       dict(observed=False), dict(recovered_from_mirror=True), dict(confidence=.3),
                       dict(source='cached'), dict(source='predicted'), dict(measurement_eligible=False)]:
            self.assertFalse(accepted(**change))

    def test_crop_is_reassociated_with_source_and_model_binding(self):
        row = sample(1)
        row['racket_pose']['candidates'] = row['racket_pose']['candidates'][:1]
        original = copy.deepcopy(row)
        def adapt():
            return observations([row], [1280, 720], META, 'right')[0]
        f = adapt()
        self.assertEqual(f['racket_sources']['front']['source'], 'front_crop')
        self.assertEqual(f['racket_sources']['back']['source'], 'full')
        self.assertEqual(row, original)
        row['racket_pose']['speed_observation']['model_sha256'] = 'b'*64
        self.assertFalse(adapt()['observations']['front'])
        row = copy.deepcopy(original)
        row['racket_pose']['source_time']['source_frame_id'] = 0
        self.assertFalse(any(adapt()['observations'].values()))
        row = copy.deepcopy(original)
        row['racket_pose']['model_sha256'] = 'b'*64
        self.assertFalse(any(adapt()['observations'].values()))


class SupplementTests(unittest.TestCase):
    def test_window_is_tied_to_source_contact_excludes_shadows_and_stops_at_gaps(self):
        frames = [dict(frame_id=120+i, pts=.04*i, continuous=i>0) for i in range(10)]
        events = [dict(contact_frame=123), dict(contact_frame=128, is_shadow_swing=True),
                  dict(contact_frame=None)]
        self.assertEqual(contact_window(frames, events), {1: 2, 2: 1, 3: 0, 4: 1, 5: 2})
        self.assertEqual(contact_window(frames, events+[dict(contact_frame=124)])[4], 0)
        frames[2]['continuous'] = False
        frames[5]['pts'] = .25
        self.assertEqual(contact_window(frames, events), {2: 1, 3: 0, 4: 1})
        frames[4]['frame_id'] += 1
        self.assertEqual(contact_window(frames, events), {2: 1, 3: 0})
        frames[3]['pts'] = None
        self.assertFalse(contact_window(frames, events))

    def test_window_budget_excludes_frozen_stereo_and_prioritizes_contacts(self):
        bodies = {v: dict(right_wrist=[2., 3.]) for v in ('front', 'back')}
        frames = [dict(frame_id=i, pts=.04*i, continuous=i>0, body=bodies,
                       geometry_ok=True, reuse_mode='hidden') for i in range(40)]
        frames[0]['reuse_mode'] = 'stereo'
        events = [dict(contact_frame=i) for i in range(0, 40, 4)]
        indices, skipped = _window_budget(frames, events, 'right_wrist')
        self.assertEqual(len(indices), MAX_WINDOW_FRAMES)
        self.assertEqual(len(indices)+skipped, 38)
        self.assertNotIn(0, indices)
        self.assertTrue(set(range(4, 40, 4)).issubset(indices))
        self.assertEqual(len(set(CONTACT_PASS+DEPTH_PASS)), len(CONTACT_PASS)+len(DEPTH_PASS))

    @patch('reconstruction.supplement.supported', return_value=True)
    @patch('reconstruction.supplement._detector')
    @patch('reconstruction.supplement.observe', return_value={})
    @patch('reconstruction.supplement.decoded')
    def test_window_crops_are_separate_and_denser_only_without_direct_depth(self, decode, observe_mock, *_):
        meta = dict(size=[2560, 1440], hand='right', events=[dict(contact_frame=10)])
        body = {v: dict(right_wrist=[1200., 800.]) for v in ('front', 'back')}
        frames = [dict(frame_id=10+i, geometry_ok=True, pts=.04*i, continuous=i>0, body=body,
                       reuse_mode='hidden', joints={'right_wrist': [1., 2., -1.]}, estimated=[],
                       _options=dict(front=[], back=[])) for i in range(4)]
        frames[1]['joints'] = {}
        frames[2]['estimated'] = ['right_wrist']
        decode.return_value = [(i, None, 25.) for i in range(4)]
        def mark(options, *args, stage, **kw):
            options['front'].append(stage)
        with patch('reconstruction.supplement.add_region', side_effect=mark):
            stats = supplement(None, [{}]*4, frames, meta, {}, lambda f, stage: True)
        self.assertEqual(stats['contact_window']['depth_frames'], 2)
        self.assertEqual(stats['contact_window']['crops'], 3*len(CONTACT_PASS)+2*len(DEPTH_PASS))
        self.assertEqual(stats['crops'], observe_mock.call_count)
        self.assertNotIn('_window_options', frames[3])
        for f in frames:
            self.assertEqual(f['_options']['front'], [1]*len(PASSES[0]))

    def test_rotation_restores_subpixel_landmarks_and_box_without_mirror_flip(self):
        frame = np.zeros((180, 240, 3), np.uint8)
        region = SourceRegion('back', (43, 27, 143, 127))
        row = dict(frame_id=42, source_time=dict(source_frame_id=42))
        for angle in range(0, 360, 5):
            theta = math.radians(angle)
            x = 49.5 + math.cos(theta)*10.75 - math.sin(theta)*7.25
            y = 49.5 - math.sin(theta)*10.75 - math.cos(theta)*7.25
            c = dict(box=[40., 40., 60., 60.], keypoints=dict(grip_center=point(42, x, y)))
            model = Mock()
            model.detect.return_value = dict(candidates=[c])
            out = observe(model, frame, region, angle, row, [240, 180])
            grip = out['candidates'][0]['keypoints']['grip_center']
            np.testing.assert_allclose([grip['x'], grip['y']], [103.25, 69.25], atol=1e-8)
            d = 10*(abs(math.cos(theta))+abs(math.sin(theta)))
            np.testing.assert_allclose(out['candidates'][0]['box'], [93-d, 77-d, 93+d, 77+d])
            self.assertFalse(out['input_region']['horizontal_flip'])
            self.assertEqual(model.detect.call_args.args[1:], (42, row['source_time']))

    @patch('reconstruction.supplement.MODEL')
    @patch('reconstruction.supplement._detector')
    @patch('reconstruction.supplement.decoded')
    def test_no_model_on_annotated_mismatched_or_already_covered_frames(self, decode, detector, model):
        model.is_dir.return_value = True
        meta = dict(source_kind='video_file', hashes=dict(video_role='source_video'), size=[240, 180], hand='right')
        session = dict(models=dict(racket_pose=dict(SETTINGS, sha256=DIGEST, path='ignored')))
        self.assertTrue(supported(meta, session))
        self.assertFalse(supported(dict(meta, source_kind='stream'), session))
        self.assertFalse(supported(dict(meta, hashes=dict(video_role='annotated_video')), session))
        for change in (dict(sha256='0'*64), dict(backend='other'), dict(imgsz=320)):
            modified = copy.deepcopy(session)
            modified['models']['racket_pose'].update(change)
            with self.assertRaises(ValueError):
                supplement(None, [], [], meta, modified, Mock())
        decode.assert_not_called()
        wrist = dict(right_wrist=[100., 100.])
        f = dict(geometry_ok=True, pts=1., body=dict(front=wrist, back=wrist), reuse_mode='anchored')
        frames = [dict(f, geometry_ok=False), dict(f, pts=None), dict(f, reuse_mode='stereo'),
                  dict(f, body=dict(front=wrist, back={}))]
        decode.return_value = [(i, None, 25.) for i in range(len(frames))]
        self.assertEqual(supplement(None, [], frames, meta, session, Mock())['crops'], 0)
        detector.assert_not_called()
        decode.return_value = [(0, np.zeros((180, 240, 3), np.uint8), 25.)]
        detector.return_value.detect.return_value = {'candidates': []}
        result = supplement(None, [dict(frame_id=0, source_time={})], [dict(f, _options={})],
                            meta, session, lambda frame, stage: True)
        self.assertEqual(result['crops'], len(PASSES[0]))
        self.assertEqual(result['stereo_by_stage'], [1, 0])


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dir = self.root/'data/analysis_results/control_panel/demo'
        self.dir.mkdir(parents=True)
        self.video = self.root/'data/control_uploads/probe.avi'
        self.video.parent.mkdir()
        self.journal, self.snapshot = self.dir/'frames.jsonl', self.dir/'events.json'
        self.session = dict(session_id='demo', stream_id='court01-main', source=str(self.video))
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (96, 64))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(4):
                writer.write(np.full((64, 96, 3), 25+i*60, np.uint8))
        finally:
            writer.release()
        self.rows = [
            dict(schema_version='tennis.frame.v1', session_id='demo', frame_id=i, source_frame_size=[96, 64],
                 source_time=dict(schema_version='tennis.source-time.v1', source_frame_id=i,
                                  source_kind='video_file', basis='media_pts', quality='reported',
                                  timestamp_seconds=i/25., provider='fixture', exposure_time_verified=False))
            for i in (0, 2, 3)]
        self.event = dict(session_id='demo', event_id=1, start_frame=0, end_frame=3,
                          contact_frame=1, stroke_type='Forehand')
        self.seal()

    def seal(self, stream=False):
        capture = dict(source_kind='stream' if stream else 'video_file', resolution=[96, 64],
                       source=self.session['source'], fps=25.)
        self.journal.write_text(''.join(json.dumps(row)+'\n' for row in self.rows))
        self.snapshot.write_text(json.dumps(dict(session=self.session, events=[self.event])))
        self.manifest = self.dir/'demo_evidence_manifest.json'
        write_session_evidence_manifest(
            str(self.manifest), session=self.session, status='stopped' if stream else 'completed',
            capture=capture, replay={}, artifacts=[
                dict(role=k, path=str(p), required_for_replay=True) for k, p in (
                    ('frame_journal', self.journal), ('event_snapshot', self.snapshot),
                    ('annotated_video' if stream else 'source_video', self.video))])

    def test_export_matches_source_not_journal_index_and_inlines_locally(self):
        original = [sha256_file(p) for p in (self.video, self.journal, self.snapshot, self.manifest)]
        report = build(self.dir, page=0, panel_root=self.root)
        self.assertFalse(report['meta']['can_refine_racket'])
        with self.assertRaisesRegex(ValueError, '不能开启原片补检'):
            build(self.dir, page=0, panel_root=self.root, refine_racket=True)
        self.assertEqual(report['meta']['geometry']['reason'], 'no_snapshot')
        self.assertEqual(report['meta']['events'][0]['observed'], 3)
        self.assertFalse(report['meta']['new_inference'])
        self.assertFalse(report['meta']['coach_eligible'])
        self.assertFalse(report['meta']['accuracy_validated'])
        self.assertNotIn(str(self.root), dumps(report))
        self.assertEqual([f['frame_id'] for f in report['frames']], [0, 2, 3])
        self.assertEqual([f['continuous'] for f in report['frames']], [False, False, True])
        second = cv2.imdecode(np.frombuffer(base64.b64decode(report['images'][1]['jpeg']), np.uint8), 1)
        self.assertAlmostEqual(second.mean(), 145, delta=2)
        out = self.root/'offline'
        report['meta']['events'][0]['stroke_type'] = '</script><img src=x>'
        export(report, out)
        html = (out/'index.html').read_text()
        self.assertNotIn('<script src=', html)
        self.assertNotIn('<link rel="stylesheet"', html)
        self.assertNotIn('</script><img src=x>', html)
        self.assertIn('const MotionTimeline=', html)
        self.assertNotIn('images', json.loads((out/'reconstruction.json').read_text()))
        with self.assertRaises(ValueError):
            export(report, out)
        self.assertEqual([sha256_file(p) for p in (self.video, self.journal, self.snapshot, self.manifest)], original)

    def test_compare_rejects_changed_source_or_clock_and_never_connects_clips(self):
        ref = json.loads(dumps(build(self.dir)))
        reuse, enhanced = copy.deepcopy(ref), copy.deepcopy(ref)
        enhanced['meta']['racket_supplement'] = {'crops': 0}
        trio = [ref, reuse, enhanced]
        check_comparison(trio)
        counts = compare_exports([trio, trio])
        self.assertEqual(counts['stages']['refined']['hidden'], 6)
        self.assertEqual(counts['same_intervals']['before']['angle_deg']['n'], 0)
        enhanced['frames'][2]['pts'] = 100.
        with self.assertRaisesRegex(ValueError, '源帧'):
            check_comparison(trio)
        reuse['meta']['hashes']['video'] = 'x'*64
        with self.assertRaisesRegex(ValueError, '证据'):
            check_comparison(trio)

    def test_invalid_identity_evidence_or_pts_abstains(self):
        with self.assertRaisesRegex(ValueError, '没有逐帧'):
            load_bundle(self.dir, page=1)
        self.journal.write_text(self.journal.read_text().replace('fixture', 'changed'))
        with self.assertRaisesRegex(ValueError, '摘要'):
            load_bundle(self.dir)
        self.rows[1]['source_time']['source_frame_id'] = 4
        self.seal()
        with self.assertRaisesRegex(ValueError, '逐帧身份'):
            load_bundle(self.dir)
        self.rows[1]['source_time']['source_frame_id'] = 2
        self.rows[1]['source_time']['timestamp_seconds'] += .2
        self.seal()
        with self.assertRaisesRegex(ValueError, 'PTS'):
            build(self.dir)
        self.rows[1]['source_time'].update(basis='unavailable', quality='unavailable', timestamp_seconds=None)
        self.seal()
        frames = build(self.dir)['frames']
        self.assertIsNone(frames[1]['pts'])
        self.assertFalse(frames[2]['continuous'])
        self.rows[0] = self.rows[1]
        self.seal()
        with self.assertRaisesRegex(ValueError, '逐帧身份'):
            load_bundle(self.dir)

    def test_reject_event_from_another_session_even_with_new_hash(self):
        self.event['session_id'] = 'other'
        self.seal()
        with self.assertRaisesRegex(ValueError, '事件编号'):
            load_bundle(self.manifest)

    def test_upload_must_be_bound_to_the_session_and_below_allowed_root(self):
        self.video = self.video.rename(self.root/'external.avi')
        self.seal()
        with self.assertRaisesRegex(ValueError, '输入不一致'):
            load_bundle(self.dir)
        self.session['source'] = str(self.video)
        self.seal()
        with self.assertRaisesRegex(ValueError, '上传目录'):
            load_bundle(self.dir, panel_root=self.root)

    def test_stream_preview_requires_verified_write_order_and_frame_count(self):
        self.video = self.video.rename(self.dir/'annotated.avi')
        self.session['source'] = 'private-camera-identifier'
        for row in self.rows:
            row['source_time'].update(source_kind='stream', basis='nominal_fps', quality='estimated')
        self.seal(True)
        with self.assertRaisesRegex(ValueError, '写入记录'):
            build(self.dir)
        for row in self.rows:
            row['output_stage_ms'] = {'encoder_write_ms': .5}
        self.seal(True)
        with self.assertRaisesRegex(ValueError, '写入帧数'):
            build(self.dir)
        # The last recorded source ID need not equal the encoded frame count.
        last = copy.deepcopy(self.rows[-1])
        last['frame_id'] = last['source_time']['source_frame_id'] = 8
        self.rows.append(last)
        self.seal(True)
        report = build(self.dir)
        self.assertFalse(report['meta']['preview']['original_pixels'])
        self.assertNotIn('private-camera-identifier', dumps(report))
        self.assertTrue(all(f['pts'] is None and not f['continuous'] for f in report['frames']))


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.panel = Mock(workspace=Path.cwd())
        self.panel.is_server_stopped.return_value = False
        self.idle = dict(state='stopped', preparation=None, pid=None)

    @patch('control_panel.motion_3d.subprocess.Popen')
    def test_active_preparing_stopped_or_invalid_request_never_spawns(self, popen):
        for status in [dict(self.idle, state='running'), dict(self.idle, preparation='loading'),
                       dict(self.idle, pid=1000)]:
            self.panel.status.return_value = status
            with self.assertRaisesRegex(ValueError, '分析任务优先'):
                render(self.panel, Path.cwd(), 0)
        self.panel.status.return_value = self.idle
        for page in [-1, True, '1', 2.75]:
            with self.assertRaises(ValueError):
                render(self.panel, Path.cwd(), page)
        for value in [1, 'true', None]:
            with self.assertRaisesRegex(ValueError, '布尔'):
                render(self.panel, Path.cwd(), 0, refine_racket=value)
        self.panel.is_server_stopped.return_value = True
        with self.assertRaises(ValueError):
            render(self.panel, Path.cwd(), 0)
        popen.assert_not_called()

    @patch('control_panel.motion_3d.subprocess.Popen')
    def test_analysis_preempts_the_low_priority_child_without_inheriting_secrets(self, popen):
        self.panel.status.side_effect = [self.idle, self.idle, dict(self.idle, state='running')]
        child = popen.return_value
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired('replay', .2), 0]
        with patch.dict('os.environ', {'PRIVATE_TEST_SENTINEL': 'internal'}):
            with self.assertRaisesRegex(ValueError, '分析任务优先'):
                render(self.panel, Path.cwd(), 0, refine_racket=True)
        child.kill.assert_called_once()
        self.assertNotIn('PRIVATE_TEST_SENTINEL', popen.call_args.kwargs['env'])
        self.assertIn('reconstruction', popen.call_args.args[0])
        self.assertIn('--refine-racket', popen.call_args.args[0])
        self.assertEqual(child.wait.call_count, 2)


if __name__ == '__main__':
    unittest.main()
