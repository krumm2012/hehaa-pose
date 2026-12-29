"""Adversarial source-time, point identity and camera tests without court data."""
import copy
import json
import math
import unittest

import numpy as np

from camera_geometry import geometry_sha256
from ground_camera_profiles import camera_profile
from ground_reference import normalize_calibration
from image_motion_measurements import racket_physical_velocity, source_intervals
from racket_projection import projection_audit
from swing_biomechanics import _calculate_extended_tier_biomechanics
from swing_motion_features import extract_motion_features
from test_ground_reference import calibration
from test_physical_speed_homography import source_frame
from test_racket_identity import dual_row


def event(features, contact):
    return _calculate_extended_tier_biomechanics(
        features, features[0]['frame_id'], contact, features[-1]['frame_id'], 50.)['racket_head_speed']


def timeline(deltas):
    times = [100.]
    for step in deltas:
        times.append(times[-1] + step)
    return [source_frame(i, 50 + i, 60, t) for i, t in enumerate(times)]


class IntervalTests(unittest.TestCase):
    def test_short_and_long_gop_intervals_do_not_produce_rates_or_metric_chords(self):
        steps = [.04] * 35
        steps[0:3] = [.095, .000390625, .016328125]
        steps[15:18] = [.088, .0025, .013]
        rows = timeline(steps)
        saved = copy.deepcopy(rows)
        fs = extract_motion_features(rows, session_metadata={'ground_calibration': normalize_calibration(calibration())})
        self.assertEqual(rows, saved)
        for end in (1, 2, 3, 16, 17, 18):
            f = fs[end]
            reason = 'source_interval_long' if end in (1,16) else 'source_interval_short'
            self.assertIsNone(f['racket_speed_px_s'])
            self.assertIsNone(f['racket_head_speed_kmh'])
            self.assertEqual(f['racket_speed_interval']['reason'], reason)
            self.assertAlmostEqual(f['racket_speed_interval']['dt_seconds'], steps[end-1])
            self.assertAlmostEqual(f['racket_speed_interval']['reference_seconds'], .04)
            self.assertEqual(f['candidate_motion']['units'], 'px_per_observation')
            self.assertEqual(f['candidate_motion']['racket_rate'], 1.)
        self.assertEqual(fs[19]['racket_speed_px_s'], 25)
        self.assertIsNotNone(fs[19]['racket_head_speed_kmh'])
        speed = event(fs, 17)
        self.assertEqual(speed['time_exclusions'], {'source_interval_long': 2, 'source_interval_short': 4})
        self.assertIsNone(speed['contact_px_s'])
        self.assertEqual(speed['contact_exclusion'], 'source_interval_short')
        json.dumps(speed, allow_nan=False)

    def test_stable_high_fps_vfr_and_real_fast_motion_survive(self):
        for steps in ([1/240]*30, [.035, .045]*15, [.04]*9+[.02, .08]+[.04]*18):
            rows = timeline(steps)
            fs = extract_motion_features(rows)
            self.assertTrue(all(f['racket_speed_px_s'] is not None for f in fs[1:]))
            self.assertAlmostEqual(fs[-1]['racket_speed_px_s'], 1./steps[-1], places=3)
        rows = timeline([.001]*30)
        rows[15]['racket'] = [85, 50, 105, 70]
        self.assertGreater(extract_motion_features(rows)[15]['racket_speed_px_s'], 12000)

    def test_bad_time_or_discontinuity_has_a_reason_even_if_the_point_is_missing(self):
        rows = timeline([.04]*30)
        rows[6]['source_time']['timestamp_seconds'] = rows[5]['source_time']['timestamp_seconds']
        rows[12]['source_time']['timestamp_seconds'] -= 1
        rows[17]['source_time']['source_frame_id'] = 1
        rows[21]['source_time'].update(basis='nominal_fps', quality='estimated')
        rows[6].pop('racket')
        del rows[26]
        fs = extract_motion_features(rows)
        for i in (6, 12, 17, 18, 21, 22, 26):
            self.assertIsNone(fs[i]['racket_speed_px_s'])
            self.assertIsNotNone(fs[i]['racket_speed_interval']['reason'])
        self.assertEqual(fs[26]['racket_speed_interval']['reason'], 'nonconsecutive_observations')
        self.assertEqual(fs[6]['racket_center_source'], 'missing')
        self.assertEqual(fs[6]['racket_speed_interval']['dt_seconds'], 0.)

    def test_anomalous_interval_cannot_be_hidden_by_a_gap_fill(self):
        rows = timeline([.04]*10+[.002]+[.04]*15)
        rows[11].pop('racket')
        self.assertEqual(extract_motion_features(rows)[11]['racket_center_source'], 'missing')
        self.assertEqual(source_intervals(rows)[11]['reason'], 'source_interval_short')

    def test_nominal_stream_can_only_report_estimated_pixel_rates(self):
        rows = timeline([.04]*10)
        for row in rows:
            row['source_time'].update(source_kind='stream', basis='nominal_fps', quality='estimated')
        value = extract_motion_features(rows, session_metadata={'ground_calibration': normalize_calibration(calibration())})[5]
        self.assertEqual(value['racket_speed_time_basis'], 'nominal_fps')
        self.assertIsNone(value['racket_head_speed_kmh'])
        self.assertEqual(value['racket_speed_calibration_status'], 'estimated_time_not_a_speed_measurement')


class FixedPointTests(unittest.TestCase):
    def test_box_and_top_cannot_compete_with_or_bridge_a_sweet_spot(self):
        rows = [dual_row(i, with_pose=i not in (3,4), with_box=True) for i in range(12)]
        for i in (7, 8):
            del rows[i]['racket_pose']['candidates'][1]['keypoints']['sweet_spot']
        fs = extract_motion_features(rows)
        for i in (3, 4, 5, 7, 8, 9):
            self.assertIsNone(fs[i]['racket_speed_px_s'])
        self.assertEqual(fs[8]['racket_measurement_point_type'], 'head_top_7pt')
        self.assertIsNone(fs[8]['racket_speed_point'])
        self.assertEqual(fs[4]['racket_measurement_point_type'], 'box_center')
        self.assertGreater(fs[4]['candidate_motion']['racket_rate'], 0)
        speed = event(fs, 4)
        self.assertEqual(speed['source_frames'], [1,2,6,10,11])
        self.assertEqual(speed['fixed_measurement_point'], 'sweet_spot_7pt')
        self.assertIsNone(speed['contact_px_s'])
        self.assertEqual(speed['max_measurement_point'], 'sweet_spot_7pt')

    def test_seven_point_model_stays_locked_in_an_entirely_empty_window(self):
        rows = [dual_row(i, with_pose=False, with_box=True) for i in range(14)]
        for mode in ('active', 'shadow'):
            fs = extract_motion_features(rows, session_metadata={'models': {'racket_pose': {'mode': mode}}})
            self.assertTrue(all(f['racket_speed_point'] is None for f in fs))
            self.assertIsNone(event(fs, 4)['max_px_s'])
        self.assertEqual(event(extract_motion_features(rows), 4)['fixed_measurement_point'], 'box_center')

    def test_pair_must_be_inside_event_and_contact_fallback_window(self):
        rows = timeline([.04]*20)
        rows[2]['racket'] = [8,50,28,70]
        rows[6]['racket'] = [20,50,40,70]
        fs = extract_motion_features(rows)
        ev = event(fs[3:14], 9)
        self.assertEqual(ev['source_frames'][0], 4)
        self.assertEqual(ev['max_frame_id'], 7)
        self.assertEqual((ev['max_interval']['start_frame_id'], ev['max_interval']['end_frame_id']), (6,7))
        self.assertEqual(ev['contact_window_px_s'], 25.)
        self.assertEqual(ev['measurement_evidence']['fields']['max_px_s']['source_frames'], [6,7])
        self.assertIsNone(event(fs[3:14], 3)['contact_px_s'])


class ProjectionTests(unittest.TestCase):
    def test_consistent_rotated_perspective_and_wrong_camera_height(self):
        doc = calibration()
        doc['image_size'] = [1920,1080]
        a,b = .53,-.25
        rx = np.array([[1,0,0],[0,math.cos(a),-math.sin(a)],[0,math.sin(a),math.cos(a)]])
        ry = np.array([[math.cos(b),0,math.sin(b)],[0,1,0],[-math.sin(b),0,math.cos(b)]])
        rotation = ry @ rx
        scale = 3.1/rotation[2,2]
        pts = []
        for x,y in ((0,0),(3,0),(3,4.8),(0,4.8)):
            p = rotation @ np.array([x-1.5,y-2.4,0.]) + [0,0,scale]
            pts.append((np.array([960,540])+p[:2]*500/p[2]).tolist())
        doc['views']['front']['points'] = pts
        c = normalize_calibration(doc)
        audit = projection_audit(c)
        self.assertTrue(audit['eligible'], audit)
        self.assertAlmostEqual(audit['focal_px_at_height'], 500.)
        self.assertAlmostEqual(audit['angle_deg_at_equal_scale'], 90.)
        self.assertFalse(projection_audit(c, 2.4)['eligible'])
        self.assertFalse(audit['accuracy_validated'])
        rng = np.random.default_rng(42)
        for _ in range(10):
            doc['views']['front']['points'] = (np.array(pts) + rng.uniform(-.5,.5,(4,2))).tolist()
            estimate = projection_audit(normalize_calibration(doc))
            self.assertTrue(estimate['eligible'], estimate)
            self.assertLess(estimate['max_reprojection_px'], 1.)

    def test_both_endpoints_required_in_ground_support(self):
        c = normalize_calibration(calibration())
        fs = extract_motion_features([source_frame(i,x,120,i*.04) for i,x in enumerate([8,10,20,310,311])],
                                     session_metadata={'ground_calibration': c}, assumed_racket_height_m=0.)
        for i in (1,4):
            self.assertIsNone(fs[i]['racket_head_speed_kmh'])
            self.assertIsNotNone(fs[i]['racket_speed_px_s'])
            self.assertEqual(fs[i]['racket_speed_calibration_status'], 'outside_calibrated_footprint')
        self.assertIsNotNone(fs[2]['racket_head_speed_kmh'])
        self.assertTrue(fs[3]['racket_speed_in_footprint'])

    def test_oblique_camera_uses_the_racket_plane_for_both_support_and_speed(self):
        # Forward render a known 20 cm chord without using the inverse mapping.
        # At 1.2 m the entire valid rectangle appears above the floor outline.
        doc = calibration()
        doc.update(image_size=[2560, 1440], width_m=3.3, length_m=4.1)
        a = math.atan2(10.7 - 2.05, 3.1)
        c, s = math.cos(a), math.sin(a)

        def project(x, y, h):
            dx, dy, dz = x - 1.65, y - 10.7, 3.1 - h
            z = -s * dy + c * dz
            return [1280. + 1500 * dx / z, 720. + 1500 * (c * dy + s * dz) / z]

        doc['views']['front']['points'] = [project(x, y, 0.) for x, y in
                                          ((0., 0.), (3.3, 0.), (3.3, 4.1), (0., 4.1))]
        cal = normalize_calibration(doc)
        points = [project(x, 2.05, h) for x, h in
                  ((1.2, 1.2), (1.4, 1.2), (1.4, 0.), (1.6, 0.), (1.8, 1.2))]
        rows = [source_frame(i, x, y, i*.04) for i, (x, y) in enumerate(points)]
        fs = extract_motion_features(rows, session_metadata={'ground_calibration': cal})
        self.assertTrue(fs[1]['racket_speed_geometry_audit']['eligible'])
        self.assertFalse(fs[1]['racket_speed_in_ground_image'])
        self.assertTrue(fs[1]['racket_speed_in_footprint'])
        self.assertAlmostEqual(fs[1]['racket_head_speed_kmh'], 18., places=2)
        self.assertTrue(fs[3]['racket_speed_in_ground_image'])
        for i in (2, 3, 4):
            self.assertFalse(fs[i]['racket_speed_in_footprint'])
            self.assertIsNone(fs[i]['racket_head_speed_kmh'])
            self.assertIsNotNone(fs[i]['racket_speed_px_s'])
        self.assertEqual(event(fs, 1)['outside_footprint_count'], 3)
        self.assertEqual(event(fs, 1)['footprint_test_count'], 4)
        # A small corner error is compatible. The inverse used for distance
        # must agree with the fitted pose, not a separate corner interpolant.
        doc['views']['front']['points'][0][0] += .4
        tilted = normalize_calibration(doc)
        estimate = extract_motion_features(rows, session_metadata={'ground_calibration': tilted})[1]
        self.assertTrue(estimate['racket_speed_in_footprint'])
        self.assertAlmostEqual(estimate['racket_head_speed_kmh'], 18., delta=.08)

    def test_conditional_inconsistency_blocks_elevated_speed_only(self):
        doc = calibration()
        doc['views']['front']['points'] = [[60,20],[310,20],[350,500],[10,500]]
        c = normalize_calibration(doc)
        s = {'ground_calibration': c}
        rows = timeline([.04]*8)
        for i,r in enumerate(rows):
            r['racket'] = [110+i,110,130+i,130]
        ev = event(extract_motion_features(rows, session_metadata=s), 4)
        self.assertEqual(ev['ground_calibration_state'], 'projection_model_inconsistent')
        self.assertIsNotNone(ev['ground_calibration_sha256'])
        self.assertIsNone(ev['max_kmh'])
        self.assertEqual(ev['footprint_test_count'], 0)
        self.assertNotIn('fitted_image_to_ground', ev['geometry_audit'])
        self.assertEqual(ev['max_px_s'], 25.)
        flat = extract_motion_features(rows, session_metadata=s, assumed_racket_height_m=0.)
        self.assertIsNotNone(flat[1]['racket_head_speed_kmh'])

    def test_matrix_fingerprint_binding_and_snapshot_must_agree(self):
        c = normalize_calibration(calibration())
        for reason in ('calibration_matrix_mismatch', 'calibration_id_mismatch',
                       'camera_geometry_hash_mismatch', 'camera_geometry_mismatch',
                       'source_binding_mismatch', 'invalid_calibration_snapshot'):
            copy_c = copy.deepcopy(c)
            s = {'ground_calibration':copy_c}
            if reason == 'calibration_matrix_mismatch':
                copy_c['views']['front']['H'][0][0] *= 1.1
            elif reason == 'calibration_id_mismatch':
                copy_c['width_m'] += .01
            elif reason.startswith('camera_geometry'):
                g = {'ground_reference': {'length_m': 1.}}
                g['sha256'] = 'a'*64 if 'hash' in reason else geometry_sha256(g)
                s['camera_geometry'] = g
            elif reason == 'invalid_calibration_snapshot':
                copy_c.pop('schema')
            else:
                s['stream_id'] = 'another-source'
            f = extract_motion_features(timeline([.04]*8), session_metadata=s)[-1]
            self.assertEqual(f['racket_speed_calibration_status'], reason)
            self.assertIsNone(f['racket_head_speed_kmh'])
            self.assertEqual(f['racket_speed_px_s'], 25)

    def test_rebinding_a_profile_preserves_real_source_revision(self):
        c = normalize_calibration(calibration())
        camera = dict(c['binding'], kind='camera_source', source_id='b'*64)
        rebound = normalize_calibration(dict(c,binding=dict(c['binding'],source_id='d'*64)))
        app = dict(scope='camera_profile', profile_id=camera_profile(c,camera)['profile_id'],
                   input_binding=rebound['binding'], camera_binding=camera,
                   source_calibration_id=c['calibration_id'], source_calibration_binding=c['binding'])
        s = dict(ground_calibration=rebound,ground_calibration_application=app)
        self.assertIsNotNone(extract_motion_features(timeline([.04]*8),session_metadata=s)[1]['racket_head_speed_kmh'])
        app['profile_id'] = 'e'*64
        self.assertEqual(extract_motion_features(timeline([.04]*8),session_metadata=s)[1]['racket_speed_calibration_status'],
                         'application_binding_mismatch')

    def test_invalid_unequal_or_unclamped_elevations(self):
        a,b = timeline([.04])
        mat = np.diag([.01,.01,1.])
        for h in (-.1, 3.1, 5., True, float('nan')):
            self.assertIsNone(racket_physical_velocity(a,b,[10,20],[50,20],mat,h)[0])
        self.assertAlmostEqual(racket_physical_velocity(a,b,[10,20],[50,20],mat,2.79)[0], 1.)
        a['racket_height_m'],b['racket_height_m'] = 1.,1.2
        self.assertIsNone(extract_motion_features([a,b],homography=mat)[1]['racket_head_speed_kmh'])
        fs = extract_motion_features([a, b], session_metadata={'ground_calibration': normalize_calibration(calibration())})
        self.assertIsNone(fs[1]['racket_speed_in_footprint'])
        self.assertEqual(fs[1]['racket_speed_calibration_status'], 'inconsistent_projection_height')
