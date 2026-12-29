"""Production profile, synthetic forward projection and fail-closed replay."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from camera_geometry import applied_camera_geometry, geometry_sha256
from ground_reference import map_point_at_height
from report_rendering import _racket_speed_display
from swing_camera import configured_profile, ideal_point, projection
from swing_motion_features import extract_motion_features
from test_physical_speed_homography import source_frame
from test_racket_speed_quality import event


class SwingCameraTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(Path(__file__).with_name('configs').joinpath('yolo26_tennis_config.yaml').read_text())
        self.stream = 'court01-main'
        self.size = [2560, 1440]
        self.roi = SimpleNamespace(stream_id=self.stream, match_method='stream_id', matched=True,
                                   enabled=True, has_mirror_view=False, points=[], exclusion_polygons=[],
                                   frame_size=self.size, configured_frame_size=self.size)
        self.camera = applied_camera_geometry(self.roi, self.config, target_stream_id=self.stream)
        self.profile = self.camera['swing_camera']
        self.session = dict(camera_geometry=self.camera, stream_id=self.stream)
        self.rows = [source_frame(i, 1000+10*i, 850, .04*i) for i in range(4)]

    def test_only_current_resolved_camera_at_native_size(self):
        self.assertIsNone(configured_profile(self.config, 'court02-main', self.size))
        self.assertIsNone(configured_profile(self.config, self.stream, [1280, 720]))
        self.assertNotIn('swing_camera', applied_camera_geometry(self.roi, self.config, target_stream_id='court02-main'))
        self.config['roi_settings']['history_key'] = 'prior-setup'
        self.assertNotIn('swing_camera', applied_camera_geometry(self.roi, self.config))

    def test_seven_observations_and_tolerance(self):
        audit = projection(self.profile)
        self.assertAlmostEqual(audit['rms_reprojection_px'], 4.26010436)
        self.assertAlmostEqual(audit['max_reprojection_px'], 7.09277452)
        self.assertEqual(audit['tolerance_px'], 10.)
        self.assertTrue(audit['eligible'])
        self.assertFalse(audit['accuracy_validated'])
        self.assertFalse(projection(dict(self.profile, tolerance_px=1.))['eligible'])
        self.profile['observations']['mirror_px']['D'][0] += 20.
        self.camera.pop('sha256')
        self.camera['sha256'] = geometry_sha256(self.camera)
        self.assertNotIn('fitted_image_to_ground', projection(self.profile))
        for row in self.rows:
            row['racket_height_m'] = 0.
        self.check_blocked('projection_model_inconsistent')

    def test_known_horizontal_chord_with_radial_distortion(self):
        # Forward camera from the offline solve, independent of the runtime inverse.
        import math
        fit = self.profile['fit']
        sy, cy = math.sin(fit['yaw_rad']), math.cos(fit['yaw_rad'])
        sr, cr = math.sin(fit['roll_rad']), math.cos(fit['roll_rad'])
        sp, cp = math.sin(math.radians(23.29)), math.cos(math.radians(23.29))
        lens = self.profile['intrinsics']
        rows = []
        for i in range(4):
            point = [.4+i*.1, 1.]
            x, y = point[0]-fit['camera_x_m'], point[1]-fit['camera_y_m']
            right, along = x*cy+y*sy, x*sy-y*cy
            down, depth = 2.1*cp-along*sp, 2.1*sp+along*cp
            uv = np.array([right*cr+down*sr, down*cr-right*sr])/depth
            pixel = [1280,720]+lens['f_px']*uv*(1+lens['k1']*(uv@uv))
            audit = projection(self.profile)
            back = map_point_at_height(audit['fitted_image_to_ground'], ideal_point(self.profile, pixel),
                                       1.2, 3.3, audit['camera_xy_m'])
            np.testing.assert_allclose(back, point, atol=1e-10, rtol=0)
            rows.append(source_frame(i, *pixel.tolist(), .04*i))
        features = extract_motion_features(rows, session_metadata=self.session)
        speed = event(features, 2)
        self.assertEqual(speed['contact_kmh'], 9.)
        self.assertEqual(speed['kmh_sample_count'], 3)
        self.assertFalse(speed['coach_eligible'])
        self.assertIn('23.29°', _racket_speed_display(speed)[1])
        self.assertIn('门限 10 px', _racket_speed_display(speed)[1])
        self.assertEqual([f['racket_speed_px_s'] for f in features],
                         [f['racket_speed_px_s'] for f in extract_motion_features(rows)])

    def check_blocked(self, reason):
        feature = extract_motion_features(self.rows, session_metadata=self.session)[1]
        self.assertEqual(feature['racket_speed_calibration_status'], reason)
        self.assertIsNone(feature['racket_head_speed_kmh'])
        self.assertIsNotNone(feature['racket_speed_px_s'])

    def test_invalid_source_and_outside_footprint(self):
        original = copy.deepcopy(self.session)
        self.profile['camera_pitch_deg'] += 1
        self.check_blocked('camera_geometry_hash_mismatch')
        self.session = original
        self.session['stream_id'] = 'court02-main'
        self.check_blocked('source_binding_mismatch')
        self.session['stream_id'] = self.stream
        self.rows[0]['source_frame_size'] = [1280, 720]
        self.check_blocked('source_image_size_mismatch')
        self.rows[0] = source_frame(0, 2100, 850, 0.)
        self.check_blocked('outside_calibrated_footprint')

    def test_no_time_or_measurement_fallback(self):
        self.rows[1]['source_time']['timestamp_seconds'] = 0.
        self.rows[2].pop('racket')
        for row in extract_motion_features(self.rows, session_metadata=self.session):
            self.assertIsNone(row['racket_head_speed_kmh'])
