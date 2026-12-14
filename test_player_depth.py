"""Synthetic floor observations, fixed camera binding, motion gaps and stale data."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from camera_geometry import applied_camera_geometry
from mirror_depth_visualization import preview_camera, render_session_mirror_depth
from player_depth import PlayerDepth, attach_event_depth


class PlayerDepthTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(Path(__file__).with_name('configs').joinpath('yolo26_tennis_config.yaml').read_text())
        self.roi = SimpleNamespace(stream_id='court01-main', frame_size=[2560, 1440], configured_frame_size=[2560, 1440],
                                   match_method='stream_id', matched=True, enabled=True, has_mirror_view=False,
                                   points=[], exclusion_polygons=[])
        self.session = dict(stream_id=self.roi.stream_id, camera_geometry=applied_camera_geometry(self.roi, self.config))
        self.model = PlayerDepth.for_session(self.session)
        self.image = np.full((1440, 2560, 3), 168, dtype=np.uint8)
        self.image[900:993,930:958] = 25
        self.image[900:996,1100:1128] = 25

    def frame(self, i):
        front = {side+'_ankle': dict(observed=True, source_frame_id=i, x=x, y=952., confidence=.9,
                                     recovered_from_mirror=False) for side,x in [('left',1113.),('right',946.)]}
        return dict(frame_id=i, source_time=dict(source_frame_id=i), source_frame_size=[2560,1440],
                    pose_observation_coordinate_space='original_source_pixels', pose_observations=dict(front=front))

    def test_observed_pair_and_geometry(self):
        obs = self.model.observe(self.frame(7),self.image,7)
        self.assertIsNone(obs['reason'])
        self.assertEqual(obs['shoe_edges_px']['right'], [943.5,991.])
        self.assertAlmostEqual(obs['player_y_m'] + obs['distance_to_mirror_m'],6.81)
        self.assertAlmostEqual(obs['virtual_y_m']+obs['player_y_m'],13.62)
        self.assertFalse(obs['coach_eligible'] or obs['ground_contact_verified'])
        self.assertEqual(preview_camera(self.config,self.roi.stream_id,self.roi.frame_size)['wall_y'],6.81)

    def test_wrong_camera_size_and_history_do_not_bind(self):
        for extra in [dict(history_key='past'),{}]:
            self.config['roi_settings'].update(extra)
            if not extra:
                self.config['roi_settings'].pop('history_key')
                self.roi.frame_size=[1280,720]
            self.assertNotIn('mirror_wall_depth_m',applied_camera_geometry(self.roi,self.config))
        self.roi.frame_size=[2560,1440]
        self.roi.stream_id='court02-main'
        self.assertNotIn('mirror_wall_depth_m',applied_camera_geometry(self.roi,self.config))

    def test_bad_identity_recovery_occlusion_and_boundary(self):
        row=self.frame(9)
        self.assertEqual(self.model.observe(row,self.image,8)['reason'],'unverified_source')
        for change in (dict(recovered_from_mirror=True),dict(source_frame_id=None),dict(confidence=.25)):
            row=self.frame(9)
            row['pose_observations']['front']['left_ankle'].update(change)
            self.assertEqual(self.model.observe(row,self.image,9)['reason'],'unverified_ankle')
        row=self.frame(9)
        self.image[954:996,1100:1128]=168
        self.assertEqual(self.model.observe(row,self.image,9)['reason'],'shoe_not_resolved')
        self.image[954:964,1100:1128]=25
        self.image[900:993,930:958]=168
        self.image[860:921,930:958]=25
        row['pose_observations']['front']['right_ankle']['y']=880
        self.assertEqual(self.model.observe(row,self.image,9)['reason'],'outside_footprint')

    def test_missing_contact_never_uses_neighbor_and_manual_reanchor(self):
        rows=[self.frame(i) for i in (3,5)]
        for r in rows:
            r['player_depth']=self.model.observe(r,self.image,r['frame_id'])
        event=dict(start_frame=3, end_frame=5, contact_frame=4)
        attach_event_depth(event,rows,self.session)
        depth=event['player_depth']
        self.assertEqual(depth['missing_frames'],1)
        self.assertIsNone(depth['player_y_m'])
        self.assertEqual(depth['reason'],'missing_frame')
        event['contact_frame']=5
        attach_event_depth(event,rows,self.session)
        self.assertIsNotNone(event['player_depth']['player_y_m'])
        report=render_session_mirror_depth(self.session,[event],None,'demo')
        self.assertIn('镜距 6.81 m',report)
        self.assertNotIn('4.68m',report)
        rows[-1]['player_depth']['geometry_sha256']='wrong'
        attach_event_depth(event,rows,self.session)
        self.assertIsNone(event['player_depth']['player_y_m'])
        self.session['camera_geometry']['mirror_wall_depth_m']=6.2
        attach_event_depth(event,rows,self.session)
        self.assertNotIn('player_depth',event)
