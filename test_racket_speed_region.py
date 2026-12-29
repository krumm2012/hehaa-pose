"""Synthetic dual-view source observations, with the primary and speed passes isolated."""
import copy
import unittest
from unittest.mock import Mock

import numpy as np

from kinematic_sequence import _racket_evidence
from racket_pose_regions import SourceRegion, observe_speed_region, offline_speed_region
from session_speed_trend import speed_contract
from swing_motion_features import extract_motion_features
from test_racket_identity import dual_row, point
from test_racket_speed_quality import event


REGION = SourceRegion('front', (80, 100, 700, 630)).metadata([1280, 720])
MODEL = 'a' * 64
META = {'models': {'racket_pose': {'mode': 'shadow', 'sha256': MODEL, 'speed_region': REGION}}}


def sample(fid):
    row = dual_row(fid, with_box=True)
    row['racket_speed_region'] = REGION
    full = row['racket_pose']
    full.update(model_sha256=MODEL, source_time=copy.deepcopy(row['source_time']))
    extra = copy.deepcopy(full)
    full['speed_observation'] = extra
    extra['input_region'] = REGION
    # The two sources deliberately have different displacements. Keep a
    # higher-confidence mirror candidate, and change the array order.
    for item in extra['candidates']:
        grip = item['keypoints']['grip_center']
        item.update(input_region=REGION, box=[100, grip['y']-50, 260, grip['y']+50])
    extra['candidates'][1]['keypoints']['sweet_spot']['x'] = 175.5 + 4*fid
    extra['candidates'].reverse()
    return row


class SpeedRegionTests(unittest.TestCase):
    def test_scope_is_resolved_camera_plus_original_pixels_only(self):
        config = {'mode': 'shadow', 'ipc_transport': 'shared_memory', 'imgsz': 640,
                  'offline_speed_regions': {'c1': {'source_size': [2560, 1440], 'margin_px': 128}}}
        camera = {'stream_id': 'c1', 'status': 'resolved', 'frame_size': [2560, 1440],
                  'roi': {'enabled': True, 'configured_frame_size': [2560, 1440]},
                  'dual_view': {'front_view': {'default_roi': [.34, .28, .6, .88]},
                                'mirror_view': {'reflection_roi': [.2, .12, .56, .51]}}}
        def plan(c=config, cam=camera, mode='offline', stream=False):
            return offline_speed_region(c, cam, processing_mode=mode, is_stream=stream)
        self.assertEqual(plan()['box'], [742, 275, 1664, 1396])
        self.assertIsNone(plan(stream=True))
        for mode in ('realtime', 'buffered'):
            self.assertIsNone(plan(mode=mode))
        for delta in ({'ipc_transport': 'queue'}, {'mode': 'active'}, {'mode': 'legacy'},
                      {'imgsz': 960}, {'offline_speed_regions': {}}):
            self.assertIsNone(plan(c=dict(config, **delta)))
        for delta in ({'stream_id': 'other'}, {'status': 'unresolved'}, {'dual_view': None},
                      {'frame_size': [1920, 1080]}, {'roi': {'enabled': False}}):
            self.assertIsNone(plan(cam=dict(camera, **delta)))

    def test_pass_reads_native_crop_and_restores_floats_without_mutation(self):
        raw = sample(1)['racket_pose']['speed_observation']
        saved = copy.deepcopy(raw)
        detector = Mock()
        detector.detect.return_value = raw
        frame = np.zeros((720, 1280, 3), np.uint8)
        result = observe_speed_region(detector, frame, 1, raw['source_time'], REGION)
        pixels, fid, clock = detector.detect.call_args.args
        self.assertTrue(np.shares_memory(frame, pixels))
        self.assertEqual((pixels.shape, fid, clock), ((530, 620, 3), 1, raw['source_time']))
        self.assertEqual(result['candidates'][0]['keypoints']['sweet_spot']['x'], 259.5)
        self.assertEqual(saved, raw)
        self.assertEqual(observe_speed_region(detector, frame[:400], 1, clock, REGION)['status'],
                         'speed_region_source_mismatch')
        detector.detect.assert_called_once()

    def test_crop_supplies_speed_without_replacing_contact_or_segmentation_signals(self):
        rows = [sample(i) for i in range(9)]
        rows[4]['racket_pose']['candidates'] = []
        orig = copy.deepcopy(rows)
        base = copy.deepcopy(rows)
        for row in base:
            del row['racket_pose']['speed_observation'], row['racket_speed_region']
        reference = extract_motion_features(base)
        feats = extract_motion_features(rows, session_metadata=META)
        self.assertEqual(rows, orig)
        for old, new in zip(reference, feats):
            for key in ('racket_center', 'racket_speed', 'candidate_motion', 'racket_association',
                        'ball_racket_distance', 'racket_measurement_point', 'racket_speed_interval'):
                self.assertEqual(old[key], new[key], key)
        self.assertEqual(feats[4]['racket_measurement_point_type'], 'box_center')
        self.assertEqual(feats[4]['racket_speed_point'], (191.5, 400))
        self.assertEqual(feats[4]['racket_speed_association']['candidate_index'], 0)
        self.assertEqual([f['racket_speed_px_s'] for f in feats], [None]+[100.]*8)
        speed = event(feats, 4)
        self.assertEqual((speed['sample_count'], speed['contact_px_s'], speed['measurement_point']),
                         (8, 100., 'sweet_spot_7pt'))
        evidence = speed['measurement_evidence']['fields']['contact_px_s']
        self.assertEqual(evidence['source_points'], [(187.5, 400), (191.5, 400)])
        self.assertEqual(speed_contract({'racket_speed': speed})['input_region'], REGION)
        kin = _racket_evidence(rows, [i*.04 for i in range(9)], .04)
        self.assertEqual(kin['coverage'], 1.)
        self.assertEqual(kin['input_region'], REGION)
        self.assertEqual(kin['candidate_peak']['speed'], 100.)

    def test_separated_free_hand_cannot_substitute_for_an_unsupported_grip(self):
        for dominant, other in (('right', 'left'), ('left', 'right')):
            for case in ('outside', 'stale_box', 'no_box', 'supported', 'close_hands', 'near_tie'):
                with self.subTest(dominant=dominant, case=case):
                    rows = [sample(i) for i in range(5)]
                    row = rows[2]
                    pose = row['pose_observations']['front']
                    for side, x in ((dominant, 215), (other, 122)):
                        pose[side + '_wrist'] = point(2, x, 400)
                        pose[side + '_shoulder'] = point(2, x, 260)
                        pose[side + '_hip'] = point(2, x, 350)
                    if case == 'outside':
                        row['rackets'][0]['box'] = [161, 380, 230, 420]
                    elif case == 'stale_box':
                        row['rackets'][0]['source_frame_id'] = 1
                    elif case == 'no_box':
                        row['rackets'] = []
                    elif case in ('close_hands', 'near_tie'):
                        row['rackets'] = []
                        if case == 'close_hands':
                            pose[dominant + '_wrist'] = point(2, 155, 400)
                        else:
                            # Both are inside the 5% view-association radius.
                            pose[dominant + '_wrist'] = point(2, 165, 400)
                            pose[other + '_wrist'] = point(2, 82, 400)
                    fs = extract_motion_features(rows, dominant_hand=dominant, session_metadata=META)
                    rejected = case in ('outside', 'stale_box', 'no_box')
                    self.assertIsNotNone(fs[2]['racket_sweet_spot'])
                    self.assertEqual(fs[2]['racket_speed_association'].get('reason'),
                                     'unsupported_offhand_grip' if rejected else None)
                    self.assertEqual([f['racket_speed_px_s'] for f in fs],
                                     [None, 100., None, None, 100.] if rejected else [None] + [100.] * 4)
                    kin = _racket_evidence(rows, [i*.04 for i in range(5)], .04, dominant_hand=dominant)
                    self.assertEqual(kin['coverage'], .5 if rejected else 1.)

    def test_rejections_never_borrow_the_primary_sweet_spot_or_box(self):
        for failure in ('missing', 'no_candidates', 'stale', 'unobserved', 'mirror', 'other_model',
                        'other_time', 'different_region', 'flipped', 'bad_size', 'weak_grip',
                        'recovered', 'outside', 'conflicting_track', 'wrong_coordinates'):
            with self.subTest(failure=failure):
                rows = [sample(i) for i in range(5)]
                row = rows[2]
                full = row['racket_pose']
                obs = full['speed_observation']
                item = obs['candidates'][0]
                if failure == 'missing':
                    del full['speed_observation']
                elif failure == 'no_candidates':
                    obs['candidates'] = []
                elif failure == 'stale':
                    obs['frame_id'] -= 1
                elif failure == 'unobserved':
                    obs['observed'] = False
                elif failure == 'mirror':
                    obs['candidates'] = obs['candidates'][1:]
                elif failure == 'other_model':
                    obs['model_sha256'] = 'b' * 64
                elif failure == 'other_time':
                    obs['source_time']['timestamp_seconds'] += .01
                elif failure == 'different_region':
                    item['input_region'] = dict(REGION, box=[0, 0, 640, 480])
                elif failure == 'flipped':
                    obs['input_region'] = dict(REGION, horizontal_flip=True)
                elif failure == 'bad_size':
                    row['source_frame_size'] = [1920, 1080]
                elif failure == 'weak_grip':
                    item['keypoints']['grip_center']['confidence'] = .49
                elif failure == 'recovered':
                    item['keypoints']['sweet_spot']['recovered_from_mirror'] = True
                elif failure == 'outside':
                    item['keypoints']['sweet_spot']['x'] = 80
                elif failure == 'conflicting_track':
                    item['track_id'], full['candidates'][1]['track_id'] = 12, 8
                elif failure == 'wrong_coordinates':
                    obs['coordinate_space'] = 'crop'
                fs = extract_motion_features(rows, session_metadata=META)
                self.assertIsNotNone(fs[2]['racket_sweet_spot'])
                self.assertIsNone(fs[2]['racket_speed_point'])
                self.assertEqual([f['racket_speed_px_s'] for f in fs], [None,100.,None,None,100.])
                self.assertIsNone(event(fs, 2)['contact_px_s'])
                self.assertEqual(_racket_evidence(rows, [i*.04 for i in range(5)], .04)['coverage'], .5)

    def test_roi_and_id_are_locked_even_in_short_windows_and_bad_time_is_still_excluded(self):
        rows = [sample(i) for i in range(13)]
        for row in rows[:2]:
            del row['racket_pose']['speed_observation']
        self.assertIsNone(extract_motion_features(rows[:2])[1]['racket_speed_px_s'])
        self.assertEqual(_racket_evidence(rows[:2], [0., .04], .04)['coverage'], 0.)
        rows[4]['racket_pose']['speed_observation']['candidates'][0]['track_id'] = 7
        for clock in (rows[8]['source_time'], rows[8]['racket_pose']['source_time'],
                      rows[8]['racket_pose']['speed_observation']['source_time']):
            clock['timestamp_seconds'] = .281
        fs = extract_motion_features(rows, session_metadata=META)
        self.assertEqual(fs[4]['racket_speed_time_basis'], 'racket_identity_changed')
        self.assertEqual(fs[8]['racket_speed_time_basis'], 'source_interval_short')
        for i in (1, 2, 4, 5, 8):
            self.assertIsNone(fs[i]['racket_speed_px_s'])
            self.assertIsNone(fs[i]['racket_head_speed_kmh'])
