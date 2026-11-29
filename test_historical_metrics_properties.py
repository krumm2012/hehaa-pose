"""Generated regressions for source-time and scoring fixes already on main."""

import copy
import itertools
import unittest

from analysis_data_contracts import SOURCE_TIME_SCHEMA_VERSION
from kinematic_sequence import analyze_kinematic_sequence
from practice_scoring import DIMENSIONS, attach_score
from swing_biomechanics import _calculate_extended_tier_biomechanics
from swing_motion_features import extract_motion_features
from test_kinematic_cross_validation import frames as projected_motion_frames


def reported_time(frame_id, seconds):
    return {
        'schema_version': SOURCE_TIME_SCHEMA_VERSION,
        'source_kind': 'video_file',
        'source_frame_id': frame_id,
        'timestamp_seconds': seconds,
        'basis': 'media_pts',
        'quality': 'reported',
    }


class HistoricalMetricsProperties(unittest.TestCase):
    def test_fresh_racket_landmark_is_independent_of_rejected_box(self):
        """8f0a389: a legacy rejection must not erase fresh seven-point evidence."""
        for fid, box_fault, observation in itertools.product(
            (7, 20, 61), ('unobserved', 'stale', 'invalid_confidence', 'invalid_container'),
            ('sweet_spot', 'head_top', 'stale_point'),
        ):
            with self.subTest(frame=fid, box_fault=box_fault, observation=observation):
                box = [12, 24, 48, 60]
                legacy = {'box': box, 'confidence': .9, 'observed': True, 'source_frame_id': fid}
                if box_fault == 'unobserved':
                    legacy['observed'] = False
                elif box_fault == 'stale':
                    legacy['source_frame_id'] = fid - 1
                elif box_fault == 'invalid_confidence':
                    legacy['confidence'] = float('inf')

                point = (100.25 + fid, 70.5 - fid)
                landmark = observation if observation != 'stale_point' else 'sweet_spot'
                record = {
                    'frame_id': fid,
                    'source_time': reported_time(fid, fid / 25),
                    'racket': box,
                    'rackets': {'box': box} if box_fault == 'invalid_container' else [legacy],
                    'racket_pose': {'frame_id': fid, 'status': 'observed', 'candidates': [{
                        'observed': True, 'source_frame_id': fid, 'confidence': .87,
                        'keypoints': {landmark: {
                            'x': point[0], 'y': point[1], 'observed': True, 'confidence': .8,
                            'source_frame_id': fid - int(observation == 'stale_point'),
                        }},
                    }]},
                }
                feature, = extract_motion_features([record])
                if observation == 'stale_point':
                    self.assertIsNone(feature['racket_measurement_point'])
                    self.assertEqual(feature['racket_measurement_point_type'], 'unavailable')
                else:
                    self.assertEqual(feature['racket_measurement_point'], point)
                    self.assertEqual(feature['racket_measurement_point_type'], f'{landmark}_7pt')

    def test_contact_speed_fallback_follows_media_time_at_each_frame_rate(self):
        """8f0a389: contact, contact-window and whole-event speeds stay distinct."""
        scenarios = {
            'present': (0.0, 200.0, 900.0, 'contact_frame'),
            'window': (None, 200.0, 900.0, 'contact_window_peak'),
            'event': (None, None, 900.0, 'event_peak'),
            'missing': (None, None, None, None),
        }
        for fps, origin, scenario in itertools.product((24, 25, 30, 50, 60), (.4, 31.5), scenarios):
            with self.subTest(fps=fps, media_origin=origin, scenario=scenario):
                contact, window, event, expected_source = scenarios[scenario]
                # The higher event peak is adjacent by frame ID but outside 80ms.
                samples = [(90, -1 / fps, window), (100, 0, contact), (101, .081, event)]
                features = [
                    {'frame_id': fid, 'timestamp': fid / 4,
                     'source_time': reported_time(fid, origin + offset), 'racket_speed_px_s': speed}
                    for fid, offset, speed in samples
                ]
                speed = _calculate_extended_tier_biomechanics(
                    features, 90, 100, 101, body_width=120.0, fps=fps,
                )['racket_head_speed']
                self.assertIn('contact_window_px_s', speed)
                self.assertEqual(speed['contact_px_s'], contact)
                self.assertEqual(speed['contact_window_px_s'], window)
                self.assertEqual(speed['contact_window_frame_id'], 90 if window is not None else None)
                self.assertEqual(speed['max_px_s'], event)
                self.assertEqual(speed['display_speed_source'], expected_source)
                self.assertEqual(speed['display_px_s'], next(
                    (value for value in (contact, window, event) if value is not None), None,
                ))
                self.assertIsNone(speed['contact_kmh'])

    def test_cadence_sensitive_peak_preserves_candidate_time_without_certifying_it(self):
        """9792911: a short PTS interval near a peak retains diagnostic timing."""
        for step, compressed, ratio, origin in itertools.product(
            (.032, .04, .05), ((10, 11), (11, 12)), (.04, .23), (1.5, 144.0),
        ):
            with self.subTest(step=step, compressed=compressed, ratio=ratio, media_origin=origin):
                rows = projected_motion_frames()
                t = origin
                for fid, row in enumerate(rows):
                    if fid:
                        t += step * (ratio if fid in compressed else 1)
                    row['source_time'] = reported_time(fid, t)
                    row['timestamp'] = fid * .3
                snapshot = copy.deepcopy(rows)
                sequence = analyze_kinematic_sequence(rows, 20, 1 / step)
                self.assertEqual(rows, snapshot)
                self.assertEqual(sequence['time_basis'], 'media_pts')
                self.assertEqual(sequence['cadence_audit']['short_interval_source_frames'], list(compressed))
                self.assertEqual(sequence['cross_validation']['reason'], 'cadence_sensitive_peak')
                self.assertIsNone(sequence['is_sequential'])
                self.assertFalse(sequence['coach_eligible'])
                self.assertIsNone(sequence['latency_hip_to_shoulder_ms'])
                hip = sequence.get('candidate_hip_peak_frame')
                shoulder = sequence.get('candidate_shoulder_peak_frame')
                self.assertIsNotNone(hip)
                self.assertIsNotNone(shoulder)
                hip_time = rows[hip]['source_time']['timestamp_seconds']
                shoulder_time = rows[shoulder]['source_time']['timestamp_seconds']
                self.assertAlmostEqual(
                    sequence['candidate_latency_hip_to_shoulder_ms'], (shoulder_time - hip_time) * 1000,
                    delta=.051,
                )

    def test_radar_observations_survive_score_attachment_and_require_separate_review(self):
        """2613cdd: attaching score policy must preserve the display observations."""
        for layout, first, review in itertools.product(
            ('extended_biomechanics', 'metrics'), (0, 19, 71),
            ('unreviewed', 'complete_draft', 'confirmed_incomplete', 'confirmed_complete'),
        ):
            with self.subTest(layout=layout, first_axis=first, review=review):
                axes = {name: first + 3 * offset for offset, name in enumerate(DIMENSIONS)}
                bio = {'metrics': {}}
                bio.setdefault(layout, {})['swing_quality_score'] = {'sub_scores': dict(axes)}
                event = {'biomechanics': bio}
                if review != 'unreviewed':
                    ratings = {name: 1 + offset for offset, name in enumerate(DIMENSIONS)}
                    if review == 'confirmed_incomplete':
                        ratings.pop(DIMENSIONS[-1])
                    event['practice_review'] = {'confirmed': review.startswith('confirmed'), 'ratings': ratings}

                result = attach_score(event)
                self.assertEqual(event['extended_biomechanics']['swing_quality_score']['sub_scores'], axes)
                metric = event['biomechanics']['metrics']['swing_quality_score']
                self.assertEqual(metric['sub_scores'], axes)
                self.assertFalse(metric['coach_eligible'])
                self.assertEqual(result['score'], 60.0 if review == 'confirmed_complete' else None)
