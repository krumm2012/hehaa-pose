import itertools
import unittest
from dataclasses import replace

import numpy as np

from dual_pose_estimator import DualPoseEstimator
from dual_view_biomechanics import COCO_KEYPOINTS, Keypoint, map_mirror_racket_to_front
from pose_estimator_yolo26 import PoseEstimatorYOLO26
from roi_manager import ROIManager
from test_stitched_dual_pose import _FakeCoreMLModel, _make_det


def translated(points, dx, dy):
    return {name: replace(point, x=point.x + dx, y=point.y + dy) for name, point in points.items()}


class HistoricalVisionProperties(unittest.TestCase):
    def test_back_view_preserves_joint_identity_under_translation_and_label_swaps(self):
        """7a3fb8b corrected temporal swaps and aef2df6 guarded single-frame crossings."""
        joints = {
            'shoulder': (39.5, 0.5), 'elbow': (50, 32), 'wrist': (58, 63),
            'hip': (28, 96), 'knee': (31, 162), 'ankle': (45, 228),
        }
        legs = ('knee', 'ankle')
        estimator = DualPoseEstimator(backend='mock')
        self.addCleanup(estimator.close)
        scenarios = (
            ('correct', (), ()),
            ('crossed_legs', legs, legs),
            ('swapped_body', tuple(joints), ('hip', *legs)),
        )
        for scale, motion, orientation, (scenario, temporal_swaps, anatomical_crossings) in itertools.product(
            (0.75, 1.0, 1.6), ((-125.5, 2.0), (4.75, -99.5), (82.5, 65.25)),
            (1, -1), scenarios,
        ):
            with self.subTest(scale=scale, motion=motion, orientation=orientation, scenario=scenario):
                previous = {
                    f'{side}_{joint}': Keypoint(200 + orientation * sign * scale * x, 160 + scale * y, confidence)
                    for joint, (x, y) in joints.items()
                    for side, sign, confidence in (('left', 1, 0.93), ('right', -1, 0.83))
                }
                expected = translated(previous, *motion)
                current = dict(expected)
                for joint in temporal_swaps:
                    left, right = f'left_{joint}', f'right_{joint}'
                    current[left], current[right] = current[right], current[left]

                estimator._last_valid_back_pose = previous
                estimator._filter_backview_temporal_swap(current)
                self.assertEqual(current, expected)
                estimator._filter_backview_temporal_swap(current)
                self.assertEqual(current, expected)
                # A single-frame crossed torso can occur before temporal history exists.
                crossed = dict(expected)
                for joint in anatomical_crossings:
                    left, right = f'left_{joint}', f'right_{joint}'
                    crossed[left], crossed[right] = crossed[right], crossed[left]
                estimator._enforce_backview_anatomical_consistency(crossed)
                self.assertEqual(crossed, expected)

    def test_racket_projection_preserves_the_side_and_scale_of_the_mirror_offset(self):
        """c88a922 fixed a second horizontal reflection in source-pixel projection."""
        def torso(cx, cy, height):
            return {
                f'{side}_{joint}': Keypoint(cx + sign * 23, cy + offset * height, 0.9)
                for joint, offset in (('shoulder', -0.5), ('hip', 0.5))
                for side, sign in (('left', 1), ('right', -1))
            }

        for zoom, (offset_x, offset_y), (shift_x, shift_y) in itertools.product(
            (0.65, 1.0, 1.9), ((-33.5, 17.25), (24.75, -23.5)), ((0, 0), (190.25, 113.75)),
        ):
            with self.subTest(zoom=zoom, offset=(offset_x, offset_y), shift=(shift_x, shift_y)):
                back_center = (120.0 + shift_x, 120.0 + shift_y)
                front_center = (380.0 + shift_x, 340.0 + shift_y)
                back = torso(*back_center, 80.0)
                front = torso(*front_center, 80.0 * zoom)
                target_x = front_center[0] + zoom * offset_x
                target_y = front_center[1] + zoom * offset_y
                front['right_wrist'] = Keypoint(target_x, target_y, 0.95)
                bx, by = back_center[0] + offset_x, back_center[1] + offset_y
                mapped = map_mirror_racket_to_front(
                    [bx - 11.5, by - 17.25, bx + 11.5, by + 17.25], front, back,
                )
                self.assertIsNotNone(mapped)
                np.testing.assert_allclose(mapped, [
                    target_x - zoom * 11.5, target_y - zoom * 17.25,
                    target_x + zoom * 11.5, target_y + zoom * 17.25,
                ], atol=0.006, rtol=0)

    def test_mirror_exclusion_still_applies_when_airspace_keeps_other_balls(self):
        """9f81af2 excluded reflections and 57c146f preserved airborne candidates."""
        court = ((20, 140), (120, 130), (225, 145), (240, 260), (25, 280))
        mirror = ((120, 70), (170, 70), (170, 160), (120, 160))
        candidates = {'in_court': (80, 180), 'airborne': (60, 90), 'reflection': (150, 90),
                      'mirror_edge': (120, 155), 'ground_reflection': (150, 150), 'outside': (10, 270)}

        for scale, dx, extended in itertools.product((1, 2, 3), (0, 12), (False, True)):
            with self.subTest(scale=scale, dx=dx, extended=extended):
                def transform(point):
                    return point[0] * scale + dx, point[1] * scale

                roi = ROIManager({'roi_settings': {'enabled': True}})
                self.assertTrue(roi.set_roi_points([transform(point) for point in court]))
                self.assertTrue(roi.add_exclusion_polygon([transform(point) for point in mirror], 'mirror'))
                if extended:
                    roi.configure_ball_airspace((260 * scale + dx, 310 * scale))
                detections = [{'position': transform(point), 'id': key} for key, point in candidates.items()]
                accepted = roi.filter_detections_by_roi(detections, 'ball')
                expected = ['in_court', 'airborne'] if extended else ['in_court']
                self.assertEqual([item['id'] for item in accepted], expected)

    def test_stitched_views_invert_different_letterboxes_at_subpixel_precision(self):
        """aef2df6 preserved fractional coordinates and c582584 combined both views."""
        stub = PoseEstimatorYOLO26.__new__(PoseEstimatorYOLO26)
        stub.keypoint_names = [COCO_KEYPOINTS[index] for index in range(17)]
        stub.input_size = (640, 640)
        stub.confidence_threshold = 0.4
        stub.keypoint_confidence = 0.3
        canonical = ((127, 181), (201, 139))
        fractions = ((0.353, 0.613), (0.639, 0.297))

        for gap, sizes in itertools.product((0, 8, 13), (
            ((173, 269), (211, 151)), ((257, 319), (126, 361)), ((161, 573), (201, 129)),
        )):
            with self.subTest(gap=gap, sizes=sizes):
                left_width = (640 - gap) // 2
                right_start = left_width + gap
                slots = ((0, left_width), (right_start, 640 - right_start))
                expected = [(width * fx, height * fy) for (width, height), (fx, fy) in zip(canonical, fractions)]
                points = []
                frames = []
                for (width, height), (start, slot_width), (fx, fy) in zip(sizes, slots, fractions):
                    gain = min(slot_width / width, 640 / height)
                    pad_x = start + (slot_width - round(gain * width)) // 2
                    pad_y = (640 - round(gain * height)) // 2
                    x, y = pad_x + fx * gain * width, pad_y + fy * gain * height
                    points.append(_make_det([x - 10, y - 10, x + 10, y + 10], {'nose': (x, y, 0.9)}))
                    frames.append(np.zeros((height, width, 3), dtype=np.uint8))

                model = _FakeCoreMLModel(np.stack(points[::-1])[None])
                stub.model = model
                front, back = stub.get_keypoints_from_stitched_views(
                    frames[0], canonical[0], frames[1], canonical[1], gap_px=gap,
                )
                self.assertEqual(model.calls, 1)
                self.assertEqual([len(front), len(back)], [1, 1])
                np.testing.assert_allclose([front[0]['nose'][:2], back[0]['nose'][:2]],
                                           expected, atol=1e-4, rtol=0)


if __name__ == '__main__':
    unittest.main()
