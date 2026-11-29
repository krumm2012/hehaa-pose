import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
from types import SimpleNamespace

import numpy as np

from dual_pose_estimator import DualPoseEstimator
from dual_view_biomechanics import DualViewBiomechanicsEngine, Keypoint
from dual_view_manager import DualViewCropInfo, DualViewFrame
from dual_view_renderer import DualViewRenderer
from joint_racket_2d_analysis import analyze_frames
from racket_temporal_tracker import RacketTemporalTracker
from swing_event_classifier import classify_swing_event
from test_dual_view_dataset_miner import _make_dual_row
from yolo26n_unified_detector import YOLO26nUnifiedDetector


def media_clock(frame_id, seconds):
    return {
        "schema_version": "tennis.source-time.v1",
        "source_kind": "video_file",
        "source_frame_id": frame_id,
        "timestamp_seconds": seconds,
        "basis": "media_pts",
        "quality": "reported",
    }


def detection_model():
    def predict(inputs):
        index = inputs["image"].getpixel((0, 0))[0]
        active_x = 40 + 8 * index
        rows = [
            [active_x - 3, 100, active_x + 3, 106, .88 if index == 0 else .72, 0],
            [244, 100, 250, 106, .81 if index == 0 else .94, 0],
            [50, 112, 74, 150, .81, 1],
            [233, 112, 257, 150, .36, 1],
        ]
        return {"detections": np.array(rows, dtype=np.float32)}

    with redirect_stdout(StringIO()):
        detector = YOLO26nUnifiedDetector(
            "unused",
            {
                "input_size": 320,
                "ball_class_id": 0,
                "racket_class_id": 1,
                "racket_confidence_threshold": .50,
                "racket_temporal_recovery_enabled": True,
                "racket_temporal_recovery_min_confidence": .25,
                "static_ball_suppression_enabled": False,
                "ball_continuity_distance_px": 90,
            },
            load_model=False,
        )
    detector.model = SimpleNamespace(predict=predict)
    return detector


class DetectorHistoryProperties(unittest.TestCase):
    def test_raw_legacy_packets_preserve_candidates_for_ordered_adoption(self):
        for order, retain in product(((0, 1, 2), (2, 0, 1), (1, 2, 0)), (False, True)):
            with self.subTest(order=order, retain=retain):
                frames = [np.full((320, 320, 3), n, dtype=np.uint8) for n in range(3)]
                detector = detection_model()
                raw = detector.candidate_inference_view()
                packets = {
                    index: raw.external_candidate_packet(
                        frames[index], 100 + index, (320, 320),
                        retain_racket_candidates=retain, racket_source="legacy",
                    )
                    for index in order
                }
                for index, packet in packets.items():
                    self.assertEqual([b["position"][0] for b in packet["balls"]], [40 + 8 * index, 247])
                    self.assertEqual([r["box"][0] for r in packet["rackets"]], [50, 233])
                serial = detection_model()
                for index, frame in enumerate(frames):
                    expected_balls, expected_rackets, _ = serial.detect_unified(
                        frame, retain_racket_candidates=retain,
                    )
                    balls, rackets = detector.adopt_external_packet(
                        packets[index], 100 + index, return_rackets=True,
                        retain_racket_candidates=retain,
                    )
                    self.assertEqual([b["position"][0] for b in balls], [40 + 8 * index])
                    self.assertEqual([r["box"][0] for r in rackets], [50, 233] if retain else [50])
                    self.assertEqual(balls, expected_balls)
                    self.assertEqual(rackets, expected_rackets)


class StrokeHistoryProperties(unittest.TestCase):
    def test_two_hands_keep_anatomical_stroke_when_handedness_or_camera_flips(self):
        for hand, view_sign, scale, stroke, serialized in product(
            ("right", "left"), (-1, 1), (.75, 1.6), ("Forehand", "Two-Handed Backhand"), (False, True),
        ):
            with self.subTest(hand=hand, view_sign=view_sign, scale=scale, stroke=stroke, serialized=serialized):
                anatomical_forehand = -1 if hand == "right" else 1
                side = anatomical_forehand if stroke == "Forehand" else -anatomical_forehand
                joints = {
                    "left_shoulder": (50, 0),
                    "right_shoulder": (-50, 0),
                    "left_hip": (30, 140),
                    "right_hip": (-30, 140),
                    "left_wrist": (side * 60 - 5, 75),
                    "right_wrist": (side * 60 + 5, 75),
                }
                pose = {
                    name: Keypoint(x=320 + view_sign * scale * x, y=100 + scale * y, conf=.9)
                    for name, (x, y) in joints.items()
                }
                if serialized:
                    pose = {name: vars(point) for name, point in pose.items()}
                result = DualViewBiomechanicsEngine(dominant_hand=hand).classify_shot(pose)
                self.assertTrue(result.is_two_handed)
                self.assertEqual(result.shot_type, stroke)

    def test_recovered_wrist_retains_observation_qualification_in_classification(self):
        for hand, observed, allow_recovered in product(("right", "left"), (False, True), (False, True)):
            with self.subTest(hand=hand, observed=observed, allow_recovered=allow_recovered):
                side = 1 if hand == "right" else -1
                other_hand = "left" if hand == "right" else "right"
                pose = {
                    "left_shoulder": Keypoint(260, 100, .9),
                    "right_shoulder": Keypoint(160, 100, .9),
                    "left_hip": Keypoint(250, 240, .9),
                    "right_hip": Keypoint(170, 240, .9),
                    f"{hand}_wrist": Keypoint(210 + side * 60, 180, .9),
                    f"{other_hand}_wrist": Keypoint(
                        210 + side * 62, 180, .9, recovered_from_mirror=True, observed=observed,
                    ),
                }
                result = DualViewBiomechanicsEngine(dominant_hand=hand).classify_shot(
                    pose, allow_recovered=allow_recovered,
                )
                expected_two_handed = observed and allow_recovered
                self.assertEqual(result.is_two_handed, expected_two_handed)
                self.assertEqual(result.shot_type, "Two-Handed Backhand" if expected_two_handed else "Backhand")

    def test_dual_view_backhand_votes_combine_single_and_double_hand_evidence(self):
        for count, confidence, weight in product((8, 12), (.78, .94), (8, 15)):
            with self.subTest(count=count, confidence=confidence, weight=weight):
                strokes = ["Backhand", "Two-Handed Backhand"] * (count // 2)
                rows = [
                    {
                        "frame_id": i, "raw_swing_type": "Forehand",
                        "dual_view_stroke_type": name, "dual_view_confidence": confidence,
                        "dual_view_is_two_handed": name == "Two-Handed Backhand",
                        "wrist_speed": weight,
                    }
                    for i, name in enumerate(strokes)
                ]
                result = classify_swing_event(rows)
                self.assertEqual(result["stroke_type"], "Two-Handed Backhand")

    def test_late_follow_through_cannot_change_preimpact_verdict_across_cadences(self):
        for hz, stride, late_weight in product((24, 30, 60), (1, 4), (10.0, 100.0)):
            with self.subTest(hz=hz, stride=stride, late_weight=late_weight):
                def feature(index, stroke, weight):
                    fid = 30 + index * stride
                    return {
                        "frame_id": fid,
                        "source_time": media_clock(fid, 1 + index / hz),
                        "raw_swing_type": stroke,
                        "dual_view_stroke_type": stroke,
                        "dual_view_confidence": .92,
                        "wrist_speed": weight,
                    }

                core = [feature(i, "Forehand", 6) for i in range(-4, 1)]
                tail = [feature(i, "Two-Handed Backhand", late_weight) for i in range(hz // 5, hz)]
                expected = classify_swing_event(core, contact_frame=30)
                actual = classify_swing_event(core + tail, contact_frame=30)
                self.assertEqual(expected["stroke_type"], "Forehand")
                self.assertEqual(actual["stroke_type"], expected["stroke_type"])
                self.assertEqual(actual["confidence"], expected["confidence"])
                self.assertEqual(
                    actual["evidence"]["classification_context"]["window_evidence"]["source_frame_ids"],
                    [row["frame_id"] for row in core],
                )

    def test_hud_resolved_event_label_is_stable_when_frame_classification_changes(self):
        biomechanics = DualViewBiomechanicsEngine().calculate_dual_biomechanics({}, {})
        for width, event_label in product(
            (400, 540), ("Forehand (Event #1)", "Two-Handed Backhand (Event #2)")
        ):
            with self.subTest(width=width, event_label=event_label):
                blank = np.full((320, width, 3), 60, dtype=np.uint8)
                crop = DualViewCropInfo((0, 0, width, 320), (width, 320), (width, 320))
                frame = DualViewFrame(2, blank, blank, blank, crop, crop)
                renderer = DualViewRenderer(show_skeleton=False, mask_backview_eyes=False)
                rendered = []
                frame_labels = []
                for raw in ("Forehand", "Backhand"):
                    shot = replace(biomechanics.shot_classification, shot_type=raw)
                    pose = SimpleNamespace(biomechanics=replace(biomechanics, shot_classification=shot))
                    rendered.append(renderer.render_dual_frame(frame, pose, event_label=event_label))
                    frame_labels.append(renderer.render_dual_frame(frame, pose))
                np.testing.assert_array_equal(rendered[0], rendered[1])
                self.assertFalse(np.array_equal(frame_labels[0], frame_labels[1]))
                self.assertFalse(np.array_equal(rendered[0], frame_labels[0]))


class MirrorTrackingHistoryProperties(unittest.TestCase):
    def test_mirror_only_never_becomes_observed_front_player(self):
        for origin, gain, mirror_first, has_foreground in product(
            (0, 85), (1, 2), (False, True), (False, True)
        ):
            with self.subTest(origin=origin, gain=gain, mirror_first=mirror_first,
                              has_foreground=has_foreground):
                width, height = 180, 240
                blank = np.zeros((height, width, 3), dtype=np.uint8)
                crop = DualViewCropInfo(
                    (0, origin, width * gain, origin + height * gain),
                    (width * gain, height * gain), (width, height),
                )
                mirror = {
                    name: (x, y, .99) for name, x, y in (
                        ("left_shoulder", 60, 25), ("right_shoulder", 32, 25),
                        ("left_hip", 60, 65), ("right_hip", 32, 65),
                        ("right_wrist", 40, 53),
                    )
                }
                front = {
                    name: (x + 40, y + 115, .81) for name, x, y in (
                        ("left_shoulder", 60, 25), ("right_shoulder", 32, 25),
                        ("left_hip", 60, 80), ("right_hip", 32, 80),
                        ("right_wrist", 40, 53),
                    )
                }
                candidates = [mirror, front] if has_foreground else [mirror]
                if not mirror_first:
                    candidates.reverse()
                model = SimpleNamespace(get_keypoints_from_stitched_views=lambda *_: (candidates, []))
                estimator = DualPoseEstimator(backend="mock", stitched_single_pass=True, concurrent=False)
                estimator.backend, estimator.model_front = "coreml", model
                try:
                    result = estimator.estimate_dual_pose(DualViewFrame(
                        18, blank, blank, blank, crop, crop,
                        is_point_in_mirror_fn=lambda x, y: y < origin + 100 * gain,
                    ))
                    if has_foreground:
                        wrist = result.front_pose_orig["right_wrist"]
                        self.assertTrue(wrist.observed)
                        self.assertEqual((wrist.x, wrist.y, wrist.source_frame_id),
                                         (80 * gain, origin + 168 * gain, 18))
                    else:
                        self.assertEqual(result.front_pose_orig, {})
                finally:
                    estimator.close()

    def test_racket_requires_current_front_wrist_even_with_stronger_mirror_box(self):
        for hand, x, stale in product(("right", "left"), (440, 720, 950), (False, True)):
            with self.subTest(hand=hand, x=x, stale=stale):
                clock = media_clock(12, .48)
                front = {"box": [x - 20, 382, x + 27, 426], "confidence": .72}
                reflected = {"box": [x - 20, 52, x + 27, 96], "confidence": .98}
                pose = {f"{hand}_wrist": {
                    "x": x, "y": 400, "confidence": .9, "observed": True,
                    "source_frame_id": 11 if stale else 12, "confidence_source": "model",
                }}
                selected, _ = RacketTemporalTracker({}).select(
                    [reflected, front], pose, 12, clock, (1280, 720),
                )
                if stale:
                    self.assertIsNone(selected)
                else:
                    self.assertEqual(selected["box"], front["box"])
                    self.assertEqual(selected["source_frame_id"], 12)


class MergedMotionHistoryProperties(unittest.TestCase):
    def test_merged_wrist_suppresses_a_single_teleport_with_measured_cadence(self):
        for dt, step, spike in product((.025, .04), (8, 18), (150, 220)):
            with self.subTest(dt=dt, step=step, spike=spike):
                rows = [_make_dual_row(i, i * dt) for i in range(7)]
                for i, row in enumerate(rows):
                    row["pose_observations"]["front"]["right_wrist"]["x"] += i * step
                rows[3]["pose_observations"]["front"]["right_wrist"]["x"] += spike
                frames, _ = analyze_frames(rows, (2560, 1440))
                middle = frames[3]["dual_view_fusion"]
                self.assertGreater(frames[3]["metrics"]["front"]["wrist_speed_px_s"], step / dt * 3)
                self.assertEqual(middle["body_provenance"]["front"]["right_wrist"], "spike_suppressed_interp")
                for frame in frames:
                    self.assertAlmostEqual(
                        frame["dual_view_fusion"]["kinematics"]["front"]["wrist_speed_px_s"],
                        step / dt, delta=.11,
                    )

    def test_merged_racket_bridges_only_short_gaps_with_contiguous_source_ids(self):
        for dt, gap, contiguous in product((.025, .04), (1, 3, 4), (False, True)):
            with self.subTest(dt=dt, gap=gap, contiguous=contiguous):
                ids = [i if contiguous or i < 3 else i + 1 for i in range(10)]
                rows = [_make_dual_row(fid, fid * dt) for fid in ids]
                for fid, row in zip(ids, rows):
                    for view in row["pose_observations"].values():
                        for point in view.values():
                            point["x"] += 4 * fid
                    for candidate in row["racket_pose"]["candidates"]:
                        for point in candidate["keypoints"].values():
                            point["x"] += 4 * fid
                for row in rows[2:2 + gap]:
                    row["racket_pose"]["candidates"] = []
                frames, _ = analyze_frames(rows, (2560, 1440))
                for frame in frames[2:2 + gap]:
                    fusion = frame["dual_view_fusion"]
                    self.assertIsNone(frame["metrics"]["front"]["sweet_spot_speed_px_s"])
                    if contiguous and gap <= 3:
                        self.assertEqual(fusion["racket_provenance"]["front"], "short_gap_bridged")
                        self.assertAlmostEqual(fusion["kinematics"]["front"]["sweet_spot_speed_px_s"],
                                               4 / dt, delta=.11)
                    else:
                        self.assertIsNone(fusion["merged_racket"]["front"]["sweet_spot"])
                        self.assertIsNone(fusion["kinematics"]["front"]["sweet_spot_speed_px_s"])

    def test_cross_view_racket_grip_follows_the_destination_wrist(self):
        for missing, dx, dy in product(("front", "back"), (-38, 46), (-24, 33)):
            with self.subTest(missing=missing, dx=dx, dy=dy):
                row = _make_dual_row(0)
                wrist = row["pose_observations"][missing]["right_wrist"]
                wrist["x"] += dx
                wrist["y"] += dy
                source = "back" if missing == "front" else "front"
                source_index = 1 if source == "back" else 0
                row["racket_pose"]["candidates"] = [row["racket_pose"]["candidates"][source_index]]
                frames, _ = analyze_frames([row], (2560, 1440))
                frame = frames[0]
                fusion = frame["dual_view_fusion"]
                self.assertIsNone(frame["racket"][missing]["grip_center"])
                self.assertEqual(fusion["racket_provenance"][missing], f"{source}_projected_to_{missing}")
                self.assertEqual(fusion["merged_racket"][missing]["grip_center"], [wrist["x"], wrist["y"]])
