"""Regression cases for foreground selection and source-bound racket measurements."""
import copy
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from dual_pose_front_candidates import select_front_candidate_coreml, select_front_candidate_ultralytics
from dual_pose_estimator import DualPoseEstimator
from dual_view_biomechanics import COCO_KEYPOINTS, Keypoint
from dual_view_manager import DualViewCropInfo, DualViewFrame, DualViewManager
from joint_racket_2d_live import LiveJointRacket2D
from kinematic_sequence import _racket_evidence
from racket_identity import front_racket_measurement
from racket_resolution import RacketResolver
from racket_temporal_tracker import RacketTemporalTracker
from swing_motion_features import extract_motion_features
from ball_observation_contract import selected_ball_observation
from swing_event_segmenter import _best_contact_frame, _classify_impact_event
from deepseek_evidence_view import _compact_frame
from joint_racket_2d_analysis import analyze_frames
from swing_coach_data_collector import _racket_metrics


class ForegroundTests(unittest.TestCase):
    def setUp(self):
        self.estimator = SimpleNamespace(conf_threshold=.25, _last_valid_front_pose=None)
        self.crop = DualViewCropInfo((600, 0, 1680, 1440), (1080, 1440), (540, 720))
        self.player = {
            "left_shoulder": (320., 120., .9), "right_shoulder": (180., 120., .9),
            "left_hip": (300., 215., .9), "right_hip": (200., 216., .9),
            "right_knee": (195., 283., .95), "right_ankle": (191.75, 360.125, .89),
        }

    def check_both(self, poses, expected, in_mirror=lambda x, y: y <= 660, player_area=None):
        args = (720, 540, self.crop, in_mirror, player_area)
        core = select_front_candidate_coreml(self.estimator, poses, *args)
        points = np.array([[p.get(k, (0., 0., 0.)) for k in COCO_KEYPOINTS.values()] for p in poses])
        ultra = select_front_candidate_ultralytics(self.estimator, points, *args)
        if expected is None:
            self.assertIsNone(core)
            self.assertIsNone(ultra)
        else:
            self.assertIs(core, poses[expected])
            np.testing.assert_array_equal(ultra, points[expected])

    def test_one_complete_leg_below_mirror_recovers_only_the_real_player(self):
        reflected = dict(self.player, right_ankle=(190., 320., .99))
        self.check_both([reflected], None)
        self.check_both([reflected, self.player], 1)
        self.check_both([self.player, reflected], 0)
        self.check_both([self.player], None, lambda x, y: True)

    @staticmethod
    def profile():
        return SimpleNamespace(
            matched=True, enabled=True, match_method="stream_id", frame_size=(2560, 1440),
            configured_frame_size=(2560, 1440),
            points=[(562, 526), (1509, 504), (1824, 1278), (410, 1329)],
            mirror_view={"enabled": True, "reflection_roi": [.21, 0., .6, .31],
                         "polygon": [[.21, 0.], [.60, 0.], [.60, .31], [.21, .31]]})

    def test_search_one_frame_at_a_time_without_overwriting_default_or_explicit_crop(self):
        manager = DualViewManager(stream_profile=self.profile())
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        initial = manager.compute_front_crop_bbox(2560, 1440)
        for i in range(9):
            frame = manager.split_frame(image, frame_id=i, for_inference=True)
            searching = i in (1, 4, 8)
            self.assertEqual(frame.player_area.searching, searching)
            expected = (410, 0, 1824, 1440) if searching else initial
            self.assertEqual(frame.front_info.bbox_orig, expected)
            self.assertTrue(frame.front_source_pixels)
            if searching:
                exact = (120, 120, 780, 940)
                explicit = manager.split_frame(image, frame_id=i, front_crop_bbox=exact)
                self.assertEqual(explicit.front_info.bbox_orig, exact)
                self.assertFalse(explicit.player_area.searching)
            manager.update_player_from_keypoints({})
        self.assertEqual(manager.compute_front_crop_bbox(2560, 1440), initial)
        for field, bad in (("matched", False), ("enabled", False), ("match_method", "default"),
                           ("configured_frame_size", None), ("points", [[5, 5], [8, 9], [7, 5]])):
            prof = self.profile()
            setattr(prof, field, bad)
            manager = DualViewManager(stream_profile=prof)
            manager.update_player_from_keypoints({})
            self.assertIsNone(manager.split_frame(image, frame_id=9).player_area)

    def test_search_requires_a_unique_supported_player_then_resumes_tracking(self):
        m = DualViewManager(stream_profile=self.profile())
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        m.update_player_from_keypoints({})
        f = m.split_frame(image, frame_id=1, for_inference=True)
        area = f.player_area
        self.assertTrue(area.searching)
        self.crop = f.front_info
        def player(x):
            full = {"left_shoulder": (x+45., 280.), "right_shoulder": (x-45., 285.),
                    "left_hip": (x+36., 448.), "right_hip": (x-36., 448.),
                    "right_knee": (x-47., 575.), "right_ankle": (x-59.75, 696.25)}
            return {n: (*f.front_info.map_from_original(*p), .91) for n, p in full.items()}
        right = player(1598.)
        for poses, chosen in [([right], 0), ([right, player(1000.)], None), ([player(1770.)], None),
                              ([{k: v for k, v in right.items() if k != "right_knee"}], None)]:
            self.check_both(poses, chosen, f.is_point_in_mirror_fn, area)
        orig = {k: Keypoint(*self.crop.map_to_original(x, y), score, source_frame_id=1)
                for k, (x, y, score) in right.items()}
        m.update_player_from_keypoints(orig)
        near = m.split_frame(image, frame_id=2, for_inference=True)
        self.assertFalse(near.player_area.searching)
        self.assertGreater(near.front_info.bbox_orig[0], 1000)
        for _ in range(3):
            m.update_player_from_keypoints({})
            self.assertEqual(m.compute_front_crop_bbox(2560, 1440), near.front_info.bbox_orig)
        m.update_player_from_keypoints({})
        self.assertEqual(m.compute_front_crop_bbox(2560, 1440), area.bounds)

    def test_both_hips_and_both_ankles_must_leave_same_side(self):
        mgr = DualViewManager(stream_profile=self.profile())
        area = mgr._player_area_for_frame(2560, 1440)
        self.crop = DualViewCropInfo((0, 0, 1080, 1440), (1080, 1440), (540, 720))
        outside = dict(self.player, left_ankle=(153., 365., .92),
                       left_hip=(181., 214., .95), right_hip=(128., 215., .9))
        self.check_both([outside], None, lambda x, y: False, area)
        for alternate in ((229., 366., .92), (153., 365., .49), (205., 365., .92)):
            self.check_both([dict(outside, left_ankle=alternate)], 0, lambda x, y: False, area)
        self.check_both([outside], 0, lambda x, y: False, None)

    def test_hand_lateral_escape_weak_or_disconnected_leg_cannot_override_mirror(self):
        for patch in ({"right_ankle": (191., 360., .49)}, {"right_knee": (195., 221., .95)},
                      {"right_hip": (200., 301., .9)}, {"right_ankle": (191., 310., .9)}):
            with self.subTest(patch=patch):
                self.check_both([dict(self.player, right_wrist=(195., 375., .95), **patch)], None)
        self.check_both([dict(self.player, right_wrist=(230., 380., .99))], None,
                        lambda x, y: x >= 1000 and y <= 735)

    def test_dynamic_crop_checks_provenance_before_accepting_leg(self):
        manager = DualViewManager(config_dict={"mirror_view": {
            "polygon": [[0., 0.], [1., 0.], [1., .46], [0., .46]]}})
        manager._last_frame_shape = (1440, 2560)
        manager._last_frame_id = 12
        for extra in ({"observed": False}, {"recovered_from_mirror": True},
                      {"source_frame_id": 11}, {"confidence_source": "unavailable"}):
            orig = {k: Keypoint(*self.crop.map_to_original(x, y), score, source_frame_id=12)
                    for k, (x, y, score) in self.player.items()}
            for key, value in extra.items():
                setattr(orig["right_ankle"], key, value)
            self.assertIsNone(manager.update_player_from_keypoints(orig))
        orig["right_ankle"] = Keypoint(983.5, 720.25, .89, source_frame_id=12)
        self.assertEqual(manager.update_player_from_keypoints(orig)[3], 720.25)

    def test_oversized_polygon_requires_independent_matched_player_area_and_full_leg(self):
        profile = SimpleNamespace(
            matched=True, enabled=True, match_method="stream_id", frame_size=(2560, 1440),
            configured_frame_size=(2560, 1440),
            points=[(550., 550.), (1500., 550.), (1500., 1350.), (550., 1350.)],
            mirror_view={"reflection_roi": [.2, 0., .6, .32],
                         "polygon": [[.2, 0.], [.6, 0.], [.6, .53], [.2, .53]]})
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        for change, accept in [({}, True), ({"matched": False}, False), ({"enabled": False}, False),
                               ({"frame_size": (1280, 720)}, False), ({"points": []}, False),
                               ({"configured_frame_size": (1280, 720)}, False),
                               ({"match_method": "default"}, False),
                               ({"mirror_view": dict(profile.mirror_view, reflection_roi=[.2, 0., .6, .51])}, False)]:
            mgr = DualViewManager(stream_profile=SimpleNamespace(**{**vars(profile), **change}))
            frame = mgr.split_frame(image, frame_id=12)
            self.assertTrue(frame.is_point_in_mirror_fn(983.5, 720.25))
            self.check_both([self.player], 0 if accept else None,
                            frame.is_point_in_mirror_fn, frame.player_area)
            self.check_both([dict(self.player, right_knee=(195., 283., .3))], None,
                            frame.is_point_in_mirror_fn, frame.player_area)
            orig = {k: Keypoint(*self.crop.map_to_original(x, y), score, source_frame_id=12)
                    for k, (x, y, score) in self.player.items()}
            self.assertEqual(mgr.update_player_from_keypoints(orig) is not None, accept)


class BackForegroundTests(unittest.TestCase):
    def setUp(self):
        self.front = DualViewCropInfo((600, 0, 1680, 1440), (1080, 1440), (540, 720))
        self.back = DualViewCropInfo((820, 0, 1320, 500), (500, 500), (540, 720), True)
        self.player = {"left_shoulder": (1140., 240.), "right_shoulder": (1010., 240.),
                       "left_hip": (1120., 430.), "right_hip": (1020., 430.),
                       "right_knee": (1000., 562.), "right_ankle": (980.25, 730.)}
        self.image = np.zeros((720, 540, 3), dtype=np.uint8)

    def raw(self, crop, shift=0):
        return {k: (*crop.map_from_original(x, y+shift), .9) for k, (x, y) in self.player.items()
                if not crop.is_horizontally_flipped or k.endswith(("shoulder", "hip"))}

    def frame(self, fid):
        return DualViewFrame(fid, self.image, self.image, self.image, self.front, self.back,
                             is_point_in_mirror_fn=lambda x, y: y <= self.back.bbox_orig[3])

    def estimator(self, mode, candidates):
        est = DualPoseEstimator(backend="mock", stitched_single_pass=mode == "stitched",
                                concurrent=mode == "concurrent")
        self.addCleanup(est.close)
        est.backend = "coreml"
        barrier = threading.Barrier(2, timeout=3) if mode == "concurrent" else None

        def model(output):
            def predict(image):
                if barrier:
                    barrier.wait()
                return output
            return SimpleNamespace(get_keypoints=predict)

        front = [self.raw(self.front)]
        est.model_front = model(front)
        est.model_back = model(candidates)
        est.model_front.get_keypoints_from_stitched_views = lambda *args: (front, candidates)
        return est

    def test_both_inference_paths_drop_duplicate_before_ranking_and_cache(self):
        for mode in ("stitched", "concurrent", "serial"):
            with self.subTest(mode=mode):
                duplicate = self.raw(self.back)
                candidates = [duplicate]
                est = self.estimator(mode, candidates)
                first = est.estimate_dual_pose(self.frame(1))
                self.assertTrue(first.front_pose_orig)
                self.assertEqual(first.back_foreground_rejections, 1)
                self.assertFalse(first.back_pose_orig)
                self.assertFalse(est._last_valid_back_pose)
                self.assertIsNone(getattr(est, "_back_identity_anchor", None))
                candidates.append(self.raw(self.back, -184.5))
                second = est.estimate_dual_pose(self.frame(2))
                self.assertAlmostEqual(second.back_pose_orig["left_shoulder"].y, 55.5)
                self.assertEqual(second.back_foreground_rejections, 1)
                anchor = est._back_identity_anchor
                candidates.pop()
                for fid in (3, 4, 5):
                    held = est.estimate_dual_pose(self.frame(fid)).back_pose_orig["left_shoulder"]
                    self.assertFalse(held.observed)
                    self.assertEqual(held.source_frame_id, 2)
                    self.assertAlmostEqual(held.y, 55.5)
                    self.assertEqual(est._back_identity_anchor, anchor)
                self.assertFalse(est.estimate_dual_pose(self.frame(6)).back_pose_orig)
                self.assertFalse(est._has_back_orientation_anchor)
                candidates.append(self.raw(self.back, -184.5))
                self.assertTrue(est.estimate_dual_pose(self.frame(7)).back_pose_orig)
                self.assertTrue(est._has_back_orientation_anchor)

    def test_truncated_foreground_hips_need_two_matching_shoulders(self):
        self.back = DualViewCropInfo((820, 0, 1320, 375), (500, 375), (540, 720), True)
        raw = self.raw(self.back)
        for k in ("left_hip", "right_hip"):
            raw[k] = (*self.back.map_from_original(self.player[k][0], 350.), .91)
        raw["left_shoulder"], raw["right_shoulder"] = raw["right_shoulder"], raw["left_shoulder"]
        est = self.estimator("stitched", [raw])
        self.assertEqual(est.estimate_dual_pose(self.frame(7)).back_foreground_rejections, 1)
        for name, x in (("left_shoulder", 1055.), ("right_shoulder", 1095.)):
            raw[name] = (*self.back.map_from_original(x, 240.), .92)
        self.assertTrue(est.estimate_dual_pose(self.frame(8)).back_pose_orig)

    def test_cache_and_mirror_recovery_cannot_veto_a_new_back_observation(self):
        est = self.estimator("stitched", [])
        est._source_frame_id = 5
        for change in ({"observed": False}, {"recovered_from_mirror": True},
                       {"source_frame_id": 4}, {"confidence_source": "unavailable"}, {"conf": .49}):
            front = {n: Keypoint(*p, source_frame_id=5) for n, p in self.raw(self.front).items()}
            for k, v in change.items():
                setattr(front["left_hip"], k, v)
            self.assertIsNone(est._fresh_front_torso(front, self.front))


def clock(fid):
    return {"source_kind": "video_file", "schema_version": "tennis.source-time.v1",
            "source_frame_id": fid, "timestamp_seconds": fid * .04,
            "quality": "reported", "basis": "media_pts"}


def point(fid, x, y):
    return {"x": x, "y": y, "confidence": .93, "observed": True, "source_frame_id": fid}


def box(fid, bounds, score=.9, **extra):
    return {"box": bounds, "confidence": score, "observed": True, "source_frame_id": fid, **extra}


class RacketResolutionIdentityTests(unittest.TestCase):
    def test_mirror_jump_requires_immediate_strong_same_track_and_reported_pts(self):
        manager = SimpleNamespace(is_point_in_mirror=lambda x, y, w, h: y <= 445.)
        for change in ("none", "time_gap", "frame_gap", "wrong_id", "source", "track", "elbow", "no_anchor",
                       "missing_source_kind", "invalid_schema", "duplicate_pts", "estimated_pts"):
            with self.subTest(change=change):
                fid = 12 if change == "frame_gap" else 11
                resolver, tracker = RacketResolver(), RacketTemporalTracker({})
                def resolve(items, i, pose, t):
                    return resolver.resolve(items, front_pose=pose, frame_idx=i, source_time=t,
                                            frame_size=(2560, 1440), racket_tracker=tracker, dual_view_mgr=manager)
                if change != "no_anchor":
                    resolve([box(10, [910, 420, 1090, 584], .78, track_id=7)], 10,
                            {"right_wrist": point(10, 1080, 430)}, clock(10))
                fake = box(fid, [916, 308, 1098, 411], .76, track_id=7)
                real = box(fid, [901, 414, 1111, 567], .42, track_id=7)
                if change == "track":
                    fake["track_id"] = 8
                if change == "source":
                    real["source"] = "distinct_model"
                t = clock(fid)
                if change == "wrong_id":
                    t["source_frame_id"] = 10
                if change == "time_gap":
                    t["timestamp_seconds"] += .3
                if change == "missing_source_kind":
                    del t["source_kind"]
                if change == "invalid_schema":
                    t["schema_version"] = "other"
                if change == "duplicate_pts":
                    t["timestamp_seconds"] = clock(10)["timestamp_seconds"]
                if change == "estimated_pts":
                    t["quality"] = "estimated"
                joint = "right_elbow" if change == "elbow" else "right_wrist"
                result = resolve([fake, real], fid, {joint: point(fid, 1079, 427)}, t)
                diag = result.diagnostics["temporal_tracking"]
                if change == "none":
                    self.assertTrue(diag["mirror_jump_avoided"])
                    self.assertEqual(result.racket_box, real["box"])
                    self.assertFalse(result.rackets[0]["measurement_eligible"])
                    self.assertEqual(tracker.anchor["fid"], 10)
                else:
                    self.assertFalse(diag.get("mirror_jump_avoided"))

    def test_backward_and_forward_reject_stale_or_cross_identity(self):
        bounds = [300, 510, 445, 600]
        points = {i: {"right_wrist": point(i, 345, 580)} for i in (4, 5)}
        times = {i: clock(i) for i in (4, 5)}
        for fault in ({"track_id": 3}, {"source": "other"}, {"measurement_eligible": False},
                      {"observed": False}, {"source_frame_id": 2}, {"view": "mirror"},
                      {"coordinate_space": "crop"}, {"is_recovered": True}):
            with self.subTest(fault=fault):
                tracker = RacketTemporalTracker({})
                size = (1280, 720)
                tracker.select([box(4, bounds, track_id=1)], points[4], 4, times[4], size)
                weak = dict(box(5, bounds, .4, track_id=1), **fault)
                self.assertIsNone(tracker.select([weak], points[5], 5, times[5], size)[0])
                frames = {5: box(5, bounds, track_id=1), 4: dict(box(4, bounds, .4, track_id=1), **fault)}
                self.assertFalse(tracker.recover_backward(frames, points, times, size, 5)[0])

    def test_missing_mirror_wrist_cannot_promote_a_distant_high_score_reflection(self):
        # 05.39 f70. Both centers are in the mirror, but the grip is near
        # the lower box. The wrist is missing from the back view.
        manager = SimpleNamespace(is_point_in_mirror=lambda x, y, w, h: y <= 445)
        real = box(70, [873, 396, 951, 476], .81)
        reflection = box(70, [896, 223, 946, 345], .88)
        for items in ([real, reflection], [reflection, real]):
            tracker = RacketTemporalTracker({})
            result = RacketResolver().resolve(
                items, front_pose={"right_wrist": point(70, 943, 394)}, frame_idx=70,
                source_time=clock(70), frame_size=(2560, 1440), racket_tracker=tracker, dual_view_mgr=manager)
            self.assertEqual(result.racket_box, real["box"])
            self.assertEqual(tracker.anchor["box"], real["box"])
            self.assertEqual(result.diagnostics["view_assignment"][items.index(reflection)]["reason"],
                             "closer_front_candidate")

    def test_higher_score_reflection_never_seeds_the_tracker(self):
        # Court 1, 25.10, source frames 100 and 102. The first real box
        # crosses the mirror's lower edge. Repeat with fully overlapping ROI.
        for fid, front, back, real, reflected in [
            (100, (918, 433), (938, 203), [822, 424, 929, 504], [851, 198, 944, 326]),
            (102, (930, 431), (946, 212), [864, 406, 913, 490], [882, 232, 929, 329]),
        ]:
            for boundary in (445, 675):
                tracker = RacketTemporalTracker({})
                manager = SimpleNamespace(is_point_in_mirror=lambda x, y, w, h: y <= boundary)
                result = RacketResolver().resolve(
                    [box(fid, reflected, .92), box(fid, real, .64)],
                    front_pose={"right_wrist": Keypoint(*front, .97, source_frame_id=fid)},
                    back_pose={"right_wrist": Keypoint(*back, .98, source_frame_id=fid)},
                    frame_idx=fid, source_time=clock(fid), frame_size=(2560, 1440),
                    dual_view_mgr=manager, racket_tracker=tracker)
                self.assertEqual(result.racket_box, real)
                self.assertEqual(result.back_racket_box, reflected)
                self.assertEqual(tracker.anchor["box"], real)
                self.assertEqual([d["view"] for d in result.diagnostics["view_assignment"]], ["back", "front"])

    def test_ambiguous_stale_and_projected_hands_do_not_seed_a_track(self):
        candidate = box(7, [800, 200, 900, 280])
        for changes in ({}, {"source_frame_id": 6}, {"recovered_from_mirror": True}, {"observed": False}):
            tracker = RacketTemporalTracker({})
            kp = dict(point(7, 820, 210), **changes)
            result = RacketResolver().resolve(
                [candidate], front_pose={"right_wrist": kp},
                back_pose={"right_wrist": point(7, 870, 250)}, frame_idx=7,
                racket_tracker=tracker, source_time=clock(7))
            self.assertNotEqual(result.status, "observed")
            self.assertIsNone(tracker.anchor)
            if not changes:
                self.assertIsNone(result.back_racket_box)

    def test_front_occlusion_and_malformed_or_old_detection(self):
        raw = box(7, [810, 210, 915, 285])
        kwargs = dict(front_pose={"right_wrist": point(7, 900, 250)}, frame_idx=7)
        result = RacketResolver().resolve([raw], **kwargs)
        self.assertEqual(result.status, "observed")
        self.assertIsNone(result.back_racket_box)
        for change in ({"observed": False}, {"source_frame_id": 6}, {"recovered_from_mirror": True},
                       {"confidence": float("nan")}, {"box": [1, 2, 3]}, {"association_view": "back"},
                       {"view_assignment": "mirror"}, {"measurement_eligible": False},
                       {"view": "back", "association_view": "front"}):
            self.assertNotEqual(RacketResolver().resolve([dict(raw, **change)], **kwargs).status, "observed")


def dual_row(fid=0, *, with_pose=True, with_box=False):
    def candidate(y, score):
        return {"source": "racket_pose_model", "observed": True, "source_frame_id": fid,
                "confidence": score, "keypoints": {
                    "grip_center": point(fid, 120 + fid, y),
                    "sweet_spot": point(fid, 185.25 + fid, y),
                    "head_top": point(fid, 205.25 + fid, y)}}
    row = {"frame_id": fid, "source_time": clock(fid), "source_frame_size": [1280, 720],
           "pose_observation_coordinate_space": "original_source_pixels",
           "pose_observations": {"front": {"right_wrist": point(fid, 120+fid, 400)},
                                 "back": {"right_wrist": point(fid, 120+fid, 220)}}}
    if with_pose:
        row["racket_pose"] = {"status": "observed", "frame_id": fid,
                              "coordinate_space": "original_source_pixels", "view_assignment": "unassigned",
                              "candidates": [candidate(220, .99), candidate(400, .70)]}
    if with_box:
        row["rackets"] = [box(fid, [115+fid, 380, 215+fid, 420])]
    return row


class RacketMeasurementTests(unittest.TestCase):
    def test_shared_box_in_archive_cannot_be_a_direct_measurement(self):
        row = dual_row(with_pose=False, with_box=True)
        row["racket_detection_diagnostics"] = {"back_racket_box": tuple(row["rackets"][0]["box"])}
        self.assertIsNone(front_racket_measurement(row).point)
        self.assertNotIn("racket", _compact_frame(row, {}, {}).get("observations", {}))

    def test_fusion_cannot_rescue_ambiguous_or_rejected_candidates(self):
        for fault in ("conflict", "bad_view", "stale_frame", "malformed", "ineligible"):
            with self.subTest(fault=fault):
                row = dual_row()
                obs = row["racket_pose"]
                if fault == "conflict":
                    row["pose_observations"]["back"]["right_wrist"] = point(0, 121, 400)
                elif fault == "bad_view":
                    obs["candidates"][1]["view"] = "mirror"
                elif fault == "stale_frame":
                    obs["source_frame_id"] = 1
                elif fault == "malformed":
                    row["racket_pose"] = ["invalid"]
                else:
                    obs["measurement_eligible"] = False
                self.assertIsNone(front_racket_measurement(row).point)
                result = analyze_frames([row], [1280, 720])[0][0]
                self.assertIsNone(result["dual_view_fusion"]["rescued_candidate_index"]["front"])

    def test_coach_uses_only_matched_score_and_never_substitutes_interpolation(self):
        row = dual_row(with_box=True)
        f = extract_motion_features([row])[0]
        out = _compact_frame(row, f, {})["observations"]["racket"]
        self.assertEqual(out["point_type"], "sweet_spot_7pt")
        self.assertEqual(out["confidence"], .70)
        self.assertEqual(out["center"], [185.25, 400])
        f["racket_center_source"] = "interpolated"
        self.assertNotIn("racket", _compact_frame(row, f, {}).get("observations", {}))
        metrics = _racket_metrics([f], 0, 0, {0: f})
        self.assertIsNone(metrics["racket_center_at_contact"])
        self.assertIsNone(metrics["racket_lag_at_contact"])

    def test_tracked_box_only_vetoes_if_current_and_on_grip(self):
        weak = box(0, [100., 391., 142., 435.], .42, temporal_recovery={"anchor_age_seconds": .04},
                   measurement_eligible=False)
        row = dual_row()
        row["rackets"] = [weak]
        result = front_racket_measurement(row)
        self.assertIsNone(result.point)
        self.assertEqual(result.association["reason"], "landmark_conflicts_with_tracked_box")
        for changes in ({"source_frame_id": -1}, {"observed": False}, {"box": [18, 22, 31, 35]},
                        {"box": [100, 390, 210, 440]}, {"view": "back"}, {"temporal_recovery": None}):
            row["rackets"] = [dict(weak, **changes)]
            self.assertEqual(front_racket_measurement(row).kind, "sweet_spot_7pt")

    def test_distant_grip_on_small_artifact_must_have_box_support(self):
        row = dual_row()
        keypoints = row["racket_pose"]["candidates"][1]["keypoints"]
        keypoints.update(grip_center=point(0, 181, 400), sweet_spot=point(0, 202, 400))
        self.assertEqual(front_racket_measurement(row).association["reason"], "unsupported_distant_grip")
        row["rackets"] = [box(0, [115, 390, 218, 430])]
        self.assertEqual(front_racket_measurement(row).point, (202, 400))

    def test_kinematic_source_locks_sweet_spot_even_for_faster_box_run(self):
        rows = [dual_row(i, with_pose=i < 5, with_box=i >= 5) for i in range(7)]
        rows[6]["rackets"][0]["box"] = [146, 380, 246, 420]
        result = _racket_evidence(rows, [i*.04 for i in range(len(rows))], .04)
        self.assertLess(result["candidate_peak"]["frame_id"], 5)
        self.assertEqual(result["candidate_peak"]["speed"], 25.)
        self.assertEqual(result["point_source"], "sweet_spot")
        self.assertEqual(result["fixed_measurement_point"], "sweet_spot_7pt")

    def test_reordered_candidates_do_not_change_kinematic_identity(self):
        rows = [dual_row(i) for i in range(10)]
        for r in rows[1::2]:
            r["racket_pose"]["candidates"].reverse()
        frozen = copy.deepcopy(rows)
        features = extract_motion_features(rows)
        self.assertEqual(frozen, rows)
        self.assertEqual([f["racket_association"]["candidate_index"] for f in features], [1, 0] * 5)
        for i, f in enumerate(features):
            self.assertEqual(f["racket_measurement_point"], (185.25+i, 400))
            if i:
                self.assertEqual(f["racket_speed_px_s"], 25.)
        evidence = _racket_evidence(rows, [i*.04 for i in range(10)], .04)
        self.assertEqual(evidence["candidate_peak"]["speed"], 25.)

    def test_unassigned_or_stale_observations_never_win_by_confidence(self):
        for fault in ("no_front", "stale_grip", "view_conflict", "bad_id", "duplicate", "back_label"):
            row = dual_row()
            front = row["racket_pose"]["candidates"][1]
            if fault == "no_front":
                row["pose_observations"]["front"].clear()
            elif fault == "stale_grip":
                front["keypoints"]["grip_center"]["source_frame_id"] = 12
            elif fault == "view_conflict":
                row["pose_observations"]["back"]["right_wrist"] = point(0, 121, 400)
            elif fault == "bad_id":
                front["source_frame_id"] = False
            elif fault == "duplicate":
                row["racket_pose"]["candidates"].append(copy.deepcopy(front))
            else:
                front["association_view"] = "back"
            with self.subTest(fault=fault):
                self.assertIsNone(front_racket_measurement(row).point)

    def test_archive_uses_recorded_assignment_and_rechecks_grip(self):
        row = dual_row(18)
        size = row.pop("source_frame_size")
        row["joint_racket_2d_live"] = LiveJointRacket2D().update(row, size)
        self.assertEqual(front_racket_measurement(row).point, (203.25, 400))
        row["racket_pose"]["candidates"].reverse()
        self.assertIsNone(front_racket_measurement(row).point)
        row["joint_racket_2d_live"]["assignment"] = {"candidate_index": None, "status": "unavailable"}
        self.assertIsNone(front_racket_measurement(row).point)

    def test_front_box_can_refute_off_hand_false_positive_but_old_box_cannot(self):
        row = dual_row(with_box=True)
        row["pose_observations"]["front"]["left_wrist"] = point(0, 400, 400)
        row["racket_pose"]["candidates"][1]["keypoints"].update(
            grip_center=point(0, 405, 400), sweet_spot=point(0, 413, 321))
        self.assertEqual(front_racket_measurement(row).point, (165., 400.))
        row["rackets"][0]["observed"] = False
        self.assertEqual(front_racket_measurement(row).point, (413, 321))

    def test_unsupported_torso_pattern_and_real_two_handed_overlap(self):
        row = dual_row()
        body = row["pose_observations"]["front"]
        body.update(left_wrist=point(0, 270, 410), left_shoulder=point(0, 250, 300),
                    right_shoulder=point(0, 150, 300), left_hip=point(0, 250, 480),
                    right_hip=point(0, 150, 480))
        self.assertEqual(front_racket_measurement(row, dominant_hand="right").point, (185.25, 400))
        self.assertIsNone(front_racket_measurement(row, dominant_hand="left").point)
        body["left_wrist"] = point(0, 133, 401)
        self.assertEqual(front_racket_measurement(row, dominant_hand="left").point, (185.25, 400))

    def test_switches_only_allow_independent_paired_boxes_for_candidate_motion(self):
        rows = [dual_row(0, with_box=True), dual_row(1, with_pose=False, with_box=True)]
        for both in (True, False):
            if not both:
                del rows[0]["rackets"]
            a, b = extract_motion_features(rows, homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.assertEqual(a["racket_measurement_point_type"], "sweet_spot_7pt")
            self.assertIsNone(b["racket_speed_px_s"])
            self.assertIsNone(b["racket_speed_mps"])
            self.assertEqual(b["racket_speed_time_basis"], "racket_identity_changed")
            self.assertEqual(b["candidate_motion"]["racket_rate_from_paired_boxes"], both)
            self.assertAlmostEqual(b["candidate_motion"]["racket_rate"], 1 if both else 0)
            self.assertIsNone(_racket_evidence(rows, [0., .04], .04)["candidate_peak"])

    def test_gap_and_track_change_cannot_bridge_different_points(self):
        rows = [dual_row(0), dual_row(1, with_pose=False), dual_row(2, with_pose=False, with_box=True)]
        self.assertEqual(extract_motion_features(rows)[1]["racket_center_source"], "missing")
        boxes = [dual_row(i, with_pose=False, with_box=True) for i in range(2)]
        for i, row in enumerate(boxes):
            row["rackets"][0]["track_id"] = i
        self.assertIsNone(extract_motion_features(boxes)[1]["racket_speed_px_s"])
        for extra in ({"association_view": "back"}, {"measurement_eligible": False},
                      {"observed": False}, {"source_frame_id": 3}, {"recovered_from_mirror": True}):
            row = dual_row(1, with_pose=False, with_box=True)
            row["racket"] = row["rackets"][0]["box"]
            row["rackets"][0].update(extra)
            self.assertIsNone(front_racket_measurement(row).point)


class RacketReviewAnchorTests(unittest.TestCase):
    def features(self, start=0):
        rows = []
        for j in range(12):
            fid = start+j
            row = dual_row(fid, with_pose=False, with_box=j in (4, 5))
            ball = {1: 702, 2: 632, 7: 640, 8: 709}.get(j)
            observed = {"position": [171, ball], "observed": True, "model_confidence": .9,
                        "source": "model_detection", "source_frame_id": fid} if ball else None
            row["ball_observation"] = selected_ball_observation(observed, fid)
            if j == 5:
                row["rackets"][0]["box"] = [115, 392, 215, 478]
            rows.append(row)
        return extract_motion_features(rows)

    def anchor(self, features):
        evidence = {}
        return _best_contact_frame(features, 0, len(features)-1, len(features)-2, evidence), evidence

    def test_gap_is_for_review_and_cannot_supply_contact_or_ball(self):
        fs = self.features()
        before = copy.deepcopy(fs)
        selected, evidence = self.anchor(fs)
        self.assertEqual(selected, 5)
        self.assertIsNone(evidence["selected_score"])
        gap = evidence["racket_gap_review"]
        self.assertFalse(gap["measurement_eligible"])
        self.assertEqual(gap["observed_ball_frame_ids"], [1, 2, 7, 8])
        self.assertEqual(gap["racket_frame_ids"], [4, 5])
        self.assertEqual(fs, before)
        self.assertFalse(fs[5]["ball"])
        self.assertEqual(fs[5]["contact_score"], 0.)
        result = _classify_impact_event(fs, 0, 11, 5, 25.)
        self.assertEqual(result["contact_status"], "unknown")
        self.assertFalse(result["is_valid_contact"])
        fs[9]["contact_score"] = .2
        self.assertEqual(self.anchor(fs)[0], 9)

    def test_discontinuous_or_ambiguous_evidence_keeps_motion_peak(self):
        for fault in ("track", "source", "kind", "unobserved", "stale", "clock", "long", "gap", "wrist",
                      "no_turn", "ambiguous", "reordered", "wrong_source_ball", "far", "no_pair"):
            with self.subTest(fault=fault):
                fs = self.features()
                if fault == "track":
                    fs[4]["racket_track_id"] = 12
                elif fault == "source":
                    fs[4]["racket_support_box"]["source"] = "other"
                elif fault == "kind":
                    fs[5]["racket_measurement_point_type"] = "head_top_7pt"
                elif fault == "unobserved":
                    fs[4]["racket_center_source"] = "interpolated"
                elif fault == "stale":
                    fs[5]["racket_support_box"]["source_frame_id"] = 4
                elif fault == "clock":
                    fs[5]["source_time"]["quality"] = "estimated"
                elif fault == "long":
                    for f in fs[5:]:
                        f["source_time"]["timestamp_seconds"] += .3
                elif fault == "gap":
                    fs.pop(6)
                elif fault == "wrist":
                    fs[4]["wrist"] = [300, 400]
                elif fault == "no_turn":
                    fs[8]["ball_observation"]["position"][1] = 580
                elif fault == "ambiguous":
                    fs.extend(self.features(12))
                elif fault == "reordered":
                    fs[4], fs[5] = fs[5], fs[4]
                elif fault == "wrong_source_ball":
                    fs[2]["ball_observation"]["source_frame_id"] = 1
                elif fault == "far":
                    fs[7]["ball_observation"]["position"][0] = 1020
                elif fault == "no_pair":
                    fs[4]["racket_support_box"] = None
                selected, evidence = self.anchor(fs)
                self.assertEqual(selected, fs[-2]["frame_id"])
                self.assertNotIn("racket_gap_review", evidence)


if __name__ == "__main__":
    unittest.main()
