import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

import test_local_control_panel
from control_panel.face_suggestion import candidate, suggest_player
from control_panel.video_context import aligned_points, features
from roi_stream_config import resolve_roi_stream_profile


class VideoContextTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.controller = test_local_control_panel.LocalControlPanelTests().make_controller(self.root)
        self.store = self.controller._session_store
        self.upload = self.root / "data/control_uploads" / ("a"*32 + ".avi")
        self.upload.parent.mkdir(exist_ok=True)
        self.original = self.upload.with_name("b"*32 + ".avi")
        frame = np.random.default_rng(15).integers(0, 256, (450, 800, 3), dtype=np.uint8)
        for path, shift in [(self.original, 0), (self.upload, 0), (self.upload.with_name("moved.avi"), 45)]:
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (800,450))
            for _ in range(4):
                out.write(np.roll(frame, shift, axis=1))
            out.release()
        self.payload = dict(video_id=self.upload.name, stream_id="local_video", analysis_mode="lite",
                            output_dir="output", mapped_stream_id="court01-main", algo2_dual_view=True)
        self.profile = dict(stream_id="court01-main", matched=True, enabled=True, frame_size=[800,450],
                            points=[[40,110],[708,111],[770,425],[10,420]],
                            mirror_view={"polygon":[[0,0],[1,0],[1,.2],[0,.2]],
                                         "mask_polygon":[[.1,.1],[.2,.1],[.15,.2]],"enabled":True},
                            front_view={"default_roi":[.2,.2,.8,.8],"enabled":True},
                            exclusion_polygons=[[[5,5],[46,5],[25,36]]])
        self.make_session("first")

    def make_session(self, sid, status="completed", **changes):
        directory = self.store._resolve_session_dir(sid)
        directory.mkdir(parents=True)
        (directory / "test_swing_events.json").write_text(json.dumps({"events":[],"session":{"session_id":sid}}))
        capture = dict(source=str(self.original), roi=dict(self.profile, **changes))
        (directory / "test_evidence_manifest.json").write_text(json.dumps(dict(status=status,capture=capture)))
        self.store.list_sessions()

    def test_history_is_scoped_and_actual_launch_uses_preview_geometry(self):
        current = self.controller.roi_config_path.read_bytes()
        ctx = self.controller.video_context(self.payload)
        self.assertTrue(ctx["suggested"])
        payload = dict(self.payload, history_key=ctx["suggested"])
        preview = self.controller._stream_from_payload(payload)
        self.assertEqual(preview["points"], self.profile["points"])
        self.assertTrue(self.controller.preview(payload).startswith(b"\xff\xd8"))
        with self.assertRaises(ValueError):
            self.controller._stream_from_payload(dict(payload,mapped_stream_id="other"))
        with self.assertRaises(ValueError):
            self.controller._stream_from_payload(dict(payload,history_key="bogus"))
        process = Mock(pid=5,stdout=None)
        process.poll.return_value = None
        with patch("local_control_panel.subprocess.Popen", return_value=process) as spawn, \
                patch.object(self.controller,"_start_log_reader") as reader:
            prepared = self.controller.prepare(payload)
            launch = reader.call_args.args[0]
            self.addCleanup(shutil.rmtree,launch.runtime_directory,True)
            config = yaml.safe_load((launch.runtime_directory/"runtime_config.yaml").read_text())
            roi = resolve_roi_stream_profile(config,str(self.upload),(800,450))
            self.assertTrue(roi.enabled)
            self.assertEqual(roi.as_metadata()["points"],preview["points"])
            self.assertEqual(roi.mirror_view,preview["mirror_view"])
            self.assertEqual(roi.front_view,self.profile["front_view"])
            self.assertEqual(roi.exclusion_polygons[0][1],(46,5))
            self.assertEqual(self.controller.prepare(payload),prepared)
            self.assertEqual(spawn.call_count,1)
        self.assertEqual(current,self.controller.roi_config_path.read_bytes())
        self.upload.write_bytes(b"different content")
        with self.assertRaises(ValueError):
            self.controller._stream_from_payload(payload)

    def test_historical_roi_uses_the_same_ground_profile_as_preview_only_for_original_video(self):
        from ground_calibration_store import GroundCalibrationStore, source_binding
        from test_ground_reference import calibration

        key = self.controller.video_context(self.payload)["suggested"]
        self.assertTrue(key)
        payload = dict(self.payload, history_key=key)
        camera = payload["mapped_stream_id"]
        binding = source_binding(str(self.upload), camera)
        doc = dict(calibration(), binding=binding, image_size=[800, 450],
                   correspondence_confirmed=False, views={
                       "front": {"corner_ids": list("ABCD"), "points": self.profile["points"]}})

        def register(document):
            return self.controller.import_ground_camera_profile({
                "target_stream_id": camera, "calibration": document})["profile"]

        def prepared_ground():
            process = Mock(pid=5, stdout=None)
            process.poll.return_value = None
            with patch("local_control_panel.subprocess.Popen", return_value=process), \
                    patch.object(self.controller, "_start_log_reader") as reader:
                self.controller.prepare(payload)
                launch = reader.call_args.args[0]
                self.addCleanup(shutil.rmtree, launch.runtime_directory, True)
                self.controller._preparation = None
                return yaml.safe_load((launch.runtime_directory / "runtime_config.yaml").read_text())["ground_reference"]

        wrong = register(dict(doc, binding=dict(binding, source_id="f"*64)))
        self.assertEqual(self.controller.ground_info(self.payload)["application"]["profile_id"], wrong["profile_id"])
        for resolver in (self.controller.ground_info, self.controller.ground_preview):
            result = resolver(payload)
            self.assertIsNone(result["calibration"])
            self.assertIsNone(result["application"])
            self.assertIn("未沿用", result["calibration_unavailable_reason"])
        self.assertEqual(prepared_ground(), {})
        private = GroundCalibrationStore(self.root).save(dict(doc, width_m=3.1), binding)
        self.assertEqual(prepared_ground()["calibration"], private)
        self.assertIsNone(self.controller.ground_info(payload)["application"])

        shared = register(doc)
        runtime = prepared_ground()
        self.assertFalse(runtime["calibration"]["correspondence_confirmed"])
        self.assertEqual(runtime["application"]["profile_id"], shared["profile_id"])
        for resolver in (self.controller.ground_info, self.controller.ground_preview):
            result = resolver(payload)
            self.assertEqual(result["calibration"], runtime["calibration"])
            self.assertEqual(result["application"], runtime["application"])
            with self.assertRaises(ValueError):
                resolver(dict(payload, history_key="expired"))

    def test_scene_match_requires_stationary_distributed_evidence(self):
        original = features(self.original)
        self.assertGreater(aligned_points(original, features(self.upload)), 32)
        self.assertEqual(aligned_points(original, features(self.upload.with_name("moved.avi"))), 0)
        self.assertEqual(aligned_points(original,None),0)
        self.upload.write_bytes(self.upload.read_bytes()+b"new container")
        ctx = self.controller.video_context(self.payload)
        self.assertFalse(ctx["profiles"][0]["exact"])
        self.assertTrue(ctx["suggested"])
        self.make_session("second", points=[[30,110],[700,111],[770,425],[10,420]])
        ctx = self.controller.video_context(self.payload)
        self.assertTrue(ctx["ambiguous"])
        self.assertIsNone(ctx["suggested"])

    def test_history_frame_bound_to_current_upload_camera_and_visible_original(self):
        self.upload.write_bytes(self.upload.read_bytes()+b"new container")
        profile = self.controller.video_context(self.payload)["profiles"][0]
        req = dict(self.payload, history_key=profile["key"], reference_key=profile["reference_key"])
        frame = self.controller.video_reference(req)
        self.assertEqual(cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), 1).shape, (450, 800, 3))
        _, size = self.controller.preview_with_size(req)
        self.assertEqual(size, (800, 450))
        for change in (dict(history_key="wrong"), dict(mapped_stream_id="another"),
                       dict(reference_key="bad"), dict(video_id=self.original.name)):
            with self.assertRaises(ValueError):
                self.controller.video_reference(dict(req, **change))
        self.original.write_bytes(b"changed reference")
        with self.assertRaises(ValueError):
            self.controller.video_reference(req)

    def test_unique_owner_and_failed_run_counts(self):
        a,b = [self.store.create_or_update_player({"display_name":n})["player_id"] for n in ("one","two")]
        self.store.assign_session_player({"player_id":a,"session_id":"first"})
        self.make_session("second")
        self.store.assign_session_player({"player_id":a,"session_id":"second"})
        self.assertEqual(self.controller.video_context(self.payload)["player_id"],a)
        self.assertEqual(self.controller.list_sessions()[0]["growth_recordings"],1)
        self.store.assign_session_player({"player_id":b,"session_id":"second"})
        ctx = self.controller.video_context(self.payload)
        self.assertTrue(ctx["owner_conflict"])
        self.assertIsNone(ctx["player_id"])
        self.make_session("failed","failed")
        self.store.assign_session_player({"player_id":a,"session_id":"failed"})
        self.assertEqual(len(self.controller.player_growth(a)["sessions"]),1)

    def test_faces_are_opt_in_and_ambiguous_vectors_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"授权"):
            self.controller.video_context(self.payload,face=True)
        with self.assertRaisesRegex(ValueError,"原片"):
            self.controller.video_context(dict(session_id="../",consent=True),face=True)
        same = [[1.,0.]]*4
        other = [[0.,1.]]*4
        self.assertEqual(candidate(same,{"a":same,"b":other}),"a")
        self.assertIsNone(candidate(same,{"a":same,"b":same}))
        self.assertIsNone(candidate(same[:2],{"a":same}))
        self.assertIsNone(candidate(same,{"b":other}))
        player = self.store.create_or_update_player({"display_name":"one"})["player_id"]
        self.store.assign_session_player({"player_id":player,"session_id":"first"})
        with self.store.db._connect() as conn:
            conn.execute("INSERT INTO player_history_avatars VALUES(?,?)",(player,"first"))
        with patch("control_panel.face_suggestion.load_models",return_value=()), \
                patch("control_panel.face_suggestion.samples",return_value=same):
            self.assertEqual(suggest_player(self.store,self.upload)["player_id"],player)
            self.assertNotIn("player_id",suggest_player(self.store,self.original,exclude_session="first"))
            self.store.assign_session_player({"player_id":"default","session_id":"first"})
            self.assertNotIn("player_id",suggest_player(self.store,self.upload))
