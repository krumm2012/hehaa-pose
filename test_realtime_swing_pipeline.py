import unittest
import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from analysis_data_contracts import (
    EVENT_LOG_SCHEMA_VERSION,
    FRAME_DOCUMENT_SCHEMA_VERSION,
    SWING_EVENT_SCHEMA_VERSION,
)
from local_realtime_coach import LocalRealtimeCoach
from realtime_swing_pipeline import (
    RealtimeEventJournal,
    RealtimeFrameJournal,
    RealtimeSwingEventEngine,
    RealtimeSwingOutputManager,
)


def frame_record(frame_id, wrist_x, label="Forehand", ball=None):
    return {
        "frame_id": frame_id,
        "timestamp": frame_id / 25.0,
        "swing_type": label,
        "ball": ball if ball is not None else [wrist_x + 300, 100],
        "rackets": [{"box": [wrist_x, 90, wrist_x + 12, 112], "confidence": 0.9}],
        "pose": {
            "right_wrist": [wrist_x, 100],
            "left_wrist": [wrist_x - 100, 100],
            "right_shoulder": [20, 80],
            "right_elbow": [wrist_x - 10, 92],
            "left_shoulder": [0, 80],
            "left_hip": [0, 140],
            "right_hip": [20, 140],
        },
    }


class RealtimeSwingEventEngineTests(unittest.TestCase):
    def make_engine(self):
        return RealtimeSwingEventEngine(
            fps=25.0,
            analysis_interval_frames=1,
            settle_frames=3,
            window_frames=80,
            min_peak_energy=8.0,
            active_energy=6.0,
            min_event_frames=4,
            max_internal_gap=1,
            min_event_gap=3,
        )

    def test_emits_completed_swing_once_after_settle_window(self):
        engine = self.make_engine()
        positions = [0, 0, 0, 10, 25, 45, 65, 80, 90, 95, 95, 95, 95, 95, 95, 95]
        emitted = []

        for frame_id, wrist_x in enumerate(positions):
            emitted.extend(engine.push_frame(frame_record(frame_id, wrist_x)))

        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["event_id"], 1)
        self.assertEqual(emitted[0]["stroke_type"], "Forehand")
        self.assertEqual(
            emitted[0]["schema_version"],
            SWING_EVENT_SCHEMA_VERSION,
        )
        self.assertIn(
            "event_emitted_at_unix_ns",
            emitted[0]["timing"],
        )
        self.assertLess(emitted[0]["start_frame"], emitted[0]["end_frame"])

        for frame_id in range(len(positions), len(positions) + 8):
            self.assertEqual(engine.push_frame(frame_record(frame_id, 95)), [])
        self.assertEqual(engine.snapshot()["summary"]["swing_event_count"], 1)

    def test_flush_emits_last_unsettled_swing(self):
        engine = self.make_engine()
        positions = [0, 0, 10, 25, 45, 65, 80, 90]

        for frame_id, wrist_x in enumerate(positions):
            engine.push_frame(frame_record(frame_id, wrist_x))

        emitted = engine.flush()

        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["event_id"], 1)

    def test_offline_replay_never_reports_elapsed_time_since_historical_capture_as_latency(self):
        engine = RealtimeSwingEventEngine(fps=25, analysis_interval_frames=1,
            settle_frames=3, window_frames=80, min_peak_energy=8, active_energy=6,
            min_event_frames=4, max_internal_gap=1, min_event_gap=3,
            coach=LocalRealtimeCoach(), execution_mode='replay')
        positions = [0, 0, 0, 10, 25, 45, 65, 80, 90, 95, 95, 95, 95, 95, 95, 95]
        for fid, x in enumerate(positions):
            row = frame_record(fid, x)
            row['timing'] = {'captured_at_unix_ns': 1_000_000_000}
            engine.push_frame(row)
        engine.flush()
        result = engine.snapshot()
        self.assertTrue(result['events'])
        self.assertFalse(result['summary']['realtime'])
        for event in result['events']:
            self.assertNotIn('contact_capture_to_coach_ms', event['timing'])
            self.assertNotIn('contact_capture_to_event_ms', event['timing'])
            self.assertEqual(event['timing']['latency_scope'], 'offline_replay')

    def test_suppresses_late_secondary_peak_inside_an_emitted_event(self):
        engine = self.make_engine()
        engine._events.append(
            {
                "event_id": 1,
                "start_frame": 20,
                "end_frame": 72,
                "peak_frame": 41,
            }
        )
        engine._emitted_peaks.append(41)

        self.assertTrue(
            engine._is_duplicate(
                {
                    "start_frame": 48,
                    "end_frame": 95,
                    "peak_frame": 69,
                }
            )
        )

    def test_suppresses_rolling_secondary_peak_from_overlapping_published_event(self):
        """Regression for RTSP event #1 33-98 followed by #2 62-131."""
        engine = RealtimeSwingEventEngine(
            fps=25.0,
            min_event_gap=18,
        )
        engine._events.append(
            {
                "event_id": 1,
                "start_frame": 33,
                "end_frame": 98,
                "peak_frame": 67,
            }
        )
        engine._emitted_peaks.append(67)

        self.assertTrue(
            engine._is_duplicate(
                {
                    "start_frame": 62,
                    "end_frame": 131,
                    "peak_frame": 100,
                }
            )
        )

    def test_keeps_non_overlapping_event_beyond_effective_peak_gap(self):
        engine = RealtimeSwingEventEngine(
            fps=25.0,
            min_event_gap=18,
        )
        engine._events.append(
            {
                "event_id": 1,
                "start_frame": 33,
                "end_frame": 98,
                "peak_frame": 67,
            }
        )
        engine._emitted_peaks.append(67)

        self.assertFalse(
            engine._is_duplicate(
                {
                    "start_frame": 105,
                    "end_frame": 155,
                    "peak_frame": 115,
                }
            )
        )

    def test_returns_original_frame_records_for_emitted_event_range(self):
        engine = self.make_engine()
        positions = [0, 0, 0, 10, 25, 45, 65, 80, 90, 95, 95, 95, 95, 95, 95, 95]
        emitted = []

        for frame_id, wrist_x in enumerate(positions):
            record = frame_record(frame_id, wrist_x)
            record["detection_diagnostics"] = {"final_decision": f"frame_{frame_id}"}
            emitted.extend(engine.push_frame(record))

        self.assertEqual(len(emitted), 1)
        event = emitted[0]
        event_frames = engine.frame_records_for_event(event)

        self.assertEqual(
            [row["frame_id"] for row in event_frames],
            list(range(event["start_frame"], event["end_frame"] + 1)),
        )
        self.assertEqual(
            event_frames[0]["detection_diagnostics"]["final_decision"],
            f"frame_{event['start_frame']}",
        )
        event_frames[0]["pose"]["right_wrist"][0] = -1
        self.assertNotEqual(
            engine.frame_records_for_event(event)[0]["pose"]["right_wrist"][0],
            -1,
        )

    def test_emitted_event_contains_local_coach_guidance_when_enabled(self):
        engine = RealtimeSwingEventEngine(
            fps=25.0,
            analysis_interval_frames=1,
            settle_frames=3,
            window_frames=80,
            min_peak_energy=8.0,
            active_energy=6.0,
            min_event_frames=4,
            max_internal_gap=1,
            min_event_gap=3,
            coach=LocalRealtimeCoach(max_chars=15),
        )
        positions = [0, 0, 0, 10, 25, 45, 65, 80, 90, 95, 95, 95, 95, 95, 95]
        emitted = []

        for frame_id, wrist_x in enumerate(positions):
            ball = [wrist_x + 5, 100] if frame_id == 8 else [wrist_x + 300, 100]
            emitted.extend(engine.push_frame(frame_record(frame_id, wrist_x, ball=ball)))

        self.assertEqual(len(emitted), 1)
        self.assertIn("coach_advice", emitted[0])
        self.assertIn("coach_advices", emitted[0])
        self.assertIn("biomechanics", emitted[0])
        self.assertGreaterEqual(len(emitted[0]["coach_advices"]), 1)
        self.assertLessEqual(len(emitted[0]["coach_advices"]), 3)
        self.assertEqual(
            emitted[0]["coach_advice"],
            emitted[0]["coach_advices"][0],
        )
        self.assertLessEqual(len(emitted[0]["coach_advice"]["message"]), 15)
        self.assertIn(
            "coach_generated_at_unix_ns",
            emitted[0]["timing"],
        )
        self.assertGreaterEqual(
            emitted[0]["timing"]["coach_generated_at_unix_ns"],
            emitted[0]["timing"]["event_emitted_at_unix_ns"],
        )
        self.assertGreaterEqual(
            emitted[0]["timing"]["event_to_coach_ms"],
            0.0,
        )
        self.assertEqual(
            engine.snapshot()["events"][0]["coach_advice"],
            emitted[0]["coach_advice"],
        )

    def test_unconfirmed_contact_only_gets_review_advice(self):
        engine = RealtimeSwingEventEngine(
            fps=25.0,
            analysis_interval_frames=1,
            settle_frames=3,
            window_frames=80,
            min_peak_energy=8.0,
            active_energy=6.0,
            min_event_frames=4,
            max_internal_gap=1,
            min_event_gap=3,
            coach=LocalRealtimeCoach(max_chars=15),
        )
        positions = [0, 0, 0, 10, 25, 45, 65, 80, 90, 95, 95, 95, 95, 95, 95]
        emitted = []

        for frame_id, wrist_x in enumerate(positions):
            # A distant ball does not establish contact or an intentional shadow swing.
            emitted.extend(engine.push_frame(frame_record(frame_id, wrist_x)))

        self.assertEqual(len(emitted), 1)
        self.assertFalse(emitted[0].get("is_shadow_swing"))
        self.assertEqual(emitted[0]["contact_status"], "unknown")
        self.assertTrue(emitted[0]["coach_advices"])
        self.assertTrue(all(a["category"] == "review" for a in emitted[0]["coach_advices"]))

    def test_suppresses_follow_through_tail_within_refractory_cooldown(self):
        engine = RealtimeSwingEventEngine(
            fps=25.0,
            min_event_gap=18,
            refractory_frames=20,
        )
        engine._events.append(
            {
                "event_id": 1,
                "start_frame": 574,
                "end_frame": 624,
                "peak_frame": 593,
            }
        )
        engine._emitted_peaks.append(593)

        # Immediate follow-through tail: starts 2 frames after 624, peaks at 635 (< 624 + 20)
        self.assertTrue(
            engine._is_duplicate(
                {
                    "start_frame": 626,
                    "end_frame": 656,
                    "peak_frame": 635,
                }
            )
        )

    def test_kinematic_bounds_gate_filters_micro_motion(self):
        from swing_event_analyzer import analyze_frame_records
        frames = []
        for i in range(25):
            frames.append({
                "frame_id": i,
                "pose": {
                    "right_wrist": [100.0 + (i % 3) * 5.0, 200.0],
                    "right_shoulder": [50.0, 200.0],
                },
                "ball": None,
                "rackets": [],
            })
        res = analyze_frame_records(frames, min_wrist_sweep=120.0, min_peak_energy=1.0)
        self.assertEqual(len(res["events"]), 0)


class RealtimeFrameJournalTests(unittest.TestCase):
    def test_writes_all_processed_frames_and_an_atomic_recent_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            journal = RealtimeFrameJournal(
                jsonl_path=str(root / "live_frames.jsonl"),
                snapshot_path=str(root / "live_frames_latest.json"),
                snapshot_size=3,
                flush_interval=2,
            )

            for frame_id in range(7):
                journal.record({"frame_id": frame_id, "timestamp": frame_id / 25.0})
            journal.close()

            jsonl_rows = [
                json.loads(line)
                for line in (root / "live_frames.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            snapshot = json.loads(
                (root / "live_frames_latest.json").read_text(encoding="utf-8")
            )

        self.assertEqual([row["frame_id"] for row in jsonl_rows], list(range(7)))
        self.assertEqual(
            [row["frame_id"] for row in snapshot["frames"]],
            [4, 5, 6],
        )
        self.assertEqual(snapshot["summary"]["frame_count"], 7)
        self.assertEqual(snapshot["summary"]["dropped_records"], 0)
        self.assertEqual(snapshot["schema_version"], FRAME_DOCUMENT_SCHEMA_VERSION)

    def test_small_queue_still_preserves_every_processed_frame(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            journal = RealtimeFrameJournal(
                jsonl_path=str(root / "frames.jsonl"),
                snapshot_path=str(root / "latest.json"),
                snapshot_size=10,
                flush_interval=10,
                queue_size=1,
            )

            for frame_id in range(200):
                journal.record(
                    {
                        "frame_id": frame_id,
                        "metrics": {"payload": "x" * 2000},
                    }
                )
            journal.close()

            rows = (root / "frames.jsonl").read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(rows), 200)

    def test_writer_error_is_raised_instead_of_hanging_close(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            journal = RealtimeFrameJournal(
                jsonl_path=str(root / "frames.jsonl"),
                snapshot_path=str(root / "latest.json"),
                snapshot_size=3,
                flush_interval=1,
            )
            journal.record({"frame_id": 1, "not_json": {1, 2, 3}})
            errors = []

            def close_journal():
                try:
                    journal.close()
                except Exception as exc:
                    errors.append(exc)

            closer = threading.Thread(target=close_journal, daemon=True)
            closer.start()
            closer.join(timeout=1.0)

        self.assertFalse(closer.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)


class RealtimeEventJournalTests(unittest.TestCase):
    def test_reopening_log_appends_and_continues_sequence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            for session_id in ("session-one", "session-two"):
                journal = RealtimeEventJournal(
                    str(path),
                    session_metadata={"session_id": session_id},
                )
                journal.append(
                    "event_created",
                    1,
                    {"event": {"event_id": 1}},
                )
                journal.close()

            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual([row["sequence"] for row in rows], [1, 2])
        self.assertEqual(
            [row["session_id"] for row in rows],
            ["session-one", "session-two"],
        )


class RealtimeSwingOutputManagerTests(unittest.TestCase):
    def test_frontend_preview_draws_camera_bound_roi_without_credentials(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            preview_path = root / "live_roi_preview.jpg"
            manager = RealtimeSwingOutputManager(
                output_json=str(root / "events.json"),
                output_html=str(root / "report.html"),
                clips_dir=str(root / "clips"),
                fps=25.0,
                frame_size=(320, 180),
                buffer_frames=8,
                clip_workers=1,
                video_backend="opencv",
                preview_path=str(preview_path),
                roi_metadata={
                    "enabled": True,
                    "matched": True,
                    "stream_id": "court01-main",
                    "label": "Court 01",
                    "source": "rtsp://192.168.1.191:554/camera/main",
                    "points": [[20, 30], [300, 30], [300, 160], [20, 160]],
                    "frame_size": [320, 180],
                },
                preview_interval_frames=1,
            )
            manager.record_frame(
                1,
                np.zeros((180, 320, 3), dtype=np.uint8),
            )
            manager.close()

            html = (root / "report.html").read_text(encoding="utf-8")
            payload = json.loads((root / "events.json").read_text(encoding="utf-8"))
            preview = cv2.imread(str(preview_path))

        self.assertIsNotNone(preview)
        self.assertIn("Court 01", html)
        self.assertIn("rtsp://192.168.1.191:554/camera/main", html)
        self.assertNotIn("admin:", html)
        self.assertIn("roi-preview", html)
        self.assertEqual(payload["summary"]["roi"]["stream_id"], "court01-main")
        self.assertGreater(int(preview[100, 20, 1]), 100)

    def test_dual_view_preview_preserves_clean_composite_canvas(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            preview_path = root / "dual_roi_preview.jpg"
            manager = RealtimeSwingOutputManager(
                output_json=str(root / "events.json"),
                output_html=str(root / "report.html"),
                clips_dir=str(root / "clips"),
                fps=25.0,
                frame_size=(1080, 720),
                buffer_frames=5,
                preview_path=str(preview_path),
                roi_metadata={
                    "enabled": True,
                    "matched": True,
                    "stream_id": "court01-main",
                    "points": [[712, 434], [1544, 440], [1818, 1198], [424, 1198]],
                    "frame_size": [2560, 1440],
                },
                preview_interval_frames=1,
                is_dual_view=True,
            )
            # Create a 720x1080 synthetic dual view frame with a distinctive pixel color
            synthetic_frame = np.full((720, 1080, 3), 77, dtype=np.uint8)
            manager.record_frame(1, synthetic_frame)
            manager.close()

            preview = cv2.imread(str(preview_path))
            self.assertIsNotNone(preview)
            # In dual view, it should preserve the clean canvas without the distorted yellow polygon or top black banner
            self.assertEqual(preview.shape, (720, 1080, 3))
            # Test that pixel is close to 77 and not overwritten by black header (y < 92) or yellow overlay
            self.assertAlmostEqual(int(preview[30, 30, 0]), 77, delta=15)

    def test_publishes_json_html_and_async_event_clip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = RealtimeSwingOutputManager(
                output_json=str(root / "live_swing_events.json"),
                output_html=str(root / "live_swing_report.html"),
                clips_dir=str(root / "clips"),
                fps=25.0,
                frame_size=(64, 48),
                buffer_frames=20,
                clip_workers=1,
                video_backend="opencv",
            )
            for frame_id in range(10):
                manager.record_frame(
                    frame_id,
                    np.full((48, 64, 3), frame_id * 10, dtype=np.uint8),
                )

            event = {
                "event_id": 1,
                "start_frame": 2,
                "end_frame": 6,
                "peak_frame": 4,
                "contact_frame": 5,
                "stroke_type": "Forehand",
                "confidence": 0.88,
                "quality_flags": {"warnings": []},
                "coach_advice": {
                    "code": "short_follow_through",
                    "message": "击球后完成随挥",
                    "category": "technique",
                    "confidence": 0.88,
                    "source": "local_rules_v1",
                    "evidence": {"follow_through_frames": 2},
                },
                "coach_advices": [
                    {
                        "code": "short_follow_through",
                        "message": "击球后完成随挥",
                        "category": "technique",
                        "confidence": 0.88,
                        "source": "local_rules_v1",
                        "evidence": {"follow_through_frames": 2},
                    },
                    {
                        "code": "limited_separation",
                        "message": "加大肩髋分离",
                        "category": "technique",
                        "confidence": 0.76,
                        "source": "local_biomechanics_v2",
                        "focus": "hip_shoulder_separation",
                        "evidence": {"value": 8.0, "unit": "deg"},
                    },
                ],
            }
            snapshot = {
                "summary": {
                    "total_frames": 10,
                    "latest_frame": 9,
                    "swing_event_count": 1,
                    "swing_event_type_counts": {"Forehand": 1},
                },
                "events": [event],
                "frame_trace": [],
            }

            manager.publish_events([event], snapshot)
            updated = manager.update_event(
                1,
                {
                    "deepseek_advice": {
                        "status": "ready",
                        "message": "提前转肩充分引拍",
                        "model": "deepseek-v4-flash",
                        "latency_ms": 420,
                    }
                },
            )
            manager.update_event(
                1,
                {
                    "coach_tts": {
                        "status": "ready",
                        "engine": "qwen3-tts-mlx",
                        "audio_path": "live_swing_report_coach_audio/swing_001_coach.wav",
                        "latency_ms": 321,
                        "played": False,
                    }
                },
            )
            manager.close()

            payload = json.loads((root / "live_swing_events.json").read_text(encoding="utf-8"))
            event_log = [
                json.loads(line)
                for line in (root / "live_swing_events.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            html = (root / "live_swing_report.html").read_text(encoding="utf-8")
            clip_path = root / payload["events"][0]["clip_path"]
            capture = cv2.VideoCapture(str(clip_path))
            clip_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            clip_exists = clip_path.exists()

        self.assertEqual(payload["summary"]["swing_event_count"], 1)
        self.assertEqual(payload["summary"]["session_quality"]["event_count"], 1)
        self.assertEqual(
            payload["events"][0]["schema_version"],
            SWING_EVENT_SCHEMA_VERSION,
        )
        self.assertEqual(
            [row["operation"] for row in event_log],
            ["event_created", "event_updated", "event_updated", "event_updated"],
        )
        self.assertTrue(
            all(row["schema_version"] == EVENT_LOG_SCHEMA_VERSION for row in event_log)
        )
        self.assertEqual(payload["events"][0]["clip_status"], "ready")
        self.assertEqual(payload["events"][0]["clip_frame_count"], 5)
        self.assertEqual(payload["events"][0]["clip_timing"],
                         dict(fps=25, frame_count=5, contact_frame=5, contact_index=3))
        self.assertTrue(updated)
        self.assertEqual(
            payload["events"][0]["deepseek_advice"]["message"],
            "提前转肩充分引拍",
        )
        self.assertIn("Forehand", html)
        self.assertIn("击球后完成随挥", html)
        self.assertIn("加大肩髋分离", html)
        self.assertIn("88%", html)
        self.assertIn("76%", html)
        self.assertIn("提前转肩充分引拍", html)
        self.assertIn("本地语音 Coach", html)
        self.assertIn("swing_001_coach.wav", html)
        self.assertIn("Qwen3-TTS", html)
        self.assertIn("live-coach-feed", html)
        self.assertIn("会话质量与漂移", html)
        self.assertIn("session-monitor", html)
        self.assertIn("setInterval(refreshCoachFeed, 200)", html)
        self.assertIn('aria-label="页面刷新控制"', html)
        self.assertIn('id="refresh-start"', html)
        self.assertIn('id="refresh-stop"', html)
        self.assertIn("sessionStorage.setItem(refreshStorageKey", html)
        self.assertIn("if (!autoRefreshEnabled || coachFeedPending) return", html)
        self.assertIn("setInterval(refreshPreview, 1000)", html)
        self.assertIn("if (!autoRefreshEnabled) return", html)
        self.assertIn("live_swing_events.json", html)
        self.assertIn("<video", html)
        self.assertIn("swing_manual_annotations_v2", html)
        self.assertIn('id="timeline-review-complete"', html)
        self.assertIn('id="annotation-readiness"', html)
        self.assertIn("updateAnnotationReadiness", html)
        self.assertIn('id="add-missed-event"', html)
        self.assertIn('data-field="start_frame"', html)
        self.assertIn('data-field="contact_frame"', html)
        self.assertIn('data-field="end_frame"', html)
        self.assertIn('data-field="needs_review" checked', html)
        self.assertIn("localStorage.setItem", html)
        self.assertIn("addMissedEvent", html)
        self.assertIn('id="manual-review-workflow"', html)
        self.assertIn('id="manual-review-file"', html)
        self.assertIn("/api/manual-review/evaluate", html)
        self.assertIn("manualReviewRequestHeaders", html)
        self.assertIn("headers['X-Control-Token']", html)
        self.assertIn("headers['X-Manual-Review-Report']", html)
        self.assertIn("headers: await manualReviewRequestHeaders()", html)
        self.assertIn("实时 Coach（原始）", html)
        self.assertIn("人工边界重算（系统规则）", html)
        self.assertIn("人工教练意见", html)
        self.assertTrue(clip_exists)
        self.assertEqual(clip_frames, 5)

    def test_clip_with_missing_analyzed_frames_is_marked_partial(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = RealtimeSwingOutputManager(
                output_json=str(root / "events.json"),
                output_html=str(root / "report.html"),
                clips_dir=str(root / "clips"),
                fps=25.0,
                frame_size=(64, 48),
                buffer_frames=20,
                clip_workers=1,
                video_backend="opencv",
            )
            for frame_id in [2, 4, 6]:
                manager.record_frame(
                    frame_id,
                    np.full((48, 64, 3), frame_id * 10, dtype=np.uint8),
                )
            event = {
                "event_id": 1,
                "start_frame": 2,
                "end_frame": 6,
                "peak_frame": 4,
                "contact_frame": 4,
                "stroke_type": "Forehand",
                "confidence": 0.8,
                "quality_flags": {"warnings": []},
            }
            snapshot = {
                "summary": {"latest_frame": 6, "swing_event_count": 1},
                "events": [event],
                "frame_trace": [
                    {"frame": frame_id, "event_id": 1}
                    for frame_id in range(2, 7)
                ],
            }

            manager.publish_events([event], snapshot)
            manager.close()
            payload = json.loads((root / "events.json").read_text(encoding="utf-8"))

        self.assertEqual(payload["events"][0]["clip_status"], "partial")
        self.assertEqual(payload["events"][0]["clip_missing_frame_count"], 2)
        self.assertEqual(payload["events"][0]["clip_missing_frames"], [3, 5])
        self.assertEqual(payload["events"][0]["clip_timing"]["contact_index"], 1)


class OwnedOutputPayloadTests(unittest.TestCase):
    def test_internal_output_can_share_frozen_history_while_public_snapshot_stays_independent(self):
        engine=RealtimeSwingEventEngine(fps=25)
        event={'event_id':1,'stroke_type':'Forehand','evidence':{'value':[1]}}
        trace={'frame':7,'evidence':{'value':[2]}}
        engine._events=[event];engine._frame_trace=[trace]
        engine.enable_owned_output()
        internal=engine.snapshot_for_output()
        self.assertIs(internal['frame_trace'][0],trace)
        public=engine.snapshot()
        public['events'][0]['evidence']['value'][0]=99
        public['frame_trace'][0]['evidence']['value'][0]=99
        self.assertEqual(event['evidence']['value'],[1])
        self.assertEqual(trace['evidence']['value'],[2])

    def test_owned_publication_does_not_mutate_engine_event_or_copy_its_large_evidence(self):
        from copy import deepcopy
        with TemporaryDirectory() as directory:
            root=Path(directory)
            event={'event_id':1,'stroke_type':'Forehand','start_frame':0,'peak_frame':1,'contact_frame':1,'end_frame':2,
                   'confidence':.9,'timing':{},'coach_advices':[],'evidence':{'nested':list(range(1000))}}
            before=deepcopy(event)
            manager=RealtimeSwingOutputManager(output_json=str(root/'events.json'),output_html=str(root/'report.html'),
                clips_dir=str(root/'clips'),fps=25,frame_size=(64,48),buffer_frames=4,clip_workers=1)
            manager.publish_owned_events([event],{'summary':{},'events':[],'frame_trace':[]})
            self.assertIs(manager._events[0]['evidence'],event['evidence'])
            manager.update_event(1,{'evidence':{'another':True}})
            manager.close()
            self.assertEqual(event,before)
            output=json.loads((root/'events.json').read_text())
            self.assertEqual(len(output['events']),1)
            self.assertTrue(output['events'][0]['evidence']['another'])


if __name__ == "__main__":
    unittest.main()
