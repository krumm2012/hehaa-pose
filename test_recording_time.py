"""Recording time is a wall clock. It cannot identify a video or replace frame PTS."""
import json
import multiprocessing
import queue
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import test_local_control_panel
from control_panel.recording_time import COURT_TZ, VERSION, RecordingClock, _COLUMNS, _DIGITS, read_osd
from pipeline.reader_worker import run_reader_process
from pipeline.evidence import write_evidence_manifest


def overlay(text):
    frame = np.full((1440, 2560, 3), 127, np.uint8)
    for col, char in zip(_COLUMNS, text):
        mask = _DIGITS["0123456789:".index(char)].reshape(10, 8)
        frame[88:128, col*32:col*32+32][mask.repeat(4, 0).repeat(4, 1)] = 255 if col % 2 else 0
    return frame


class RecordingTimeTests(unittest.TestCase):
    def test_contrast_scale_calendar_and_unsupported_video(self):
        image = overlay("2026022815:15:17")
        expected = datetime(2026, 2, 28, 15, 15, 17, tzinfo=COURT_TZ)
        self.assertEqual(read_osd(image), expected)
        self.assertEqual(read_osd(cv2.resize(image, (1280, 720))), expected)
        self.assertIsNone(read_osd(overlay("2026022915:15:17")))
        self.assertIsNone(read_osd(image[:, 512:]))
        self.assertIsNone(read_osd(np.zeros_like(image)))

    def test_midnight_with_torn_digit_and_truncated_first_frame(self):
        stamp = int(datetime(2026, 11, 30, 23, 59, 59, tzinfo=COURT_TZ).timestamp())
        images = [overlay(x) for x in ("2026113023:59:59", "2026120100:00:00", "2026120100:00:01")]
        for truncated in (False, True):
            clock = RecordingClock()
            for n in range(13):
                image = images[n//5] if n != 7 else images[0]
                clock.observe(100 + n*.2, np.zeros_like(image) if truncated and not n else image)
            self.assertEqual(clock.result(), (stamp, "osd_inferred" if truncated else "osd", 11 if truncated else 12))

    def test_frozen_insufficient_and_ambiguous(self):
        for seq in ([1]*12, [1,1,2], [1]*5+[2]*5+[3]*3, [1,5,7,3,2,1,4,6]):
            clock = RecordingClock()
            clock.samples = [(i*200+100, sec) for i,sec in enumerate(seq)]
            self.assertIsNone(clock.result())

    def test_live_reader_keeps_media_clock_and_writes_overlay_to_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = [overlay("2026120715:15:17"), overlay("2026120715:15:18")]
            cap = Mock()
            cap.read.side_effect = [(True, frames[i//5]) for i in range(10)]
            size = frames[0].nbytes
            shm = SimpleNamespace(buf=bytearray(size+8), close=Mock())
            p = SimpleNamespace(inf_ready=Mock(), stop_event=Mock(), rd_done=Mock(), _open_capture=lambda:cap,
                                shm_names=['test'], shm_num=1, width=2560, height=1440, frame_size=size,
                                config={'pipeline_perf':{'live_limit_reader_fps':False},
                                        'video_output_path':str(Path(tmp)/"v.mp4")},
                                live_mode=True, drop_stale_frames=False, max_frames=10, is_stream_source=True,
                                fps=5, q_inference=queue.Queue(), q_free=Mock(), recording_clock=multiprocessing.RawArray('q',3))
            p.q_free.get.return_value = 0
            p.stop_event.is_set.return_value = False
            with patch('pipeline.reader_worker.shared_memory.SharedMemory', return_value=shm), \
                    patch('pipeline.reader_worker.time') as timer:
                timer.perf_counter.side_effect = [0] + [i*.2 for i in range(10)]
                run_reader_process(p)
            self.assertEqual([p.q_inference.get()['source_time']['timestamp_seconds'] for _ in range(10)],
                             [i/5 for i in range(10)])
            default = {key: None for key in (
                'realtime_frame_jsonl realtime_frame_snapshot_json realtime_swing_json realtime_swing_event_log '
                'realtime_swing_html realtime_swing_clips_dir racket_pose_journal realtime_settle_frames '
                'realtime_window_frames realtime_analysis_interval realtime_coach realtime_coach_max_chars '
                'realtime_coach_max_suggestions realtime_coach_min_confidence processing_mode inference_schedule '
                'output_fps lossless_realtime').split()}
            p.__dict__.update(default, evidence_manifest=str(Path(tmp)/'manifest.json'), session_metadata={},
                              realtime_coach_biomechanics={}, swing_analysis_options={}, dropped_stale_frames=Mock(value=0),
                              racket_pose_config={'ipc_transport':'fixture','mode':'off'}, roi_profile=Mock())
            p.roi_profile.as_metadata.return_value = {}
            manifest = json.loads(Path(write_evidence_manifest(p, 'completed')).read_text())
            stamp = int(datetime(2026,12,7,15,15,17,tzinfo=COURT_TZ).timestamp())
            self.assertEqual(manifest['capture']['recording_clock'],
                             dict(recorded_at=stamp, samples=10, version=VERSION, basis="osd"))

    def test_manifest_and_backfill_preserve_grouping_versions_and_run_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = test_local_control_panel.LocalControlPanelTests().make_controller(root)._session_store
            uploads = root / "data/control_uploads"
            uploads.mkdir(exist_ok=True)
            stamp = 1780000000
            ids = []
            for i, content in enumerate((b"one", b"two", b"two", b"three", None, None)):
                sid = f"run_2026010{i+1}T050000Z_test"
                ids.append(sid)
                folder = store._resolve_session_dir(sid)
                folder.mkdir(parents=True)
                src = uploads / f"{i}.mp4"
                if content:
                    src.write_bytes(content)
                capture = {"source":str(src) if content else "rtsp://example.invalid/live"}
                if i in (0, 3, 4):
                    capture["recording_clock"] = dict(recorded_at=stamp+(5 if i == 4 else 0),
                                                     samples=9, basis="osd", version=VERSION)
                event = dict(event_id=1, stroke_type="Forehand", start_frame=10, end_frame=30, contact_frame=20)
                (folder/"test_swing_events.json").write_text(json.dumps({"events":[event]}))
                (folder/"test_evidence_manifest.json").write_text(json.dumps(dict(status="completed",capture=capture)))
            with patch("control_panel.recording_time.probe_file", return_value=(stamp-10,"osd_inferred",10)) as probe:
                visible = store.list_sessions()
                store.create_or_update_player({"display_name":"test", "player_id":"p"})
                store.assign_sessions_player_batch({"session_ids":ids,"player_id":"p"})
                (uploads/"2.mp4").unlink()
                store._session_meta_cache.clear()
                timeline = store.growth("p")
                probe.assert_called_once()
            self.assertEqual([r['session_id'] for r in visible], ids[::-1])
            self.assertEqual(timeline["analyses"],6)
            rows = timeline["sessions"]
            self.assertEqual([s["training_timestamp"] for s in rows[:4]], [stamp+5,stamp,stamp,stamp-10])
            self.assertEqual(len(rows),5)
            self.assertEqual(rows[3]["session_id"],ids[2])
            self.assertEqual(rows[3]["first_seen"],visible[-2]["timestamp"])
            self.assertEqual(len(rows[3]["runs"]),2)
            self.assertEqual(rows[3]["time_basis"],"osd_inferred")
            self.assertEqual(rows[-1]["time_basis"],"analysis")
            self.assertEqual(rows[-1]["training_timestamp"],rows[-1]["first_seen"])
            self.assertEqual(store.history.catalogue.record(ids[0])["timestamp"],stamp)
            self.assertEqual(store.compare_player_sessions("p")["sessions"][-1]["timestamp"],stamp+5)
            self.assertEqual(store.get_player_global_profile("p")["sessions_catalog"][-1]["timestamp"],stamp+5)
