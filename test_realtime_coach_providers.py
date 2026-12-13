"""Exercise the panel, CLI, sidecar and report without a live provider."""
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import astra_transport
import test_local_control_panel
from control_panel.settings import ControlSettings
from deepseek_realtime_coach import RealtimeCoachSidecar
from pipeline.cli import build_argument_parser
from realtime_swing_pipeline import RealtimeSwingOutputManager
from realtime_swing_runtime import RealtimeSwingRuntime
from test_realtime_swing_runtime import FakeEngine


class CoachProviderTests(unittest.TestCase):
    def test_panel_routes_explicit_off_astra_and_legacy_deepseek(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            panel = test_local_control_panel.LocalControlPanelTests().make_controller(root)
            for payload, provider in [({}, "off"), ({"llm_coach": "astra"}, "astra"),
                                      ({"llm_coach": "deepseek"}, "deepseek"),
                                      ({"deepseek_coach": True}, "deepseek")]:
                settings = ControlSettings.from_payload(dict(payload, stream_id="court01-main",
                                                              realtime_coach=False, realtime_swing_events=False))
                command, _ = panel._build_command(settings, root / "runtime.yaml", root / "out")
                args = build_argument_parser().parse_args(command[2:])
                self.assertEqual("deepseek" if args.deepseek_coach else args.llm_coach, provider)
                self.assertEqual(args.realtime_coach, provider != "off")
                self.assertEqual(args.realtime_swing_events, provider != "off")
        for payload in ({"llm_coach": "unknown"}, {"llm_coach": "astra", "deepseek_coach": True}):
            with self.assertRaisesRegex(ValueError, "旁路"):
                ControlSettings.from_payload(payload)

    def setUp(self):
        self.event = dict(event_id=3, stroke_type="Forehand", confidence=.42, start_frame=31, peak_frame=31,
                          contact_frame=31, end_frame=32, player_name="private-player", clip_path="private-path",
                          coach_advice={"message": "本地建议复核"}, quality_flags={"warnings": []})
        self.frames = [dict(frame_id=i, timestamp=i/25, swing_type="Forehand", ball=[320, 180],
                            pose={"right_wrist": [120, 110]}, source_time={"path": "private-path"})
                       for i in (31, 32)]
        self.advice = dict(message="建议回看触球帧", category="review", focus="review",
                           evidence_frames=[31], confidence=.78)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "mock-only"})
    @patch("astra_transport.configured", return_value=True)
    @patch("astra_transport.request.build_opener")
    def test_astra_pending_then_ready_in_persisted_event_and_report(self, opener, configured):
        release, entered = Event(), Event()

        def response(req, timeout):
            entered.set()
            release.wait(3)
            return io.BytesIO(json.dumps({
                "status": "completed", "model": "gpt-6.3-astra",
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": json.dumps(self.advice)}]}],
                "usage": {"input_tokens": 100, "output_tokens": 16},
            }).encode())

        opener.return_value.open.side_effect = response
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = RealtimeSwingOutputManager(
                output_json=str(root / "events.json"), output_html=str(root / "report.html"),
                clips_dir=str(root / "clips"), fps=25., frame_size=(64, 48), buffer_frames=8,
                clip_workers=1, video_backend="opencv")
            engine = FakeEngine()
            engine.frame_records_for_event = lambda event: self.frames
            sidecar = RealtimeCoachSidecar(api_key="", provider="astra", timeout_seconds=15)
            runtime = RealtimeSwingRuntime(engine=engine, output=output, deepseek_sidecar=sidecar,
                                           logger=lambda line: None)
            try:
                runtime._publish([self.event])
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.event["llm_advice"]["status"], "pending")
            finally:
                release.set()
                runtime.close()
            event = json.loads((root / "events.json").read_text())["events"][0]
            html = (root / "report.html").read_text()
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, astra_transport.ENDPOINT)
        body = json.loads(req.data)
        self.assertEqual(body["model"], "gpt-6.3-astra")
        self.assertFalse(body["store"])
        self.assertTrue(body["text"]["format"]["strict"])
        content = body["input"][0]["content"]
        self.assertEqual([c["type"] for c in content], ["input_text"])
        self.assertNotIn("private-", content[0]["text"])
        self.assertNotIn("本地建议", content[0]["text"])
        self.assertEqual(json.loads(content[0]["text"])["frame_sequence"][0]["observations"]["ball"], [320, 180])
        self.assertEqual(event["llm_advice"]["source"], "astra_sidecar")
        self.assertEqual(event["llm_advice"]["usage"]["output_tokens"], 16)
        self.assertNotIn("deepseek_advice", event)
        self.assertEqual(event["coach_advice"]["message"], "本地建议复核")
        self.assertIn("GPT-6.3 Astra旁路", html)
        self.assertIn(self.advice["message"], html)

    def test_missing_key_timeout_and_out_of_range_evidence_do_not_replace_local_advice(self):
        for reason, error in [("missing_api_key", None), ("provider_error", TimeoutError("private-error")),
                              ("evidence_rejected", None)]:
            with self.subTest(reason=reason), patch("astra_transport.configured", return_value=reason != "missing_api_key"), \
                    patch("astra_transport.responses", side_effect=error,
                          return_value=(dict(self.advice, evidence_frames=[99]), {})) as request:
                sidecar = RealtimeCoachSidecar(api_key="", provider="astra")
                replies = []
                sidecar.submit(self.event, replies.append, frame_records=self.frames).result(timeout=3)
                sidecar.close()
                self.assertEqual(request.call_count, int(reason != "missing_api_key"))
                self.assertEqual(replies[0]["reason"], reason)
                self.assertNotIn("private-", str(replies))
                self.assertNotIn("message", replies[0])
                self.assertEqual(self.event["coach_advice"]["message"], "本地建议复核")
