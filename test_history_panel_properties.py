"""Generated regressions for panel geometry, analyzer delivery, and report evidence."""

import copy
import io
import itertools
import json
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from multiprocessing import shared_memory
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from control_panel.settings import ControlSettings
from local_control_panel import LocalPipelineController
from main_pipe import MultiprocessPipeline
from pipeline.analyzer_worker import run_analyzer_process


def panel(root):
    config, roi = root / "config.yaml", root / "roi.yaml"
    config.write_text("{}\n", encoding="utf-8")
    profiles = [
        {
            "stream_id": camera, "stream_source": f"rtsp://{camera}.test/sample",
            "roi_enabled": True, "frame_size": [800, 600],
            "roi_points": [[x, 150], [720, 150], [750, 530], [x, 530]],
        }
        for camera, x in (("court-a", 80), ("court-b", 160), ("court-c", 240))
    ]
    roi.write_text(yaml.safe_dump({"streams": profiles}), encoding="utf-8")
    return LocalPipelineController(root, config, roi, root / "index.html")


class PanelGeometryProperties(unittest.TestCase):
    def test_changing_local_mapping_cannot_redirect_a_camera_analysis(self):
        cameras = ("court-a", "court-b", "court-c")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = panel(root)
            for stream, mapping in itertools.product((*cameras, "local_video", "custom"), ("", *cameras)):
                with self.subTest(stream=stream, mapping=mapping):
                    settings = ControlSettings.from_payload({
                        "stream_id": stream, "mapped_stream_id": mapping, "roi_enabled": True,
                    })
                    argv, _ = controller._build_command(
                        settings, root / "runtime.yaml", root / "output"
                    )
                    expected = mapping if stream == "local_video" else (stream if stream in cameras else "")
                    if expected:
                        self.assertEqual(argv[argv.index("--stream-id") + 1], expected)
                    else:
                        self.assertNotIn("--stream-id", argv)
                    if stream == "local_video" and not mapping:
                        self.assertFalse(settings.roi_enabled)

    def test_persisted_quadrilateral_is_canonical_and_scoped_to_one_camera(self):
        court = [[130, 220], [680, 210], [750, 520], [100, 510]]
        mirror = [[.25, .08], [.76, .10], [.74, .36], [.23, .39]]
        with tempfile.TemporaryDirectory() as directory:
            controller = panel(Path(directory))
            others = copy.deepcopy([s for s in controller.streams if s["stream_id"] != "court-b"])
            for order, normalized in itertools.product(itertools.permutations(range(4)), (False, True)):
                with self.subTest(order=order, normalized=normalized):
                    submitted = [mirror[i] for i in order]
                    if not normalized:
                        submitted = [[x * 800, y * 600] for x, y in submitted]
                    result = controller.save_roi_boundary({
                        "stream_id": "court-b", "points": [court[i] for i in order],
                        "mirror_polygon": submitted, "mirror_exclusion": normalized,
                    })
                    self.assertEqual(result["points"], court)
                    self.assertEqual(result["mirror_view"]["polygon"], mirror)
                    self.assertEqual(result["mirror_view"]["reflection_roi"], [.23, .08, .76, .39])
                    self.assertEqual(result["mirror_view"]["exclusion_enabled"], normalized)
                    loaded = next(s for s in controller.streams if s["stream_id"] == "court-b")
                    self.assertEqual(loaded["points"], court)
                    self.assertEqual(loaded["mirror_view"]["polygon"], mirror)
                    self.assertEqual(
                        [s for s in controller.streams if s["stream_id"] != "court-b"], others
                    )

    def test_clean_preview_has_no_baked_roi_at_any_supported_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = panel(Path(directory))
            for width, height in ((800, 600), (1600, 900), (2560, 1440)):
                with self.subTest(width=width, height=height):
                    constant_image = np.full((height, width, 3), 91, dtype=np.uint8)
                    with patch("local_control_panel.capture_calibration_frame", return_value=constant_image):
                        for flag in ("clean", "raw"):
                            clean = controller.preview({"stream_id": "court-b", flag: True})
                            decoded = cv2.imdecode(np.frombuffer(clean, np.uint8), cv2.IMREAD_COLOR)
                            expected_width = min(width, 1600)
                            self.assertEqual(
                                decoded.shape, (round(height * expected_width / width), expected_width, 3)
                            )
                            self.assertTrue((decoded == 91).all())
                        annotated = controller.preview({"stream_id": "court-b"})
                        decoded = cv2.imdecode(np.frombuffer(annotated, np.uint8), cv2.IMREAD_COLOR)
                        self.assertGreater(np.count_nonzero(np.abs(decoded.astype(int) - 91) > 20), 100)
                    self.assertTrue((constant_image == 91).all())


class OutputEvidenceProperties(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node is required for event-card rendering")
    def test_control_panel_renders_the_same_candidate_from_legacy_and_current_locations(self):
        from test_control_panel_kinematic_display import ControlPanelKinematicDisplayTests

        renderer = ControlPanelKinematicDisplayTests()
        for frame, delay in itertools.product((0, 11, 124), (-125.2, 23.5)):
            sequence = {
                "racket_peak_frame": None, "racket_candidate_peak_frame": frame,
                "racket_candidate_peak_speed": 1400, "candidate_latency_shoulder_to_racket_ms": delay,
                "confidence": 0, "coach_eligible": False,
                "cross_validation": {"status": "unavailable", "reason": "cadence_sensitive_peak"},
            }
            for layout in ("kinematic_sequence", "extended_biomechanics"):
                with self.subTest(frame=frame, delay=delay, layout=layout):
                    value = sequence if layout == "kinematic_sequence" else {"kinematic_sequence": sequence}
                    page = renderer.render_event({"event_id": 3, layout: value})
                    self.assertIn(f"肩—拍(候选F{frame}) {delay:+.1f} ms @ 1400px/s", page)
                    self.assertNotIn("badge-seq disconnected", page)

    def test_osd_units_and_stance_follow_available_backend_evidence(self):
        from dual_view_renderer import DualViewRenderer
        from realtime_swing_runtime import build_impact_telemetry_card

        renderer = DualViewRenderer(show_hud=False)
        font = Mock()
        renderer._font_mgr = font
        image = np.zeros((160, 400, 3), np.uint8)
        for scale, px, has_stance, eligible in itertools.product(
            (False, True), (False, True), (False, True), (False, True)
        ):
            with self.subTest(scale=scale, px=px, has_stance=has_stance, eligible=eligible):
                evidence = {"measurement_evidence": {"display_eligible": eligible}}
                ext = {
                    "racket_head_speed": {"contact_kmh": 86.5 if scale else None, "contact_px_s": 1600 if px else None},
                    "stance": {
                        "stance_type": "OPEN" if has_stance else None,
                        "image_foot_line_angle_deg": 35,
                        **evidence,
                    },
                    "leg_drive": {"drive_px": 18, "drive_ratio": .25, **evidence},
                }
                card = build_impact_telemetry_card({"extended_biomechanics": ext})
                renderer.draw_impact_telemetry_card(image, card)
                labels = [item["text"] for item in font.put_texts_with_font.call_args.args[1]]
                expected_speed = {
                    (True, True): "86.5 km/h (1600px/s)", (True, False): "86.5 km/h",
                    (False, True): "1600 px/s (2D centre)", (False, False): "N/A - uncalibrated",
                }[scale, px]
                self.assertIn(expected_speed, labels)
                foot_hip = labels[labels.index("ANKLE & HIP") + 1]
                if eligible:
                    self.assertEqual(foot_hip, "35 deg (2D) | Rise: 0.25x (18px)")
                else:
                    self.assertTrue(foot_hip.startswith(("OPEN" if has_stance else "N/A") + " | Rise: "))
                    self.assertNotIn("35 deg", foot_hip)
                    self.assertNotIn("18px", foot_hip)

    def test_report_keeps_packet_peaks_diagnostic_when_the_timing_chain_is_open(self):
        from swing_report_builder import _build_kinematic_sequence_html

        reasons = {
            "usable": "拍头峰值有效",
            "low_coverage": "有效覆盖不足",
            "cadence_sensitive_peak": "峰值对短时间间隔敏感",
            "boundary_peak": "峰值位于窗口边界",
        }
        for status, frame, latency in itertools.product(reasons, (0, 61), (-32.5, 13.0)):
            with self.subTest(status=status, frame=frame, latency=latency):
                page = _build_kinematic_sequence_html({
                    "racket_candidate_peak_frame": frame, "racket_candidate_peak_speed": 1250,
                    "candidate_latency_shoulder_to_racket_ms": latency,
                    "racket_evidence": {"status": status}, "coach_eligible": False,
                })
                self.assertIn(reasons[status], page)
                self.assertIn("候选拍峰（诊断参考）", page)
                self.assertIn(f"第 {frame} 帧 · 速度 1250.0 px/s · 候选肩—拍时差 {latency:+.1f} ms", page)
                self.assertNotIn("seq-optimal", page)

    def test_live_report_distinguishes_unvalidated_rubrics_from_missing_observations(self):
        from realtime_swing_pipeline import RealtimeSwingOutputManager

        manager = RealtimeSwingOutputManager.__new__(RealtimeSwingOutputManager)
        manager.output_json, manager.output_html = Path("events.json"), Path("report.html")
        manager.roi_metadata, manager.preview_path = {}, None
        statuses = {
            "review_required": "待教练复核 (专项规则待标定)",
            "insufficient": "证据不足 (单目视觉待标定)",
            None: "证据不足 (单目视觉待标定)",
        }
        for status, rise in itertools.product(statuses, (None, 0.0, .35)):
            with self.subTest(status=status, rise=rise):
                event = {
                    "event_id": 1, "stroke_type": "Forehand", "start_frame": 0, "end_frame": 3,
                    "contact_frame": 2, "peak_frame": 2, "coach_calibration": {"status": status},
                    "extended_biomechanics": {"brush_angle": {
                        "drop_depth_ratio": rise,
                        "measurement_evidence": {"display_eligible": True},
                    }},
                }
                page = manager._render_live_html({"events": [event], "summary": {}})
                self.assertIn(statuses[status], page)
                self.assertEqual("上升比 0.00x (平击推进)" in page, rise == 0)
                if rise == .35:
                    self.assertIn("上升比 0.35x", page)

    def test_ball_in_box_does_not_confirm_contact_even_with_fresh_time_and_identity(self):
        from scripts.audit_contact_racket_evidence import analyze
        from test_contact_racket_evidence import row

        for position, confidence, scale in itertools.product(((20, 20), (40, 40), (80, 80)), (.6, .99), (1, 2)):
            with self.subTest(position=position, confidence=confidence, scale=scale):
                record = row(5, .25)
                record["ball_observation"] = {
                    "schema_version": "tennis.ball-observation.v1",
                    "position": [v * scale for v in position], "source": "model_detection",
                    "observed": True, "source_frame_id": 5, "coordinate_space": "original_source_pixels",
                    "model_confidence": confidence, "measurement_eligible": True,
                }
                record["rackets"] = [{
                    "box": [v * scale for v in [20, 20, 80, 80]], "confidence": confidence,
                    "observed": True, "source_frame_id": 5,
                }]
                original = copy.deepcopy(record)
                event = {"event_id": 0, "start_frame": 4, "end_frame": 6, "contact_frame": 5}
                result = analyze([row(4, .1), record, row(6, .5)], [event], [100 * scale] * 2, .2)["events"][0]
                self.assertEqual([f["frame_id"] for f in result["frames"]], [4, 5])
                evidence = result["frames"][1]
                self.assertTrue(evidence["joint_ball_racket_observation_available"])
                self.assertEqual(evidence["fresh_rackets"][0]["ball_to_box_distance_px"], 0)
                self.assertFalse(evidence["contact_verified"])
                self.assertFalse(result["contact_verified"])
                self.assertEqual(record, original)

    @unittest.skipUnless(shutil.which("node"), "Node is required for review-board interaction")
    def test_foot_board_accepts_its_own_manual_labels_and_keeps_ankle_hints_separate(self):
        from scripts import build_joint_annotation_board
        from scripts.build_ground_contact_review import adapt_board

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic input identity")
            board = root / "board"
            frame = np.zeros((60, 80, 3), np.uint8)
            argv = ["board", "--source", str(source), "--output", str(board), "--frames", "0,3"]
            with patch.object(sys, "argv", argv), \
                 patch.object(cv2, "VideoCapture") as video, \
                 patch.object(cv2, "imwrite"):
                video.return_value.read.return_value = (True, frame)
                build_joint_annotation_board.main()
            data = json.loads((board / "blank_labels.json").read_text(encoding="utf-8"))
            data.update({
                "schema": "tennis.ground-contact-review.v1",
                "annotation_mode": "ankle_hint_assisted",
                "independent_reference": False, "journal_sha256": "b" * 64,
                "ankle_references": {"0:front:left_ankle": {"x": 10, "y": 11}},
            })
            page = adapt_board((board / "index.html").read_text(encoding="utf-8"), data)
            script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
            harness = r"""
const assert = require('node:assert/strict');
const elements = new Map();
const listeners = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, {value: id === 'view' ? 'front' : '', checked: false, selectedIndex: 0,
      selectedOptions: [{text: id}], add(option) {if (this.value === '') this.value = option.value;},
      addEventListener(type, fn) {listeners.set(id + ':' + type, fn);},
      replaceChildren() {}, setAttribute() {}, append() {},
      getScreenCTM() {return {inverse() {return {};}};}
    });
  }
  return elements.get(id);
}
const document = {getElementById: element, addEventListener() {}, createElementNS() {return element('mark');}};
const Option = function(text, value) {this.text = text; this.value = String(value);};
const DOMPoint = function(x,y) {this.matrixTransform = () => ({x,y});};
const localStorage = {getItem() {return null;}, setItem() {}};
const alert = () => {};
"""
            assertions = r"""
assert.deepEqual(data.labels, {});
element('annotator').value = 'reviewer-test';
for (const frame of [0, 3]) {
  for (const view of ['front','back']) {
    for (const foot of ['left_contact','right_contact']) {
      Object.assign(element('frame'), {value:String(frame)});
      Object.assign(element('view'), {value:view});
      Object.assign(element('joint'), {value:foot});
      const name = [frame,view,foot].join(':');
      listeners.get('canvas:click')({clientX:10.25, clientY:11.75});
      assert.equal(data.labels[name].contact_state, 'ground_contact_visible');
      assert.equal(data.labels[name].origin, 'human_marked');
      assert.equal(data.labels[name].x, 10.3);
      assert.equal(data.labels[name].y, 11.8);
      validateAnnotationDraft(data);
      element('review-all').onclick();
      assert.equal(element('confirm').checked, true);
      element('airborne').onclick();
      assert.equal(element('confirm').checked, false);
      assert.equal(data.labels[name].contact_state, 'airborne');
      assert.equal(data.labels[name].x, null);
      validateAnnotationDraft(data);
      element('unknown').onclick();
      assert.equal(data.labels[name].contact_state, 'unknown');
      validateAnnotationDraft(data);
    }
  }
}
assert.equal(Object.keys(data.labels).length, 8);
assert.deepEqual(Object.keys(data.ankle_references), ['0:front:left_ankle']);
"""
            observed = subprocess.run(
                ["node", "-e", harness + script + assertions], capture_output=True, text=True
            )
            self.assertEqual(observed.returncode, 0, observed.stderr)
            self.assertEqual(page.count('id="review-all"'), 1)
            self.assertIn("足部接地点辅助复核", page)
            self.assertIn("不是足底接地点", page)
            self.assertNotIn("本面板不显示任何模型预测点或辅助建议", page)


class QueuedFrames(queue.Queue):
    def get(self, block=True, timeout=None):
        return super().get(block=False)


class AnalyzerDeliveryProperties(unittest.TestCase):
    def test_shared_frames_are_drained_to_nested_outputs_with_reference_cadence(self):
        for size, rate, events in itertools.product(((48, 32), (72, 40)), (24.0, 60.0), (False, True)):
            width, height = size
            with self.subTest(size=size, rate=rate, events=events), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "config.yaml"
                output = root / "nested" / "output" / "frame.mp4"
                config.write_text(yaml.safe_dump({
                    "video_input_path": str(root / "source.mp4"), "video_output_path": str(output),
                    "pipeline_perf": {"dual_view_enabled": False},
                }), encoding="utf-8")
                capture = Mock()
                capture.get.side_effect = {
                    cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height, cv2.CAP_PROP_FPS: rate,
                }.get
                with patch.object(MultiprocessPipeline, "_open_capture", return_value=capture), \
                     patch("main_pipe.mp.Queue", queue.Queue), redirect_stdout(io.StringIO()):
                    process = MultiprocessPipeline(
                        config, no_save_video=True, headless=True,
                        realtime_swing_events=events, realtime_frame_output=True,
                    )
                process.q_free = queue.Queue()
                process.q_analyzer = QueuedFrames()
                process.inf_done.set()
                buffer = shared_memory.SharedMemory(create=True, size=width * height * 3)
                try:
                    process.shm_names = [buffer.name]
                    np.ndarray((height, width, 3), dtype=np.uint8, buffer=buffer.buf).fill(20)
                    for frame in (2, 3):
                        process.q_analyzer.put({"id": frame, "slot": 0, "ball": [], "racket": [], "pose": []})
                    with patch("pipeline.analyzer_worker.cv2.destroyAllWindows"), redirect_stdout(io.StringIO()):
                        run_analyzer_process(process)
                    self.assertTrue(process.analyzer_ready.is_set())
                    self.assertEqual([process.q_free.get_nowait() for _ in range(2)], [0, 0])
                    saved = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                    self.assertEqual([row["frame_id"] for row in saved["frames"]], [2, 3])
                    self.assertEqual(saved["video_info"]["fps"], rate)
                    journal = output.with_name("frame_frames.jsonl").read_text(encoding="utf-8")
                    self.assertEqual([json.loads(line)["frame_id"] for line in journal.splitlines()], [2, 3])
                    if events:
                        snapshot = output.with_name("frame_swing_events.json")
                        summary = json.loads(snapshot.read_text(encoding="utf-8"))["summary"]
                        self.assertEqual(summary["window_frames"], 200)
                        self.assertEqual(summary["settle_frames"], 15)
                        self.assertEqual(summary["threshold_reference_hz"], 25)
                finally:
                    buffer.close()
                    buffer.unlink()
