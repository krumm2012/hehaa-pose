"""Unit tests for the project-local batch-swing-json skill and script."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from ball_observation_contract import selected_ball_observation

SKILL_DIR = Path(__file__).resolve().parent / ".agents" / "skills" / "batch-swing-json"
SKILL_MD = SKILL_DIR / "SKILL.md"
SCRIPT_PATH = SKILL_DIR / "scripts" / "batch_swing_json.py"


def _load_skill_module():
    spec = importlib.util.spec_from_file_location("batch_swing_json", str(SCRIPT_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules["batch_swing_json"] = module
    spec.loader.exec_module(module)
    return module


batch_mod = _load_skill_module()


def _contact_runs():
    positions = {0: 150, 1: 115, 4: 65, 5: 120, 6: 170}
    features = []
    for fid in range(9):
        row = {
            "frame_id": fid,
            "source_time": {
                "schema_version": "tennis.source-time.v1", "source_kind": "video_file",
                "source_frame_id": fid, "timestamp_seconds": fid * .04,
                "basis": "media_pts", "quality": "reported",
            },
            "racket_center_source": "detected",
            "racket_center": [0, 100],
        }
        if fid in positions:
            row["ball_observation"] = selected_ball_observation({
                "position": [positions[fid], 100], "observed": True, "source_frame_id": fid,
                "source": "model_detection", "model_confidence": .60,
            }, fid)
        features.append(row)
    event = {"event_id": 1, "start_frame": 0, "end_frame": 8, "peak_frame": 5,
             "contact_status": "unknown", "contact_frame": 7, "stroke_type": "Forehand"}
    trial_event = dict(event, contact_frame=4, contact_status="candidate")
    insufficient = dict(event, event_id=2)
    primary = dict(event, event_id=3, contact_status="candidate")
    return (
        {"events": [event, insufficient, primary], "features": features, "summary": {"swing_event_count": 3}},
        {"events": [trial_event, insufficient, primary], "features": deepcopy(features)},
    )


def _write_run(cmd, analysis):
    output = Path(cmd[cmd.index("--swing-output-json") + 1])
    output.write_text(json.dumps(analysis), encoding="utf-8")
    return subprocess.CompletedProcess(cmd, 0)


def tracked_ball_frame(frame_id, ball, racket=(100, 0), observed=True):
    return {
        "frame_id": frame_id,
        "source_time": {
            "schema_version": "tennis.source-time.v1", "source_kind": "video_file",
            "source_frame_id": frame_id, "timestamp_seconds": frame_id * 0.04,
            "basis": "media_pts", "quality": "reported",
        },
        "ball_observation": {
            "schema_version": "tennis.ball-observation.v1", "source": "model_detection",
            "source_frame_id": frame_id, "coordinate_space": "original_source_pixels",
            "position": ball, "observed": observed, "measurement_eligible": observed,
            "model_confidence": 0.9,
        },
        "racket_center": racket,
        "racket_center_source": "detected" if racket else "missing",
    }


class TestBatchSwingJsonSkill(unittest.TestCase):
    def test_incoming_track_distinguishes_approach_from_static_away_or_unobserved_ball(self):
        event = {
            "event_id": 1, "start_frame": 4, "contact_frame": 8, "peak_frame": 8, "end_frame": 15,
            "stroke_type": "Forehand", "contact_status": "candidate",
            "phase_timing": {"status": "reported_media_time", "duration_seconds": 0.44},
        }
        cases = [
            ("toward", [(6, (200, 0)), (7, (150, 0)), (8, (100, 0))], "supported", "candidate"),
            ("stationary", [(6, (100, 0)), (7, (100, 0)), (8, (100, 0))], "motion_unresolved", "needs_review"),
            ("away", [(6, (100, 0)), (7, (150, 0)), (8, (200, 0))], "moving_no_approach", "needs_review"),
            ("far", [(6, (500, 0)), (7, (450, 0)), (8, (400, 0))], "moving_no_approach", "needs_review"),
            ("jump", [(6, (450, 0)), (7, (200, 0)), (8, (100, 0))], "motion_unresolved", "needs_review"),
            ("gap", [(5, (200, 0)), (7, (150, 0)), (8, (100, 0))], "motion_unresolved", "needs_review"),
            ("post_only", [(8, (200, 0)), (9, (150, 0)), (10, (100, 0))], "motion_unresolved", "needs_review"),
            ("recovered", [(6, (200, 0)), (7, (150, 0)), (8, (100, 0))], "insufficient_observations", "needs_review"),
            ("missing_racket", [(6, (200, 0)), (7, (150, 0)), (8, (100, 0))], "moving_no_approach", "needs_review"),
        ]
        for case, positions, expected_evidence, expected_validity in cases:
            with self.subTest(case=case):
                features = [
                    tracked_ball_frame(fid, ball, racket=None if case == "missing_racket" else (100, 0),
                                       observed=case != "recovered")
                    for fid, ball in positions
                ]
                if 8 not in {frame["frame_id"] for frame in features}:
                    features.append(tracked_ball_frame(8, (0, 0), observed=False))
                doc = {"features": features, "events": [dict(event)],
                       "frame_trace": [{"frame": fid} for fid in range(30)]}
                batch_mod.annotate_swing_validity(doc)
                result = doc["events"][0]
                self.assertEqual(result["incoming_ball_evidence"]["status"], expected_evidence)
                self.assertEqual(result["swing_validity"]["status"], expected_validity)
                self.assertEqual(result["contact_frame"], 8)
                if expected_evidence == "supported":
                    self.assertEqual(result["incoming_ball_evidence"]["frame_ids"], [6, 7, 8])
                    self.assertEqual(result["incoming_ball_evidence"]["approach_distance_px"], 100)

    def test_export_validity_keeps_events_and_records_reasoned_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "match.mp4"
            video.write_bytes(b"video")
            base = {
                "start_frame": 4, "contact_frame": 8, "peak_frame": 8, "end_frame": 15,
                "duration_frames": 12, "stroke_type": "Forehand", "contact_status": "candidate",
                "phase_timing": {"status": "reported_media_time", "duration_seconds": 0.44},
            }
            events = [
                dict(base, event_id=1),
                dict(base, event_id=2, contact_status="unknown"),
                dict(base, event_id=3, end_frame=29),
                dict(base, event_id=4, contact_frame=20),
                dict(base, event_id=5, is_shadow_swing=True),
                dict(base, event_id=6, quality_flags={"review_recommended": True}),
                dict(base, event_id=7, duration_frames=6),
            ]
            def analyze(cmd, **kwargs):
                dest = Path(cmd[cmd.index("--swing-output-json") + 1])
                dest.write_text(json.dumps({
                    "events": events,
                    "features": [tracked_ball_frame(6, (200, 0)), tracked_ball_frame(7, (150, 0)),
                                 tracked_ball_frame(8, (100, 0)), tracked_ball_frame(20, (0, 0), observed=False)],
                    "frame_trace": [{"frame": index} for index in range(30)],
                    "summary": {"thresholds": {"min_event_frames": 8}, "swing_event_count": 7},
                }))
                return subprocess.CompletedProcess(cmd, 0)

            config = Path(tmp) / "config.yaml"
            config.write_text("unified_detection: {ball_confidence_threshold: 0.550}\n")
            result = batch_mod.process_video(video, config_path=str(config), runner=analyze)
            self.assertEqual(result.events_count, 7)
            exported = json.loads(result.target_json.read_text())
            self.assertEqual(
                exported["summary"]["swing_validity"]["counts"],
                {"candidate": 1, "needs_review": 3, "invalid": 3},
            )
            self.assertEqual(
                [(row["swing_validity"]["status"], row["swing_validity"]["reasons"]) for row in exported["events"]],
                [("candidate", []), ("needs_review", ["contact_not_supported"]),
                 ("needs_review", ["video_boundary"]), ("invalid", ["invalid_event_range"]),
                 ("invalid", ["shadow_swing"]), ("needs_review", ["evidence_quality_review"]),
                 ("invalid", ["below_minimum_frames"])],
            )
            self.assertEqual(
                [{k: v for k, v in row.items() if k not in ("swing_validity", "incoming_ball_evidence", "contact_recheck")}
                 for row in exported["events"]], events,
            )
            self.assertEqual(exported["summary"]["swing_event_count"], 7)

    def test_skill_markdown_frontmatter_and_layout(self):
        self.assertTrue(SKILL_MD.is_file(), f"Missing {SKILL_MD}")
        self.assertTrue(SCRIPT_PATH.is_file(), f"Missing {SCRIPT_PATH}")
        text = SKILL_MD.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        parts = text.split("---\n", 2)
        self.assertEqual(len(parts), 3)
        frontmatter = parts[1]
        self.assertIn("name: batch-swing-json", frontmatter)
        self.assertIn("description:", frontmatter)
        self.assertIn("batch_swing_json.py", parts[2])

    def test_discover_videos_recursive_non_recursive_and_hidden_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            top_mp4 = root / "a.mp4"
            top_mov = root / "b.MOV"
            apple_double = root / "._a.mp4"
            hidden_dir_vid = root / ".hidden" / "secret.mp4"
            nested_mkv = root / "sub" / "nested.mkv"
            ignored_txt = root / "notes.txt"

            hidden_dir_vid.parent.mkdir(parents=True)
            nested_mkv.parent.mkdir(parents=True)
            for p in (top_mp4, top_mov, apple_double, hidden_dir_vid, nested_mkv, ignored_txt):
                p.write_bytes(b"x")

            rec = batch_mod.discover_videos(root, recursive=True)
            self.assertEqual(rec, sorted([Path(top_mp4), Path(top_mov), Path(nested_mkv)]))

            flat = batch_mod.discover_videos(root, recursive=False)
            self.assertEqual(flat, sorted([Path(top_mp4), Path(top_mov)]))

            single = batch_mod.discover_videos(nested_mkv)
            self.assertEqual(single, [Path(nested_mkv)])

    def test_build_main_pipe_command_matches_headless_offline_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video = tmp_dir / "clip.mp4"
            cmd = batch_mod.build_main_pipe_command(
                video,
                tmp_dir,
                stream_id="court01-main",
                det_workers=2,
                shm_slots=8,
                max_frames=100,
            )
            self.assertIn("--algo2-dual-view", cmd)
            self.assertIn("--processing-mode", cmd)
            self.assertEqual(cmd[cmd.index("--processing-mode") + 1], "offline")
            self.assertIn("--headless", cmd)
            self.assertEqual(cmd[cmd.index("--racket-pose-mode") + 1], "legacy")
            self.assertEqual(cmd[cmd.index("--pose-model") + 1], "yolo26n-pose.mlpackage")
            self.assertIn("--analyze-swings", cmd)
            self.assertEqual(
                cmd[cmd.index("--swing-output-json") + 1],
                str(tmp_dir / "clip_swing_events.json"),
            )
            self.assertEqual(cmd[cmd.index("--stream-id") + 1], "court01-main")
            self.assertEqual(cmd[cmd.index("--det-workers") + 1], "2")
            self.assertEqual(cmd[cmd.index("--shm-slots") + 1], "8")
            self.assertEqual(cmd[cmd.index("--max-frames") + 1], "100")

    def test_process_video_outputs_only_swing_json_skips_and_handles_force_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "match.mp4"
            video.write_bytes(b"video")
            seen_cmds = []

            def fake_ok_runner(cmd, **kwargs):
                seen_cmds.append(cmd)
                swing_out = Path(cmd[cmd.index("--swing-output-json") + 1])
                mp4_out = Path(cmd[cmd.index("--output") + 1])
                # Simulate sidecars in temp dir that should NOT leak to `root`
                mp4_out.with_suffix(".json").write_text("{}", encoding="utf-8")
                swing_out.with_suffix(".csv").write_text("a,b\n", encoding="utf-8")
                swing_out.write_text(
                    json.dumps({"events": [{"event_id": 1}, {"event_id": 2}]}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0)

            # Dry-run does not execute runner or create files
            res_dry = batch_mod.process_video(video, dry_run=True, runner=fake_ok_runner)
            self.assertEqual(res_dry.status, "dry_run")
            self.assertEqual(len(seen_cmds), 0)
            self.assertFalse((root / "match_swing_events.json").exists())

            # Normal run writes only match_swing_events.json
            res_ok = batch_mod.process_video(video, runner=fake_ok_runner)
            self.assertEqual(res_ok.status, "ok")
            self.assertEqual(res_ok.events_count, 2)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["match.mp4", "match_swing_events.json"])

            # Existing valid file is skipped when force=False
            res_skip = batch_mod.process_video(video, runner=fake_ok_runner)
            self.assertEqual(res_skip.status, "skipped")
            self.assertEqual(res_skip.events_count, 2)
            self.assertEqual(len(seen_cmds), 1)

            # force=True reruns
            res_force = batch_mod.process_video(video, force=True, runner=fake_ok_runner)
            self.assertEqual(res_force.status, "ok")
            self.assertEqual(len(seen_cmds), 2)

            # Failed runner preserves no partial file on fresh video
            bad_video = root / "bad.mp4"
            bad_video.write_bytes(b"video")

            def fake_fail_runner(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 1, stdout="boom")

            res_fail = batch_mod.process_video(bad_video, quiet=True, runner=fake_fail_runner)
            self.assertEqual(res_fail.status, "failed")
            self.assertIn("boom", res_fail.error)
            self.assertFalse((root / "bad_swing_events.json").exists())

    def test_recheck_supplements_only_a_supported_candidate_and_keeps_original_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "clip.mp4"
            config = root / "primary.yaml"
            settings = {"unified_detection": {"ball_confidence_threshold": .620, "racket_confidence_threshold": .524}}
            config.write_text(yaml.safe_dump(settings), encoding="utf-8")
            baseline, trial = _contact_runs()
            commands = []

            def runner(cmd, **kwargs):
                commands.append(cmd)
                used_config = Path(cmd[cmd.index("--config") + 1])
                used_settings = yaml.safe_load(used_config.read_text())
                expected = deepcopy(settings)
                if len(commands) == 2:
                    expected["unified_detection"]["ball_confidence_threshold"] = .550
                self.assertEqual(used_settings, expected)
                return _write_run(cmd, baseline if len(commands) == 1 else trial)

            result = batch_mod.process_video(video, config_path=str(config), runner=runner)
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(len(commands), 2)
            self.assertEqual(yaml.safe_load(config.read_text()), settings)
            output = json.loads(result.target_json.read_text())
            self.assertEqual(output["summary"]["swing_event_count"], 3)
            summary = output["summary"]["contact_recheck"]
            self.assertEqual(summary["counts"], {"candidate": 2, "insufficient": 1})
            self.assertEqual(summary["supplemented_candidates"], 1)
            results = [event.pop("contact_recheck") for event in output["events"]]
            primary_events = [
                {key: value for key, value in event.items() if key not in ("swing_validity", "incoming_ball_evidence")}
                for event in output["events"]
            ]
            self.assertEqual(primary_events, baseline["events"])
            self.assertEqual(results[0]["suggested_frame"], 4)
            self.assertEqual(results[0]["ball_sample_frame_ids"], [0, 1, 4, 5, 6])
            self.assertEqual(results[1]["status"], "insufficient")
            self.assertEqual(results[2]["reason"], "primary_contact")

    def test_isolated_near_ball_does_not_become_a_candidate(self):
        baseline, trial = _contact_runs()
        for frame in trial["features"]:
            if frame["frame_id"] != 4:
                frame.pop("ball_observation", None)
        batch_mod.annotate_contact_recheck(baseline, batch_mod.pending_anchors(baseline), trial)
        self.assertEqual(baseline["summary"]["contact_recheck"]["counts"], {"candidate": 1, "insufficient": 2})
        self.assertEqual(baseline["events"][0]["contact_recheck"], {
            "status": "insufficient", "reason": "insufficient_trajectory",
        })

    def test_failed_or_time_mismatched_recheck_preserves_existing_export(self):
        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                video = root / "clip.mp4"
                config = root / "primary.yaml"
                config.write_text("unified_detection: {ball_confidence_threshold: 0.620}\n", encoding="utf-8")
                destination = root / "clip_swing_events.json"
                previous = b'{"events":[{"event_id":99}]}'
                destination.write_bytes(previous)
                baseline, trial = _contact_runs()
                trial["features"][4]["source_time"]["timestamp_seconds"] += .001

                def runner(cmd, **kwargs):
                    if cmd[cmd.index("--config") + 1] == str(config):
                        return _write_run(cmd, baseline)
                    if mismatch:
                        return _write_run(cmd, trial)
                    return subprocess.CompletedProcess(cmd, 9, stdout="recheck failed")

                result = batch_mod.process_video(video, config_path=str(config), force=True, runner=runner)
                self.assertEqual(result.status, "failed")
                self.assertIn("do not match" if mismatch else "recheck failed", result.error)
                self.assertEqual(destination.read_bytes(), previous)

if __name__ == "__main__":
    unittest.main()
