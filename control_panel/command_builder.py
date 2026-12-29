"""Build the main_pipe.py command line and artifact map for one analysis launch.

Moved verbatim from local_control_panel.LocalPipelineController; bound back as a method."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from urllib.parse import quote
from analysis_data_contracts import generate_session_id
from control_panel.settings import CUSTOM_STREAM_ID, LOCAL_VIDEO_ID, ControlSettings


def build_command(
    self,
    settings: ControlSettings,
    runtime_config: Path,
    output_dir: Path,
    *,
    effective_pose_model: Optional[str] = None,
):
    stem = settings.session_name
    session_id = generate_session_id(stem)
    session_dir = output_dir / session_id
    relative = lambda path: str(
        path.resolve().relative_to(self.workspace)
    )
    output_video = session_dir / f"{stem}_live.mp4"
    event_json = session_dir / f"{stem}_swing_events.json"
    event_log = session_dir / f"{stem}_swing_events.jsonl"
    event_html = session_dir / f"{stem}_swing_report.html"
    clips_dir = session_dir / f"{stem}_swing_clips"
    frame_jsonl = session_dir / f"{stem}_frames.jsonl"
    frame_snapshot = session_dir / f"{stem}_frames_latest.json"
    evidence_manifest = session_dir / f"{stem}_evidence_manifest.json"
    preview = session_dir / f"{stem}_swing_report_roi_preview.jpg"
    command = [
        str(self._pipeline_python()),
        str(self.workspace / "main_pipe.py"),
        "--config",
        str(runtime_config),
        "--session-id",
        session_id,
        "--session-output-root",
        str(output_dir),
        "--output",
        str(output_video),
        "--output-fps",
        str(settings.output_fps),
        "--inference-workers",
        str(settings.inference_workers),
    ]
    command.extend(['--racket-pose-mode', settings.racket_pose_mode,
                    '--inference-schedule', settings.inference_schedule,'--racket-ipc',settings.racket_ipc])
    if settings.pose_model != "configured":
        command.extend(['--pose-model', effective_pose_model or settings.pose_model])
    if settings.processing_mode != 'auto':
        command.extend(['--processing-mode', settings.processing_mode])
    if (
        settings.processing_mode == "offline"
        and settings.racket_pose_mode == "legacy"
        and settings.algo2_dual_view
        and settings.inference_schedule == "barrier"
    ):
        pose_name = str(effective_pose_model or settings.pose_model or "").lower()
        auto_det_workers = 2 if "yolo26n" in pose_name else 1
        command.extend(["--det-workers", str(auto_det_workers)])
    target_stream_id = (
        settings.mapped_stream_id
        if settings.stream_id == LOCAL_VIDEO_ID
        else (
            settings.stream_id
            if settings.stream_id not in (LOCAL_VIDEO_ID, CUSTOM_STREAM_ID)
            else ""
        )
    )
    if target_stream_id:
        command.extend(["--stream-id", target_stream_id])
    if settings.algo2_dual_view:
        command.append("--algo2-dual-view")
    else:
        command.append("--no-dual-view")
    if settings.live_mode and settings.processing_mode in ('auto', 'realtime'):
        command.extend(["--live-mode", "--drop-stale-frames"])
    if settings.live_3d_preview:
        command.append("--live-3d-preview")
    if not settings.save_video:
        command.append("--no-save-video")
    if settings.realtime_swing_events:
        command.extend(
            [
                "--realtime-swing-events",
                "--realtime-swing-json",
                str(event_json),
                "--realtime-swing-html",
                str(event_html),
                "--realtime-swing-clips-dir",
                str(clips_dir),
                "--realtime-swing-event-log",
                str(event_log),
                "--realtime-analysis-interval",
                str(settings.analysis_interval),
                "--realtime-settle-frames",
                str(settings.settle_frames),
            ]
        )
    if settings.realtime_frame_output or settings.evidence_bundle:
        command.extend(
            [
                "--realtime-frame-output",
                "--realtime-frame-jsonl",
                str(frame_jsonl),
                "--realtime-frame-snapshot-json",
                str(frame_snapshot),
            ]
        )
    if settings.evidence_bundle:
        command.extend(["--evidence-manifest", str(evidence_manifest)])
    if settings.realtime_coach:
        command.extend(
            [
                "--realtime-coach",
                "--realtime-coach-max-suggestions",
                str(settings.max_suggestions),
                "--realtime-coach-min-confidence",
                str(settings.min_confidence),
            ]
        )
    if settings.deepseek_coach:
        command.append("--deepseek-coach")
    else:
        command.extend(["--llm-coach", settings.llm_coach])
    if settings.coach_tts:
        command.append("--realtime-coach-tts")
        if not settings.coach_tts_playback:
            command.append("--realtime-coach-tts-no-playback")
    if settings.hdmi_output:
        command.extend(
            [
                "--hdmi-output",
                "--display-origin",
                str(settings.display_origin_x),
                str(settings.display_origin_y),
            ]
        )
    artifacts = {
        "session_id": session_id,
        "session_dir": relative(session_dir),
        "output_video": relative(output_video),
        "event_json": relative(event_json),
        "event_log": relative(event_log),
        "report_path": relative(event_html),
        "report_url": f"/artifacts/{quote(relative(event_html))}",
        "clips_dir": relative(clips_dir),
        "frame_jsonl": relative(frame_jsonl),
        "frame_snapshot": relative(frame_snapshot),
        "evidence_manifest": relative(evidence_manifest),
        "evidence_manifest_url": (
            f"/artifacts/{quote(relative(evidence_manifest))}"
        ),
        "preview_path": relative(preview),
    }
    if settings.live_3d_preview:
        artifacts["live_3d_path"] = relative(output_video.with_name(output_video.stem + "_3d_latest.json"))
    return command, artifacts
