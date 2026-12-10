#!/usr/bin/env python3
"""Batch-export `<stem>_swing_events.json` into each source video's directory."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import yaml

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PYTHON = REPO_ROOT / "venv_yolo26" / "bin" / "python"
DEFAULT_CONFIG = "configs/yolo26_tennis_config.yaml"
DEFAULT_POSE_MODEL = "yolo26n-pose.mlpackage"
DEFAULT_RACKET_POSE_MODE = "legacy"
VALIDITY_POLICY = "batch_swing_validity_v2"
INCOMING_BALL_POLICY = {
    "lookback_seconds": 0.40,
    "contact_window_seconds": 0.12,
    "max_sample_interval_seconds": 0.10,
    "max_step_px": 140,
    "min_approach_px": 12,
    "max_racket_distance_px": 180,
}

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from ball_observation_contract import measurement_ball
from batch_contact_recheck import RECHECK_THRESHOLD, annotate_contact_recheck, pending_anchors
from image_motion_measurements import source_timestamp


@dataclass
class VideoProcessResult:
    video: Path
    target_json: Path
    status: str  # "ok" | "skipped" | "dry_run" | "failed"
    events_count: Optional[int] = None
    elapsed_s: float = 0.0
    error: Optional[str] = None


def _has_hidden_component(rel_path: Path) -> bool:
    return any(part.startswith(".") for part in rel_path.parts)


def discover_videos(target: Path, recursive: bool = True) -> List[Path]:
    """Return sorted video paths under `target` (file or directory), ignoring hidden/._* files."""
    resolved = target.expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")
    if resolved.is_file():
        if resolved.name.startswith(".") or resolved.suffix.lower() not in VIDEO_EXTENSIONS:
            return []
        return [Path(os.path.abspath(resolved))]

    iterator = resolved.rglob("*") if recursive else resolved.iterdir()
    videos: List[Path] = []
    for candidate in iterator:
        if not candidate.is_file():
            continue
        try:
            rel = candidate.relative_to(resolved)
        except ValueError:
            continue
        if _has_hidden_component(rel):
            continue
        if candidate.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(Path(os.path.abspath(candidate)))
    return sorted(videos)


def read_swing_analysis(path: Path) -> Optional[dict]:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    events = data.get("events")
    if not isinstance(events, list):
        return None
    return data if all(isinstance(event, dict) for event in events) else None


def read_swing_events_count(path: Path) -> Optional[int]:
    analysis = read_swing_analysis(path)
    return len(analysis["events"]) if analysis is not None else None


def incoming_ball_evidence(event: dict, features: dict) -> dict:
    policy = INCOMING_BALL_POLICY
    contact_time, basis = source_timestamp(features.get(event["contact_frame"], {}))
    evidence = {"status": "source_time_unavailable", "accuracy_validated": False, "sample_count": 0}
    if basis != "media_pts" or contact_time is None:
        return evidence

    samples = []
    for frame_id, row in features.items():
        if not event["start_frame"] <= frame_id <= event["end_frame"]:
            continue
        timestamp, basis = source_timestamp(row)
        if (basis != "media_pts" or timestamp is None
                or not contact_time - policy["lookback_seconds"] <= timestamp <= contact_time + policy["contact_window_seconds"]):
            continue
        position, provenance = measurement_ball(row)
        if provenance == "fresh_model_observation":
            samples.append((frame_id, timestamp, position, row))

    evidence["sample_count"] = len(samples)
    if len(samples) < 3:
        evidence["status"] = "insufficient_observations"
        return evidence

    moving = []
    approaches = []
    for first, middle, last in zip(samples, samples[1:], samples[2:]):
        if middle[0] != first[0] + 1 or last[0] != middle[0] + 1 or middle[1] > contact_time:
            continue
        if not all(0 < b[1] - a[1] <= policy["max_sample_interval_seconds"] for a, b in ((first, middle), (middle, last))):
            continue
        points = [first[2], middle[2], last[2]]
        if (not all(0 < math.dist(a, b) <= policy["max_step_px"] for a, b in zip(points, points[1:]))
                or math.dist(points[0], points[-1]) < policy["min_approach_px"]):
            continue
        if sum((b - a) * (c - b) for a, b, c in zip(*points)) < 0:
            continue
        segment = {
            "frame_ids": [first[0], middle[0], last[0]],
            "timestamps_seconds": [first[1], middle[1], last[1]],
            "ball_positions_px": points,
        }
        offset = abs(last[1] - contact_time)
        moving.append((offset, segment))
        racket = last[3].get("racket_center")
        if (offset > policy["contact_window_seconds"] or last[3].get("racket_center_source") != "detected"
                or not isinstance(racket, (list, tuple)) or len(racket) != 2
                or not all(type(value) in (float, int) and math.isfinite(value) for value in racket)):
            continue
        d0, d1, d2 = (math.dist(point, racket) for point in points)
        if d0 > d1 > d2 and d0 - d2 >= policy["min_approach_px"] and d2 <= policy["max_racket_distance_px"]:
            segment = {
                **segment, "racket_reference_frame": last[0], "racket_reference_px": racket,
                "approach_distance_px": round(d0 - d2, 2), "end_distance_to_racket_px": round(d2, 2),
            }
            approaches.append((offset, d2, segment))

    if approaches:
        evidence.update(min(approaches, key=lambda item: item[:2])[2], status="supported")
    elif moving:
        evidence.update(min(moving, key=lambda item: item[0])[1], status="moving_no_approach")
    else:
        evidence["status"] = "motion_unresolved"
    return evidence


def annotate_swing_validity(analysis: dict) -> None:
    summary = analysis.setdefault("summary", {})
    minimum_frames = (summary.get("thresholds") or {}).get("min_event_frames")
    frame_ids = {row["frame"] for row in analysis.get("frame_trace", []) if type(row.get("frame")) is int}
    first_frame = min(frame_ids, default=None)
    last_frame = max(frame_ids, default=None)
    counts = dict.fromkeys(("candidate", "needs_review", "invalid"), 0)
    features = {row["frame_id"]: row for row in analysis.get("features", []) if type(row.get("frame_id")) is int}
    features = dict(sorted(features.items()))
    incoming_counts = Counter()

    for event in analysis["events"]:
        start, contact, peak, end = (event.get(key) for key in (
            "start_frame", "contact_frame", "peak_frame", "end_frame",
        ))
        timing = event.get("phase_timing") or {}
        tracked_duration = timing.get("duration_seconds")
        reported_time = timing.get("status") == "reported_media_time"
        duration_frames = event.get("duration_frames")
        invalid = []
        if event.get("is_shadow_swing") is True:
            invalid.append("shadow_swing")
        if (any(type(anchor) is not int or anchor < 0 for anchor in (start, contact, peak, end))
                or not (start < end and start <= contact <= end and start <= peak <= end)):
            invalid.append("invalid_event_range")
        elif frame_ids and not {start, contact, peak, end}.issubset(frame_ids):
            invalid.append("event_anchor_missing_from_trace")
        if type(minimum_frames) is int and type(duration_frames) is int and duration_frames < minimum_frames:
            invalid.append("below_minimum_frames")
        if reported_time and (
            type(tracked_duration) not in (int, float)
            or not math.isfinite(tracked_duration)
            or tracked_duration <= 0
        ):
            invalid.append("invalid_reported_duration")
        if invalid:
            event["swing_validity"] = {"status": "invalid", "reasons": invalid}
            counts["invalid"] += 1
            continue

        trajectory = incoming_ball_evidence(event, features)
        event["incoming_ball_evidence"] = trajectory
        incoming_counts[trajectory["status"]] += 1
        review = []
        if event.get("contact_status") not in ("candidate", "confirmed"):
            review.append("contact_not_supported")
        if start == first_frame or end == last_frame:
            review.append("video_boundary")
        if event.get("stroke_type") in (None, "", "Unknown"):
            review.append("stroke_type_unknown")
        if not reported_time:
            review.append("source_timing_unavailable")
        if (event.get("quality_flags") or {}).get("review_recommended") is True:
            review.append("evidence_quality_review")
        if trajectory["status"] != "supported":
            review.append("incoming_ball_" + trajectory["status"])
        status = "needs_review" if review else "candidate"
        event["swing_validity"] = {"status": status, "reasons": review}
        counts[status] += 1

    summary["swing_validity"] = {
        "policy_version": VALIDITY_POLICY, "counts": counts,
        "incoming_ball_counts": dict(incoming_counts), "incoming_ball_policy": INCOMING_BALL_POLICY,
    }


def is_valid_swing_json(path: Path) -> bool:
    """Return True iff `path` exists, is non-empty, and parses as a valid swing JSON dict."""
    return read_swing_events_count(path) is not None


def resolve_python_executable(repo_root: Path = REPO_ROOT) -> Path:
    """Resolve the interpreter: $TENNIS_PYTHON, else `./venv_yolo26/bin/python` if it runs, else current."""
    override = os.environ.get("TENNIS_PYTHON")
    if override and Path(override).exists():
        return Path(override)
    preferred = repo_root / "venv_yolo26" / "bin" / "python"
    if preferred.exists():
        return preferred
    return Path(sys.executable)


def build_main_pipe_command(
    video_path: Path,
    tmp_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    python_executable: Optional[Path] = None,
    config_path: str = DEFAULT_CONFIG,
    pose_model: str = DEFAULT_POSE_MODEL,
    racket_pose_mode: str = DEFAULT_RACKET_POSE_MODE,
    stream_id: Optional[str] = None,
    det_workers: Optional[int] = None,
    shm_slots: Optional[int] = None,
    max_frames: Optional[int] = None,
) -> List[str]:
    """Build exact headless offline `main_pipe.py` command writing intermediates to `tmp_dir`."""
    py_exe = python_executable or resolve_python_executable(repo_root)
    tmp_output_video = tmp_dir / f"{video_path.stem}.mp4"
    tmp_swing_json = tmp_dir / f"{video_path.stem}_swing_events.json"

    cmd = [
        str(py_exe),
        str(repo_root / "main_pipe.py"),
        "--config",
        str(config_path),
        "--input",
        str(video_path),
        "--output",
        str(tmp_output_video),
        "--algo2-dual-view",
        "--processing-mode",
        "offline",
        "--headless",
        "--racket-pose-mode",
        str(racket_pose_mode),
        "--pose-model",
        str(pose_model),
        "--analyze-swings",
        "--swing-output-json",
        str(tmp_swing_json),
    ]
    if stream_id:
        cmd.extend(["--stream-id", str(stream_id)])
    if det_workers is not None:
        cmd.extend(["--det-workers", str(int(det_workers))])
    if shm_slots is not None:
        cmd.extend(["--shm-slots", str(int(shm_slots))])
    if max_frames is not None:
        cmd.extend(["--max-frames", str(int(max_frames))])
    return cmd


def _run_analysis(command, runner, run_kwargs, stage):
    proc = runner(command, **run_kwargs)
    if proc.returncode:
        tail = "\n".join(str(proc.stdout or "").splitlines()[-10:])
        raise ValueError(f"{stage} exited with code {proc.returncode}" + (f": {tail}" if tail else ""))
    output_path = Path(command[command.index("--swing-output-json") + 1])
    analysis = read_swing_analysis(output_path)
    if analysis is None:
        raise ValueError(f"{stage} produced invalid or missing swing JSON")
    return analysis


def _write_recheck_config(config_path, repo_root, destination):
    with (repo_root / config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    detector = config.get("unified_detection") or {}
    threshold = detector.get("ball_confidence_threshold")
    if type(threshold) not in (int, float) or not RECHECK_THRESHOLD < threshold <= 1:
        return False
    detector["ball_confidence_threshold"] = RECHECK_THRESHOLD
    destination.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return True


def process_video(
    video: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
    python_executable: Optional[Path] = None,
    config_path: str = DEFAULT_CONFIG,
    pose_model: str = DEFAULT_POSE_MODEL,
    racket_pose_mode: str = DEFAULT_RACKET_POSE_MODE,
    stream_id: Optional[str] = None,
    det_workers: Optional[int] = None,
    shm_slots: Optional[int] = None,
    max_frames: Optional[int] = None,
    quiet: bool = False,
    output_dir: Optional[Path] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> VideoProcessResult:
    """Analyze recheck candidates and atomically publish `<stem>_swing_events.json`."""
    target_json = (Path(output_dir) if output_dir else video.parent) / f"{video.stem}_swing_events.json"
    existing_count = read_swing_events_count(target_json)
    if not force and existing_count is not None:
        return VideoProcessResult(
            video=video,
            target_json=target_json,
            status="skipped",
            events_count=existing_count,
        )
    if dry_run:
        return VideoProcessResult(
            video=video,
            target_json=target_json,
            status="dry_run",
        )

    exec_fn = runner or subprocess.run
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tennis_swing_") as tmp_str:
        tmp_dir = Path(tmp_str)
        cmd = build_main_pipe_command(
            video,
            tmp_dir,
            repo_root=repo_root,
            python_executable=python_executable,
            config_path=config_path,
            pose_model=pose_model,
            racket_pose_mode=racket_pose_mode,
            stream_id=stream_id,
            det_workers=det_workers,
            shm_slots=shm_slots,
            max_frames=max_frames,
        )
        run_kwargs = {
            "cwd": str(repo_root),
            "check": False,
        }
        if quiet:
            run_kwargs["stdout"] = subprocess.PIPE
            run_kwargs["stderr"] = subprocess.STDOUT
            run_kwargs["text"] = True
        staged_tmp = None
        try:
            analysis = _run_analysis(cmd, exec_fn, run_kwargs, "main_pipe")
            pending = pending_anchors(analysis)
            trial = None
            trial_config = tmp_dir / "contact-recheck.yaml"
            if pending and _write_recheck_config(config_path, repo_root, trial_config):
                recheck_cmd = list(cmd)
                recheck_cmd[cmd.index("--config") + 1] = str(trial_config)
                recheck_cmd[cmd.index("--output") + 1] = str(tmp_dir / "recheck.mp4")
                recheck_cmd[cmd.index("--swing-output-json") + 1] = str(tmp_dir / "recheck-events.json")
                trial = _run_analysis(recheck_cmd, exec_fn, run_kwargs, "contact recheck")
            annotate_contact_recheck(analysis, pending, trial)
            annotate_swing_validity(analysis)
            target_json.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target_json.parent,
                                             prefix=f".{target_json.name}.", suffix=".tmp", delete=False) as file:
                staged_tmp = Path(file.name)
                json.dump(analysis, file, ensure_ascii=False, indent=2)
            os.replace(staged_tmp, target_json)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            if staged_tmp is not None:
                staged_tmp.unlink(missing_ok=True)
            return VideoProcessResult(
                video=video,
                target_json=target_json,
                status="failed",
                elapsed_s=time.perf_counter() - started,
                error=str(exc),
            )

    return VideoProcessResult(
        video=video,
        target_json=target_json,
        status="ok",
        events_count=len(analysis["events"]),
        elapsed_s=time.perf_counter() - started,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="批量离线无渲染分析目录中的网球视频，并将 <视频名>_swing_events.json 输出到各视频同目录"
    )
    parser.add_argument("target", help="目标视频文件或目录路径")
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="仅扫描目标目录第一层，不递归子目录",
    )
    parser.set_defaults(recursive=True)
    parser.add_argument("--force", action="store_true", help="覆盖重跑已存在的 *_swing_events.json")
    parser.add_argument("--dry-run", action="store_true", help="仅预览待处理/跳过清单，不执行推理")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"主配置文件路径，默认 {DEFAULT_CONFIG}")
    parser.add_argument("--pose-model", default=DEFAULT_POSE_MODEL, help=f"姿态模型路径，默认 {DEFAULT_POSE_MODEL}")
    parser.add_argument(
        "--racket-pose-mode",
        choices=("legacy", "exclusive", "shadow", "active"),
        default=DEFAULT_RACKET_POSE_MODE,
        help=f"球拍方案，默认 {DEFAULT_RACKET_POSE_MODE}",
    )
    parser.add_argument("--stream-id", default=None, help="显式指定 ROI/镜面配置 stream_id")
    parser.add_argument("--det-workers", type=int, default=None, help="覆盖独立 Core ML 检测子进程数")
    parser.add_argument("--shm-slots", type=int, default=None, help="覆盖共享内存缓冲槽数")
    parser.add_argument("--max-frames", type=int, default=None, help="每个视频最多处理帧数")
    parser.add_argument("--quiet", action="store_true", help="静默子进程日志，仅输出批处理进度与汇总")
    parser.add_argument("--output-dir", default=None, help="JSON 输出目录；默认写在各视频同目录")
    parser.add_argument("--python", dest="python_executable", default=None, help="指定解释器；默认 $TENNIS_PYTHON 或 venv_yolo26")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    target = Path(args.target)
    try:
        videos = discover_videos(target, recursive=args.recursive)
    except FileNotFoundError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    if not videos:
        print(f"⚠️ 未在 {target} 找到视频文件 ({', '.join(sorted(VIDEO_EXTENSIONS))})")
        return 0

    print(f"📂 共发现 {len(videos)} 个视频文件 | pose={args.pose_model} | mode={args.racket_pose_mode}")
    results: List[VideoProcessResult] = []
    for idx, video in enumerate(videos, start=1):
        print(f"[{idx}/{len(videos)}] 🎬 {video}")
        res = process_video(
            video,
            force=args.force,
            dry_run=args.dry_run,
            config_path=args.config,
            pose_model=args.pose_model,
            racket_pose_mode=args.racket_pose_mode,
            stream_id=args.stream_id,
            det_workers=args.det_workers,
            shm_slots=args.shm_slots,
            max_frames=args.max_frames,
            quiet=args.quiet,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            python_executable=Path(args.python_executable) if args.python_executable else None,
        )
        results.append(res)
        if res.status == "ok":
            print(f"  ✅ 完成 ({res.elapsed_s:.2f}s) | {res.events_count} events -> {res.target_json}")
        elif res.status == "skipped":
            print(f"  ⏭️ 已跳过（已存在有效结果 {res.events_count} events）: {res.target_json}")
        elif res.status == "dry_run":
            print(f"  📝 [Dry-Run] 将输出 -> {res.target_json}")
        else:
            print(f"  ❌ 失败 ({res.elapsed_s:.2f}s): {res.error}", file=sys.stderr)

    ok_n = sum(1 for r in results if r.status == "ok")
    skip_n = sum(1 for r in results if r.status == "skipped")
    dry_n = sum(1 for r in results if r.status == "dry_run")
    fail_n = sum(1 for r in results if r.status == "failed")
    print(f"\n📊 汇总: 成功={ok_n} | 跳过={skip_n} | 预览={dry_n} | 失败={fail_n}")
    return 1 if fail_n > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
