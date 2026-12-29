#!/usr/bin/env python3
"""Local-only web control panel for ROI preview and main_pipe lifecycle."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import cv2
import numpy as np
import yaml

from analysis_data_contracts import generate_session_id
from racket_projection import projection_audit
from calibrate_roi import capture_calibration_frame
from control_panel import mirror_context
from manual_review_workflow import (
    MAX_ANNOTATION_BYTES,
    discover_session_paths,
    load_review_state,
    process_manual_review,
)
from roi_stream_config import sanitize_stream_source
from swing_session_summary import build_session_coaching_summary
from analysis_metric_delivery import event_analysis_metrics, scoring_blockers
from analysis_provenance import analysis_build_info


from control_panel.settings import (
    CUSTOM_STREAM_ID,
    CUSTOM_STREAM_SCHEMES,
    ENVIRONMENT_NAME_PATTERN,
    LOCAL_VIDEO_ID,
    MAX_REQUEST_BYTES,
    MAX_VIDEO_BYTES,
    SESSION_NAME_PATTERN,
    VIDEO_SUFFIXES,
    ControlSettings,
    _bool,
    _number,
    _session_capture_time,
    inject_rtsp_credentials,
    load_local_environment_variable,
    load_stream_profiles,
    sort_points_tl_tr_br_bl,
    validate_custom_stream_source,
)
from control_panel.db_store import normalize_stroke_side
from control_panel import command_builder, player_review, roi_preview
from control_panel.http_handler import create_handler
from control_panel.session_store import SessionStore
from control_panel.astra import ReviewCenter

_CONTROL_ROOT = Path(__file__).resolve().parent
_CONTROL_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_CONTROL_MODULE_SHA256 = {
    path.relative_to(_CONTROL_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((_CONTROL_ROOT / "control_panel").glob("*.py"))
}
_CONTROL_IMPORTED_AT_UNIX_NS = time.time_ns()
_RESIDENT_SOCKET_ENV = "TENNIS_RESIDENT_COREML_SOCKET"


@dataclass
class AnalysisLaunch:
    process: subprocess.Popen
    runtime_directory: Path
    command: List[str]
    artifacts: Dict[str, str]
    model: Dict[str, Any]
    logs: deque
    signature: Any = None
    ground_binding: Any = None
    ready: bool = False
    activated: bool = False
    review_on_completion: bool = False


class ResidentModelHost:
    """Own the resident models for the lifetime of the control panel."""

    def __init__(self):
        self._directory = None
        self._process = None
        self._reader = None
        self._startup = threading.Event()
        self.readiness = None

    def start(self, workspace, executable, models, timeout=90.0):
        self._directory = Path(tempfile.mkdtemp(prefix="tn-model-", dir="/tmp"))
        socket = self._directory / "rpc.sock"
        command = [str(executable), "-u", "-m", "resident_coreml", "--socket", str(socket)]
        for source, units, copies in models:
            command.extend(("--model", str(source), units, str(copies)))
        environment = os.environ.copy()
        environment.pop(_RESIDENT_SOCKET_ENV, None)
        try:
            self._process = subprocess.Popen(
                command, cwd=workspace, env=environment, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            self._reader = threading.Thread(
                target=self._read_output, args=(self._process.stdout,),
                daemon=True, name="tennis-resident-model-log-reader",
            )
            self._reader.start()
            if not self._startup.wait(timeout):
                raise RuntimeError("等待常驻模型启动超时")
            if self.readiness is None or self._process.poll() is not None or not socket.is_socket():
                raise RuntimeError("常驻模型进程在就绪前退出")
        except BaseException:
            self.close()
            raise

    def _read_output(self, stream):
        try:
            with stream:
                for line in stream:
                    line = line.rstrip()
                    if line in {"TENNIS_RESIDENT_READY", "TENNIS_RESIDENT_DEGRADED"}:
                        self.readiness = "ready" if line == "TENNIS_RESIDENT_READY" else "degraded"
                        self._startup.set()
                    elif line:
                        print(f"[resident] {line}", flush=True)
        finally:
            self._startup.set()

    def pid(self):
        process = self._process
        if self.readiness is not None and process is not None and process.poll() is None:
            return process.pid
        return None

    def socket_path(self):
        directory = self._directory
        if directory is not None and self.pid() is not None:
            return directory / "rpc.sock"
        return None

    def close(self):
        process, directory, reader = self._process, self._directory, self._reader
        self._process = self._directory = self._reader = None
        try:
            if process is not None:
                with suppress(OSError):
                    process.stdin.close()
                try:
                    process.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        finally:
            if reader is not None:
                reader.join(timeout=1.0)
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)


class LocalPipelineController:
    """Own one main_pipe subprocess and expose only sanitized state."""

    def __init__(
        self,
        workspace: Path,
        config_path: Path,
        roi_config_path: Path,
        frontend_path: Path,
        username_env: str = "TENNIS_RTSP_USERNAME",
        password_env: str = "TENNIS_RTSP_PASSWORD",
    ):
        self.workspace = workspace.resolve()
        self.config_path = config_path.resolve()
        self.roi_config_path = roi_config_path.resolve()
        self.frontend_path = frontend_path.resolve()
        self.username_env = str(username_env)
        self.password_env = str(password_env)
        # Load only camera credentials, never expose file contents to the browser.
        credentials_path = self.workspace / ".camera-credentials.local.env"
        for name in (self.username_env, self.password_env):
            load_local_environment_variable(credentials_path, name)
        self.token = secrets.token_urlsafe(24)
        self.streams = load_stream_profiles(self.roi_config_path)
        for stream in self.streams:
            for name in self._camera_variable_names(stream["stream_id"]):
                load_local_environment_variable(credentials_path, name)
        self._lock = threading.RLock()
        self._change_condition = threading.Condition()
        self._server_stop_event = threading.Event()
        self._process: Optional[subprocess.Popen] = None
        self._resident_model_host: Optional[ResidentModelHost] = None
        self._resident_model_state = "disabled"
        self._active_racket_model = None
        self._preparation: Optional[AnalysisLaunch] = None
        self._canceling_preparation: Optional[subprocess.Popen] = None
        self._state = "stopped"
        self._started_at: Optional[float] = None
        self._stopped_at: Optional[float] = None
        self._returncode: Optional[int] = None
        self._logs = deque(maxlen=300)
        self._public_command: List[str] = []
        self._artifacts: Dict[str, str] = {}
        self._ground_contexts = {}
        self._mirror_contexts = {}
        self._session_store = SessionStore(self.workspace, self._lock, lambda: self._artifacts)
        self.review_center = ReviewCenter(self)

    def _notify_change(self) -> None:
        with self._change_condition:
            self._change_condition.notify_all()

    def is_server_stopped(self) -> bool:
        return self._server_stop_event.is_set()

    def stop_server(self) -> None:
        self._server_stop_event.set()
        self._notify_change()

    def start_resident_models(self, config: Dict[str, Any]) -> None:
        from coreml_rgb_runtime import _supported_host

        if self._resident_model_host is not None:
            return
        if not _supported_host():
            self._resident_model_state = "unavailable"
            return
        models = self._resident_model_plan(config)
        if not models:
            self._resident_model_state = "unavailable"
            return
        print("[resident] 正在加载检测和人体姿态模型", flush=True)
        host = ResidentModelHost()
        try:
            host.start(self.workspace, self._pipeline_python(), models)
        except (OSError, RuntimeError) as error:
            self._resident_model_state = "failed"
            print(f"[resident] {error}", flush=True)
        else:
            self._resident_model_host = host
            print(f"[resident] {'常驻模型已就绪' if host.readiness == 'ready' else '部分常驻模型已就绪'}", flush=True)

    def _resident_model_plan(self, config: Dict[str, Any]):
        models = {}

        def add(source, units, copies):
            if source is None:
                return
            path = (self.workspace / source).resolve()
            if path.suffix in {".mlpackage", ".mlmodel"} and path.exists():
                key = (path, units)
                models[key] = max(copies, models.get(key, 0))

        detector = config.get("unified_detection") or {}
        if str(detector.get("compute_units", "ALL")).upper() == "ANE":
            add(detector.get("model_path"), "ANE", 2)
        if str(config.get("pose_compute_units", "ALL")).upper() == "ALL":
            pose_copies = 1 if (config.get("pipeline_perf") or {}).get("pose_stitched_single_pass") else 2
            for choice in ("configured", "yolo26n-pose.mlpackage", "yolo26m-pose.mlpackage"):
                try:
                    source = self._resolve_pose_model_path(choice, config)
                except ValueError:
                    continue
                add(source, "ALL", pose_copies)
        return [(path, units, copies) for (path, units), copies in models.items()]

    def _resident_model_status(self):
        host = self._resident_model_host
        if host is None:
            return {"state": self._resident_model_state, "pid": None}
        pid = host.pid()
        return {"state": host.readiness if pid is not None else "failed", "pid": pid}

    def _pipeline_python(self):
        preferred = self.workspace / "venv_yolo26/bin/python"
        return preferred if preferred.exists() else Path(sys.executable)

    def public_config(self) -> Dict[str, Any]:
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        realtime = config.get("realtime_swing") or {}
        from astra_transport import configured as astra_configured
        deepseek_env = (realtime.get("deepseek") or {}).get("api_key_env") or "DEEPSEEK_API_KEY"
        roi = config.get("roi_settings") or {}
        perf = config.get("pipeline_perf") or {}
        default_stream = next(
            (
                stream["stream_id"]
                for stream in self.streams
                if stream.get("default")
            ),
            self.streams[0]["stream_id"],
        )
        configured_pose_model = str(config.get("yolo_pose_model_path") or "yolo26m-pose.mlpackage")
        det_cfg = config.get("unified_detection") or {}
        det_model_path = str(det_cfg.get("model_path") or "yolo26n.mlpackage")
        det_path_obj = Path(det_model_path)
        det_raw_name = (
            det_path_obj.parent.name
            if det_path_obj.name == "model.mlpackage" and det_path_obj.parent.name
            else det_path_obj.stem
        )
        exp_match = re.search(r"(exp\d+-\d+)", det_raw_name)
        det_model_label = exp_match.group(1) if exp_match else det_raw_name
        model_640_available = (
            self.workspace
            / "models/racket_pose/candidates/bn-repaired-640-v1/racket_pose_bounded_fp16_640.mlpackage"
        ).is_dir()
        pose_n_available = (self.workspace / "yolo26n-pose.mlpackage").is_dir()
        return {
            "token": self.token,
            "coach_providers": {"astra": astra_configured(), "deepseek": bool(os.environ.get(deepseek_env, "").strip())},
            "resident_models": self._resident_model_status(),
            "camera_credentials_configured": {
                stream["stream_id"]: all(self._saved_credentials(stream["stream_id"]))
                for stream in self.streams
            },
            "streams": [dict(s, roi_revision=mirror_context.profile_revision(s)) for s in self.streams],
            "detector_model": {
                "path": det_model_path,
                "label": det_model_label,
                "compute_units": str(det_cfg.get("compute_units") or "ANE"),
            },
            "racket_model_profiles": {
                "configured": {"available": True, "imgsz": (config.get('racket_pose') or {}).get('imgsz', 960)},
                "640_shadow": {"available": model_640_available, "imgsz": 640},
            },
            "pose_models": {
                "configured": {"available": True, "path": configured_pose_model},
                "yolo26n-pose.mlpackage": {"available": pose_n_available},
                "yolo26m-pose.mlpackage": {
                    "available": (
                        (self.workspace / "yolo26m-pose.mlpackage").is_dir()
                        or (self.workspace / "models/yolo26m-pose.mlpackage").is_dir()
                    )
                },
            },
            "credentials_configured": bool(
                os.environ.get(self.username_env)
                and os.environ.get(self.password_env)
            ),
            "defaults": {
                "stream_id": default_stream,
                "output_dir": "data/analysis_results/control_panel",
                "session_name": "live_session",
                "output_fps": float(
                    (config.get("video_processing") or {}).get(
                        "output_fps",
                        25,
                    )
                ),
                "inference_workers": int(
                    perf.get("inference_workers", 8)
                ),
                "roi_enabled": bool(roi.get("enabled", True)),
                "crop_margin": int(roi.get("crop_margin", 12)),
                "show_roi_boundary": True,
                "show_roi_fill": False,
                "show_roi_points": True,
                "live_mode": True,
                "analysis_mode": "standard" if model_640_available else "lite",
                "racket_pose_mode": "shadow" if model_640_available else "legacy",
                "processing_mode": "buffered",
                "inference_schedule": "barrier",
                "racket_ipc": "shared_memory" if model_640_available else "queue",
                "racket_model_profile": "640_shadow" if model_640_available else "configured",
                "pose_model": "yolo26n-pose.mlpackage" if pose_n_available else "configured",
                "save_video": False,
                "realtime_swing_events": True,
                "realtime_frame_output": bool(
                    realtime.get("frame_output_enabled", False)
                ),
                "evidence_bundle": True,
                "live_3d_preview": False,
                "realtime_coach": True,
                "max_suggestions": int(
                    realtime.get("coach_max_suggestions", 3)
                ),
                "min_confidence": float(
                    realtime.get("coach_min_confidence", 0.45)
                ),
                "analysis_interval": int(
                    realtime.get("analysis_interval_frames", 5)
                ),
                "settle_frames": int(
                    realtime.get("settle_frames") or 15
                ),
                "deepseek_coach": False,
                "llm_coach": "off",
                "coach_tts": bool((realtime.get("coach_tts") or {}).get("enabled", False)),
                "coach_tts_playback": bool((realtime.get("coach_tts") or {}).get("playback", True)),
                "hdmi_output": False,
                "display_origin_x": 0,
                "display_origin_y": 0,
            },
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            self._refresh_process_state()
            elapsed = (
                max(0.0, time.time() - self._started_at)
                if self._started_at is not None
                and self._state in {"running", "stopping"}
                else 0.0
            )
            return {
                "state": self._state,
                "pid": (
                    int(self._process.pid)
                    if self._process is not None
                    and self._process.poll() is None
                    else None
                ),
                "started_at": self._started_at,
                "stopped_at": self._stopped_at,
                "elapsed_seconds": round(elapsed, 1),
                "returncode": self._returncode,
                "command": list(self._public_command),
                "logs": list(self._logs),
                "artifacts": dict(self._artifacts),
                "racket_model": self._active_racket_model,
                "resident_models": self._resident_model_status(),
                **self._preparation_status(),
                "service_build": {
                    "schema": "tennis.control-service-build.v1",
                    "pid": os.getpid(),
                    "loaded_at_unix_ns": _CONTROL_IMPORTED_AT_UNIX_NS,
                    "control_source_sha256": _CONTROL_SOURCE_SHA256,
                    "control_module_sha256": dict(_CONTROL_MODULE_SHA256),
                    "hash_semantics": "source files at module import; restart required after source edits",
                    "analysis_build": analysis_build_info(),
                },
            }

    def video_context(self, payload, *, face=False):
        from control_panel.video_context import video_context
        if face:
            from control_panel.face_suggestion import suggest_player, session_source
            if payload.get("consent") is not True:
                raise ValueError("请确认本次本机人脸比对已获授权")
            if payload.get("session_id"):
                source = session_source(self._session_store, payload["session_id"])
                return suggest_player(self._session_store, source, exclude_session=payload["session_id"])
        stream = self._stream_from_payload({"stream_id": LOCAL_VIDEO_ID, "video_id": payload.get("video_id")})
        source = Path(stream["source"])
        if face:
            return suggest_player(self._session_store, source)
        return video_context(self._session_store, self.streams, source)

    def video_reference(self, payload):
        from control_panel.video_context import reference_frame
        stream = self._stream_from_payload({"stream_id": LOCAL_VIDEO_ID, "video_id": payload.get("video_id")})
        return reference_frame(self._session_store, self.streams, Path(stream["source"]), payload)

    def preview(self, payload: Dict[str, Any]) -> bytes:
        return self.preview_with_size(payload)[0]

    def preview_with_size(self, payload):
        stream = self._stream_from_payload(payload)
        source = self._authenticated_source(stream, payload)
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        frame = capture_calibration_frame(
            source,
            config,
            warmup_frames=3,
        )
        source_size = (frame.shape[1], frame.shape[0])
        clean = bool(payload.get("clean") or payload.get("raw"))
        if clean:
            height, width = frame.shape[:2]
            max_width = 1600
            if width > max_width:
                scale = max_width / width
                frame = cv2.resize(
                    frame,
                    (max_width, int(round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            preview = frame
        else:
            preview = self._draw_roi_preview(frame, stream)
        ok, encoded = cv2.imencode(
            ".jpg",
            preview,
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        if not ok:
            raise RuntimeError("ROI 预览图编码失败")
        return encoded.tobytes(), source_size

    def _ground_binding(self, payload):
        from ground_calibration_store import source_binding
        stream = self._stream_from_payload(payload)
        source = self._authenticated_source(stream, payload)
        identity = stream.get('mapped_stream_id') or stream['stream_id']
        return source, source_binding(source, identity)

    def _speed_projection_audit(self, binding, document, *, size=None, historical=False):
        from swing_camera import configured_profile, projection
        size = size or (document or {}).get('image_size')
        if size and not historical:
            config = yaml.safe_load(self.config_path.read_text(encoding='utf-8')) or {}
            profile = configured_profile(config, binding['stream_id'], size)
            if profile:
                return projection(profile)
        return projection_audit(document)

    def ground_info(self, payload):
        _, binding = self._ground_binding(payload)
        with self._lock:
            resolved = self._resolve_ground_calibration(binding, historical=bool(payload.get('history_key')))
        return {'binding': binding, **resolved, 'projection_audit': self._speed_projection_audit(
            binding, resolved['calibration'], historical=bool(payload.get('history_key')))}

    def _ground_camera_binding(self, stream_id):
        from ground_calibration_store import source_binding
        stream = self._stream(stream_id)
        return source_binding(stream['source'], stream_id)

    def _resolve_ground_calibration(self, binding, *, historical=False):
        from ground_calibration_store import GroundCalibrationStore
        from ground_camera_profiles import GroundCameraProfiles
        profiles = GroundCameraProfiles(self.workspace)
        skipped_shared = False
        if profiles.directory.exists() and any(s['stream_id'] == binding['stream_id'] for s in self.streams):
            resolved = profiles.resolve(binding, self._ground_camera_binding(binding['stream_id']))
            if resolved is not None:
                # A historical ROI can predate a camera move. Compare the original
                # binding, not the copy that resolve() has rebound to this upload.
                if (not historical or binding['kind'] != 'video_sha256'
                        or resolved['application']['source_calibration_binding'] == binding):
                    return resolved
                skipped_shared = True
        calibration = GroundCalibrationStore(self.workspace).load(binding)
        result = {'calibration': calibration, 'application': None}
        if skipped_shared and calibration is None:
            result['calibration_unavailable_reason'] = (
                '已选历史机位，当前视频与共享标定来源不同，未沿用共享四角。请核对本片四角并保存')
        return result

    def import_ground_camera_profile(self, payload):
        from ground_camera_profiles import GroundCameraProfiles
        target = payload.get('target_stream_id')
        if not isinstance(target, str) or not target:
            raise ValueError('请选择共享标定的目标机位')
        with self._lock:
            binding = self._ground_camera_binding(target)
            profile = GroundCameraProfiles(self.workspace).save(payload.get('calibration'), binding)
        return {'profile': profile, 'projection_audit': self._speed_projection_audit(binding, profile['source_calibration']),
                'message': '已保存机位共享标定。下次分析按机位和原图匹配，已有结果保持不变。'}

    def ground_preview(self, payload):
        import base64
        source, binding = self._ground_binding(payload)
        config = yaml.safe_load(self.config_path.read_text(encoding='utf-8')) or {}
        frame = capture_calibration_frame(source, config, warmup_frames=3)
        height, width = frame.shape[:2]
        if width > 1600:
            frame = cv2.resize(frame, (1600, round(height*1600/width)))
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError('地面标定预览编码失败')
        nonce = secrets.token_hex(16)
        with self._lock:
            self._ground_contexts[nonce] = {'binding': binding, 'image_size': [width, height],
                                             'historical': bool(payload.get('history_key'))}
            while len(self._ground_contexts) > 20:
                self._ground_contexts.pop(next(iter(self._ground_contexts)))
            resolved = self._resolve_ground_calibration(binding, historical=bool(payload.get('history_key')))
            document = resolved['calibration']
            reason = resolved.get('calibration_unavailable_reason')
            if document and document['image_size'] != [width, height]:
                document = None
                reason = '标定原图尺寸不同，不能自动缩放；请重新核对当前机位四角'
        return {'context_id': nonce, 'binding': binding, 'image_size': [width, height],
                'image_base64': base64.b64encode(encoded).decode(), 'calibration': document,
                'projection_audit': self._speed_projection_audit(
                    binding, document, size=[width, height], historical=bool(payload.get('history_key'))),
                'application': resolved['application'], 'calibration_unavailable_reason': reason}

    def save_ground_calibration(self, payload, *, check_only=False):
        from ground_calibration_store import GroundCalibrationStore
        from ground_reference import normalize_calibration
        document = normalize_calibration(payload.get('calibration'))
        with self._lock:
            context = self._ground_contexts.get(payload.get('context_id'))
            if context is None:
                raise ValueError('请先加载当前输入的地面标定原图')
            _, binding = self._ground_binding(payload)
            if document['binding'] != context['binding'] or binding != context['binding']:
                raise ValueError('输入已改变，请重新加载标定原图')
            if document['image_size'] != context['image_size']:
                raise ValueError('标定原图尺寸不匹配')
            if check_only:
                return {'check_points': document['check_points'], 'accuracy_validated': False,
                        'projection_audit': self._speed_projection_audit(
                            binding, document, historical=context['historical'])}
            result = GroundCalibrationStore(self.workspace).save(document, binding)
        return {'calibration': result, 'projection_audit': self._speed_projection_audit(
                    binding, result, historical=context['historical']),
                'message': '已保存独立标定版本。下次分析加载，着地与准确性仍待核验。'}

    def _resolve_pose_model_path(self, pose_model: str, config: Dict[str, Any]) -> str:
        if pose_model == "configured":
            return str(config.get("yolo_pose_model_path") or "yolo26m-pose.mlpackage")
        if (
            pose_model == "yolo26m-pose.mlpackage"
            and not (self.workspace / "yolo26m-pose.mlpackage").is_dir()
            and (self.workspace / "models/yolo26m-pose.mlpackage").is_dir()
        ):
            return "models/yolo26m-pose.mlpackage"
        if not (self.workspace / pose_model).exists():
            raise ValueError(f"姿态模型不存在: {pose_model}")
        return pose_model

    def prepare(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._start_or_prepare(payload, prepare=True)

    def start(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("astra_review") is True:
            if (payload.get("stream_id") != LOCAL_VIDEO_ID or payload.get("roi_enabled") is False
                    or not any(s["stream_id"] == payload.get("mapped_stream_id") and s.get("points")
                               for s in self.streams)):
                raise ValueError("自动复核需选择本地录像并绑定拍摄机位")
            payload = dict(payload, evidence_bundle=True, realtime_swing_events=True,
                           realtime_frame_output=True, output_dir="data/analysis_results/control_panel")
        return self._start_or_prepare(payload, prepare=False)

    def _preparation_status(self):
        launch = self._preparation
        if launch is not None and launch.process.poll() is None:
            return {
                'preparation': 'ready' if launch.ready else 'loading',
                'preparation_id': launch.artifacts['session_id'],
            }
        return {'preparation': None, 'preparation_id': None}

    def _cancel_preparation(self) -> None:
        launch = self._preparation
        self._preparation = None
        if launch is not None:
            with suppress(OSError):
                launch.process.stdin.close()
            if launch.process.poll() is None:
                self._canceling_preparation = launch.process
            self._notify_change()

    @staticmethod
    def _file_stamp(path):
        stat = path.stat()
        return (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _preparation_signature(self, settings, source_stamp, config):
        # A prepared child has consumed these source and calibration files.
        # Check file identity as well as timestamps to reject replacement.
        dual = config.get('algo2_dual_view') or {}
        racket = config.get('racket_pose') or {}
        detector = config.get('unified_detection') or {}
        inputs = [
            self.roi_config_path,
            dual.get('config_path') or 'configs/dual_view_config.yaml',
            config.get('yolo_pose_model_path'),
            detector.get('model_path'),
        ]
        if racket.get('mode') != 'legacy':
            inputs.extend(racket.get(key) for key in (
                'model_path', 'acceptance_path', 'runtime_acceptance_path',
            ))
        stamps = []
        for name in filter(None, inputs):
            path = self.workspace / name
            entries = (sorted(p for p in path.rglob('*') if p.is_file() and p.name != '.DS_Store')
                       if path.is_dir() else (path,))
            for entry in entries:
                try:
                    if entry.name == 'Manifest.json' and path.suffix == '.mlpackage':
                        # Core ML can rewrite the manifest as it opens a package.
                        stamps.append((entry, hashlib.sha256(entry.read_bytes()).digest()))
                    else:
                        stamps.append(self._file_stamp(entry))
                except FileNotFoundError:
                    stamps.append((entry, None))
        return settings, source_stamp, config, stamps

    def _start_or_prepare(self, payload: Dict[str, Any], *, prepare: bool) -> Dict[str, Any]:
        if prepare and payload.get('stream_id') != LOCAL_VIDEO_ID:
            with self._lock:
                self._cancel_preparation()
                return {'preparation': None}
        settings = ControlSettings.from_payload(payload)
        stream = self._stream_from_payload(payload)
        historical = stream.get("historical_profile")
        if historical and not settings.roi_enabled:
            raise ValueError("使用历史标定时请启用 ROI")
        if settings.stream_id == LOCAL_VIDEO_ID and not settings.mapped_stream_id:
            settings = replace(settings, roi_enabled=False, algo2_dual_view=False)
        with self._lock:
            self._refresh_process_state()
            if self._state in {"running", "stopping"}:
                if prepare:
                    return {'preparation': None}
                raise RuntimeError("分析进程已在运行")
            output_dir = self._safe_output_directory(settings.output_dir)
            source = self._authenticated_source(stream, payload)
            pending = self._preparation
            source_stamp = (self._file_stamp(Path(source))
                            if settings.stream_id == LOCAL_VIDEO_ID and (prepare or pending) else None)
            config = yaml.safe_load(
                self.config_path.read_text(encoding="utf-8")
            ) or {}
            config["video_input_path"] = source
            effective_pose_model = self._resolve_pose_model_path(settings.pose_model, config)
            if settings.pose_model != "configured":
                config["yolo_pose_model_path"] = effective_pose_model
            from racket_model_profiles import apply_model_profile
            apply_model_profile(config, settings.racket_model_profile, settings.racket_pose_mode, self.workspace)
            config["video_output_path"] = str(
                output_dir / f"{settings.session_name}_live.mp4"
            )
            roi = config.setdefault("roi_settings", {})
            roi["enabled"] = settings.roi_enabled
            roi["auto_load_config"] = True
            roi["roi_config_path"] = str(self.roi_config_path)
            if historical:
                # Include all geometry in the preparation signature before writing the private YAML.
                roi["history_key"] = payload["history_key"]
            roi["crop_margin"] = settings.crop_margin
            target_id = (
                settings.mapped_stream_id
                if settings.stream_id == LOCAL_VIDEO_ID
                else (
                    settings.stream_id
                    if settings.stream_id not in (LOCAL_VIDEO_ID, CUSTOM_STREAM_ID)
                    else ""
                )
            )
            if target_id:
                roi["target_stream_id"] = target_id
                config["target_stream_id"] = target_id
            from ground_calibration_store import GroundCalibrationStore, source_binding
            from ground_camera_profiles import GroundCameraProfiles
            ground_stream_id = target_id or stream['stream_id']
            store = GroundCalibrationStore(self.workspace)
            resolved = {'calibration': None, 'application': None}
            ground_binding = None
            if store.directory.exists() or GroundCameraProfiles(self.workspace).directory.exists():
                binding_key = (source_stamp, ground_stream_id)
                if source_stamp and pending and pending.ground_binding and pending.ground_binding[0] == binding_key:
                    binding = pending.ground_binding[1]
                else:
                    binding = source_binding(source, ground_stream_id)
                if source_stamp:
                    ground_binding = binding_key, binding
                resolved = self._resolve_ground_calibration(binding, historical=bool(historical))
            config['ground_reference'] = ({**resolved,
                                         'context_stream_id': ground_stream_id}
                                        if resolved['calibration'] is not None else {})
            visualization = roi.setdefault("visualization", {})
            visualization["show_roi_boundary"] = settings.show_roi_boundary
            visualization["show_roi_fill"] = settings.show_roi_fill
            visualization["show_roi_points"] = settings.show_roi_points
            signature = self._preparation_signature(settings, source_stamp, config) if source_stamp else None
            if source_stamp and self._file_stamp(Path(source)) != source_stamp:
                self._cancel_preparation()
                raise ValueError("本地视频在启动校验期间发生变化，请重新启动")
            if pending and pending.signature == signature and pending.process.poll() is None:
                if prepare:
                    return self._preparation_status()
                try:
                    pending.process.stdin.write('start\n')
                    pending.process.stdin.flush()
                except (OSError, ValueError):
                    self._cancel_preparation()
                else:
                    self._preparation = None
                    with suppress(OSError):
                        pending.process.stdin.close()
                    return self._activate_launch(pending, payload)
            self._cancel_preparation()
            if prepare and self._canceling_preparation and self._canceling_preparation.poll() is None:
                return {'preparation': 'canceling'}
            runtime_directory = Path(tempfile.mkdtemp(prefix="tennis-control-"))
            runtime_config = runtime_directory / "runtime_config.yaml"
            try:
                launch = self._spawn_analysis(settings, stream, config, runtime_config, output_dir,
                                              effective_pose_model, signature if prepare else None)
            except BaseException:
                shutil.rmtree(runtime_directory, ignore_errors=True)
                raise
            if prepare:
                launch.ground_binding = ground_binding
                self._preparation = launch
                self._start_log_reader(launch)
                return self._preparation_status()
            status = self._activate_launch(launch, payload)
            self._start_log_reader(launch)
            return status

    def _spawn_analysis(self, settings, stream, config, runtime_config, output_dir,
                        effective_pose_model, signature):
        if stream.get("historical_profile"):
            snapshot = runtime_config.with_name("historical_roi.yaml")
            profile = dict(stream["historical_profile"])
            profile["roi_points"] = profile.pop("points")
            profile["roi_enabled"] = profile.pop("enabled")
            profile["stream_label"] = profile.pop("label")
            snapshot.write_text(yaml.safe_dump({"streams": [profile]}, allow_unicode=True), encoding="utf-8")
            # Never mutate the prepared launch's signature with a random temporary path.
            config = dict(config, roi_settings=dict(config["roi_settings"], roi_config_path=str(snapshot)))
        runtime_config.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8",
        )
        os.chmod(runtime_config, 0o600)
        command, artifacts = self._build_command(
            settings, runtime_config, output_dir, effective_pose_model=effective_pose_model,
        )
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment.pop("TENNIS_PREPARE_START", None)
        environment.pop(_RESIDENT_SOCKET_ENV, None)
        host = self._resident_model_host
        socket = host.socket_path() if host is not None else None
        if socket is not None:
            environment[_RESIDENT_SOCKET_ENV] = str(socket)
        if signature is not None:
            environment["TENNIS_PREPARE_START"] = "1"
        model_config = config.get('racket_pose') or {}
        model = {
            'profile': settings.racket_model_profile, 'mode': settings.racket_pose_mode,
            'path': model_config.get('model_path'), 'imgsz': model_config.get('imgsz', 960),
            'compute_units': model_config.get('compute_units', 'ANE'),
        }
        logs = deque([
            f"[control] 启动 {stream['label']} · {stream.get('public_source') or stream['source']}",
            f"[control] 球拍模型: {model['path']} | {model['imgsz']}x{model['imgsz']} | "
            f"{model['compute_units']} | {model['mode']}",
        ], maxlen=300)
        process = subprocess.Popen(
            command, cwd=str(self.workspace), env=environment,
            stdin=subprocess.PIPE if signature is not None else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, start_new_session=True,
        )
        return AnalysisLaunch(process, runtime_config.parent, command, artifacts, model, logs, signature)

    def _activate_launch(self, launch, payload):
        launch.review_on_completion = payload.get('astra_review') is True
        launch.activated = True
        self._process = launch.process
        self._active_racket_model = launch.model
        self._logs = launch.logs
        self._state = "running"
        self._started_at = time.time()
        self._stopped_at = None
        self._returncode = None
        self._public_command = [
            sanitize_stream_source(item) if "://" in item else item for item in launch.command
        ]
        self._artifacts.clear()
        self._artifacts.update(launch.artifacts)
        req_player_id = str(payload.get("player_id") or "").strip()
        warning = None
        if req_player_id and launch.artifacts.get("session_id"):
            try:
                (self.workspace / launch.artifacts["session_dir"]).mkdir(parents=True, exist_ok=True)
                self._session_store.assign_session_player(
                    {"session_id": launch.artifacts["session_id"], "player_id": req_player_id}
                )
            except Exception:
                warning = "分析已启动，但学员绑定失败。请在历史管理中核对归属。"
                self._logs.append(warning)
        self._notify_change()
        status = self.status()
        return dict(status, player_warning=warning) if warning else status

    def _start_log_reader(self, launch):
        threading.Thread(
            target=self._read_output, args=(launch,), daemon=True, name="tennis-control-log-reader",
        ).start()
        if launch.signature is not None:
            threading.Thread(
                target=self._watch_preparation_exit, args=(launch,),
                daemon=True, name="tennis-preparation-watcher",
            ).start()

    def _watch_preparation_exit(self, launch):
        process = launch.process
        process.wait()
        with self._lock:
            if not launch.activated:
                # A native model child can keep the log pipe open after the
                # preflight exits. The watcher is independent of that pipe.
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGTERM)

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._cancel_preparation()
            self._refresh_process_state()
            if (
                self._process is None
                or self._process.poll() is not None
            ):
                self._state = "stopped"
                self._notify_change()
                return self.status()
            self._state = "stopping"
            self._logs.append("[control] 正在发送安全停止信号…")
            self._notify_change()
            try:
                os.killpg(self._process.pid, signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                self._process.send_signal(signal.SIGINT)
            return self.status()

    def shutdown(self) -> None:
        try:
            self.stop_server()
            self.stop()
            for process in (self._process, self._canceling_preparation):
                self._wait_for_shutdown(process)
        finally:
            host = self._resident_model_host
            if host is not None:
                host.close()

    @staticmethod
    def _wait_for_shutdown(process) -> None:
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

    def artifact_path(self, request_path: str) -> Path:
        return self._session_store.artifact_path(request_path)

    def live_preview_path(self) -> Optional[Path]:
        return self._session_store.live_preview_path()

    def live_3d_snapshot(self, after=None):
        """Serve only the active run. Never seek a previous session for preview."""
        from pipeline.live_3d import MAX_AGE_MS, SCHEMA
        with self._lock:
            self._refresh_process_state()
            sid = self._artifacts.get("session_id")
            value = self._artifacts.get("live_3d_path")
            if self._state != "running" or not sid or not value:
                return {"state": "inactive"}
        try:
            path = self.artifact_path(value)
            # Bounded long poll in this HTTP request only. No controller lock
            # or analysis queue is held while waiting for a replacement.
            deadline = time.monotonic() + .080
            while True:
                with path.open("rb") as stream:
                    packet = json.loads(stream.read(32768))
                if (after is None or str(packet.get("frame_id")) != after
                        or time.monotonic() >= deadline or self._server_stop_event.wait(.008)):
                    break
            if (packet.get("schema") != SCHEMA or packet.get("session_id") != sid
                    or type(packet.get("captured_at_ms")) is not int
                    or type(packet.get("frame_id")) is not int or packet["frame_id"] < 0):
                raise ValueError("Preview binding mismatch")
            age = time.time_ns() // 1_000_000 - packet["captured_at_ms"]
            if not 0 <= age <= MAX_AGE_MS:
                return {"state": "stale", "session_id": sid}
        except FileNotFoundError:
            return {"state": "waiting", "session_id": sid}
        except (AttributeError, ValueError, TypeError, OSError):
            return {"state": "unavailable", "session_id": sid}
        with self._lock:
            if self._state != "running" or self._artifacts.get("session_id") != sid:
                return {"state": "inactive"}
        return dict(packet, state="live", age_ms=age, max_age_ms=MAX_AGE_MS)

    def manual_review_paths(self, report_path: Optional[str] = None) -> Dict[str, Path]:
        return self._session_store.manual_review_paths(report_path)

    def manual_review_state(self, report_path: Optional[str] = None) -> Dict[str, Any]:
        return self._session_store.manual_review_state(report_path)

    def session_events(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        return self._session_store.session_events(session_id)

    def session_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        return self._session_store.session_summary(session_id)

    def list_sessions(self) -> List[Dict[str, Any]]:
        rows = self._session_store.list_sessions()
        counts = self._session_store.ledger.recording_counts(rows)
        avatars = self.training_history.avatars()
        return [dict(s, growth_recordings=counts.get(s["player_id"], 0),
                     avatar=avatars.get(s["player_id"])) for s in rows]

    def player_growth(self, player_id, session_id=None):
        data = self._session_store.growth(player_id, session_id)
        if not session_id:
            data["avatar"] = self.training_history.avatars().get(player_id)
        return data

    def list_players(self) -> List[Dict[str, Any]]:
        avatars = self.training_history.avatars()
        return [dict(player, avatar=avatars.get(player["player_id"]))
                for player in self._session_store.list_players()]

    def create_or_update_player(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._session_store.create_or_update_player(payload)

    def assign_session_player(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._session_store.assign_session_player(payload)

    def assign_sessions_player_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._session_store.assign_sessions_player_batch(payload)

    def compare_player_sessions(
        self,
        player_id: Optional[str] = None,
        stroke_type: Optional[str] = None,
        *,
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        return self._session_store.compare_player_sessions(player_id, stroke_type, days=days, dedup=dedup)

    def get_player_global_profile(
        self,
        player_id: Optional[str] = None,
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        return self._session_store.get_player_global_profile(player_id, days, dedup=dedup)

    @property
    def training_history(self):
        return self._session_store.history

    def reindex_training_history(self):
        with self._lock:
            active_id = (
                self._artifacts.get("session_id")
                if self._process is not None and self._process.poll() is None
                else None
            )
        return self.training_history.reindex(active_id)

    def delete_training_history_record(self, session_id, snapshot_version=None):
        with self._lock:
            if session_id in self._active_history_ids():
                raise ValueError("正在分析或准备的训练无法删除")
            return self.training_history.delete_record(session_id, snapshot_version)

    def restore_archived_training(self, session_id):
        with self._lock:
            if session_id in self._active_history_ids():
                raise ValueError("正在分析或准备的训练无法恢复")
            self.training_history.catalogue.restore_archive(session_id)
        return {"session_id": session_id}

    def _active_history_ids(self):
        ids = set()
        if self._process is not None and self._process.poll() is None:
            ids.add(self._artifacts.get("session_id"))
        if self._preparation is not None:
            ids.add(self._preparation.artifacts.get("session_id"))
        return ids

    def purge_missing_training_history(self, payload):
        with self._lock:
            return self.training_history.purge_missing(payload, self._active_history_ids())

    def list_duplicate_sessions(self, player_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock, self.review_center.lock:
            return self._session_store.list_duplicate_sessions(player_id=player_id, busy=self._busy_review_ids())

    def _busy_review_ids(self):
        return self._active_history_ids() | {sid for sid, job in self.review_center.jobs.items()
                                             if job["status"] in ("queued", "running")}

    def get_swing_trajectory(self, session_id: str, event_id: int) -> Dict[str, Any]:
        return self._session_store.get_swing_trajectory(session_id=session_id, event_id=event_id)

    def get_player_trajectory_summary(
        self,
        player_id: Optional[str] = None,
        stroke_side: str = "forehand",
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        return self._session_store.get_player_trajectory_summary(
            player_id=player_id,
            stroke_side=stroke_side,
            days=days,
            dedup=dedup,
        )

    def cleanup_duplicate_sessions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_ids = payload.get("session_ids")
        if not isinstance(session_ids, list):
            raise ValueError("session_ids 必须是列表")
        mode = str(payload.get("mode") or "archive").strip().lower()
        with self._lock, self.review_center.lock:
            return self._session_store.cleanup_duplicate_sessions(
                session_ids=session_ids, mode=mode, player_id=payload.get("player_id"),
                preview_id=payload.get("preview_id"), busy=self._busy_review_ids())

    generate_player_global_review = player_review.generate_player_global_review

    def list_coach_reviews(
        self,
        player_id: Optional[str] = None,
        stroke_side: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        return self._session_store.list_coach_reviews(
            player_id=player_id or "default",
            stroke_side=stroke_side,
            limit=limit,
        )

    def evaluate_manual_review(
        self,
        payload: Dict[str, Any],
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = process_manual_review(
            self.manual_review_paths(report_path),
            payload,
        )
        self.list_sessions()
        return result

    def auto_calibrate_manual_review(
        self,
        payload: Dict[str, Any],
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        from manual_review_workflow import auto_calibrate_manual_review as _auto_calibrate
        return _auto_calibrate(
            self.manual_review_paths(report_path),
            payload,
            config_path=self.config_path,
        )

    def _stream(self, stream_id: str) -> Dict[str, Any]:
        selected = next(
            (
                stream
                for stream in self.streams
                if stream["stream_id"] == stream_id
            ),
            None,
        )
        if selected is None:
            raise ValueError(f"未知球场: {stream_id}")
        return selected

    def upload_video(self, body, length: int, suffix: str) -> Dict[str, Any]:
        """Stream a bounded upload to private storage; expose only opaque IDs."""
        if not 0 < length <= MAX_VIDEO_BYTES:
            raise ValueError("视频大小必须在 0 到 2 GB 之间")
        suffix = suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise ValueError("不支持的视频格式")
        directory = self.workspace / "data" / "control_uploads"
        directory.mkdir(parents=True, exist_ok=True)
        video_id = secrets.token_hex(16) + suffix
        target = directory / video_id
        try:
            with target.open("xb") as output:
                target.chmod(0o600)
                remaining = length
                while remaining:
                    chunk = body.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("视频上传未完成，请重新选择文件")
                    output.write(chunk)
                    remaining -= len(chunk)
            capture = cv2.VideoCapture(str(target))
            try:
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise ValueError("无法解码视频，请选择可播放的视频文件")
            finally:
                capture.release()
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return {"video_id": video_id, "size": length}

    def mirror_open(self, payload):
        return mirror_context.open_context(self, payload, capture_calibration_frame)

    def mirror_info(self, context_id):
        return mirror_context.resolve(self, context_id)[1]

    def mirror_frame(self, index, context_id):
        editor, _ = mirror_context.resolve(self, context_id)
        if not 0 <= index < editor.total_frames:
            raise ValueError("标定帧超出视频范围")
        return editor.get_frame_jpeg(index)

    def mirror_save_config(self, payload):
        return mirror_context.save(self, payload)

    def mirror_preview_backview(self, payload):
        editor, _ = mirror_context.resolve(self, payload.get("context_id"), payload.get("stream_id") or "")
        index = int(payload.get("frame_index", 0))
        if not 0 <= index < editor.total_frames:
            raise ValueError("标定帧超出视频范围")
        return editor.render_backview_preview(index, *mirror_context.geometry(payload),
                                              preview_mode=payload.get("mode", "back"))

    def roi_info(self, stream_id: Optional[str] = None) -> Dict[str, Any]:
        target_id = stream_id or (self.streams[0]["stream_id"] if self.streams else "")
        matched = next((s for s in self.streams if s["stream_id"] == target_id), None)
        if not matched:
            raise ValueError(f"未找到机位配置: {target_id}")
        return {
            "stream_id": matched["stream_id"],
            "roi_revision": mirror_context.profile_revision(matched),
            "label": matched["label"],
            "points": list(matched.get("points") or []),
            "frame_size": list(matched.get("frame_size") or [2560, 1440]),
            "mirror_view": dict(matched.get("mirror_view") or {}),
            "mirror_exclusion": True,
            "exclusion_polygons": list(matched.get("exclusion_polygons") or []),
        }

    def save_roi_boundary(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            return self._save_roi_boundary(payload)

    def _save_roi_boundary(self, payload):
        stream_id = str(payload.get("stream_id") or "").strip()
        if payload.get("roi_revision"):
            current = next((s for s in load_stream_profiles(self.roi_config_path) if s["stream_id"] == stream_id), None)
            if not current or payload["roi_revision"] != mirror_context.profile_revision(current):
                raise ValueError("机位标定已更新，请刷新控制台并重新描点")
        points = payload.get("points") or payload.get("roi_points") or []
        if not stream_id:
            raise ValueError("缺少 stream_id")
        if not isinstance(points, (list, tuple)) or len(points) < 3:
            raise ValueError("ROI 边界至少需要 3 个顶点坐标")
        cleaned_points = []
        for p in points:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                raise ValueError(f"无效的顶点坐标: {p}")
            cleaned_points.append([int(round(float(p[0]))), int(round(float(p[1])))])
        if len(cleaned_points) == 4:
            cleaned_points = sort_points_tl_tr_br_bl(cleaned_points)

        if not self.roi_config_path.exists():
            raise ValueError("ROI 配置文件不存在")
        doc = yaml.safe_load(self.roi_config_path.read_text(encoding="utf-8")) or {}
        streams = doc.get("streams") or []
        matched = next((s for s in streams if s.get("stream_id") == stream_id), None)
        if not matched:
            raise ValueError(f"在配置文件中未找到机位: {stream_id}")

        matched["roi_points"] = cleaned_points
        matched["roi_description"] = f"{len(cleaned_points)}-point ROI: {cleaned_points}"
        matched["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")

        if "mirror_exclusion" in payload:
            mv = matched.setdefault("mirror_view", {})
            mv["exclusion_enabled"] = bool(payload["mirror_exclusion"])

        if "mirror_polygon" in payload and isinstance(payload["mirror_polygon"], list):
            mv = matched.setdefault("mirror_view", {})
            raw_mirror = payload["mirror_polygon"]
            fw, fh = matched.get("frame_size") or [2560, 1440]
            norm_mirror = []
            for p in raw_mirror:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    nx = float(p[0]) / fw if float(p[0]) > 1.0 else float(p[0])
                    ny = float(p[1]) / fh if float(p[1]) > 1.0 else float(p[1])
                    norm_mirror.append([round(max(0.0, min(1.0, nx)), 4), round(max(0.0, min(1.0, ny)), 4)])
            if len(norm_mirror) >= 3:
                if len(norm_mirror) == 4:
                    norm_mirror = sort_points_tl_tr_br_bl(norm_mirror)
                mv["polygon"] = norm_mirror
                xs = [p[0] for p in norm_mirror]
                ys = [p[1] for p in norm_mirror]
                mv["reflection_roi"] = [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]
                mv["enabled"] = True
        if "exclusion_polygons" in payload and isinstance(payload["exclusion_polygons"], list):
            matched["exclusion_polygons"] = payload["exclusion_polygons"]

        self.roi_config_path.write_text(
            yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        self.streams = load_stream_profiles(self.roi_config_path)
        return {
            "success": True,
            "stream_id": stream_id,
            "points": cleaned_points,
            "mirror_view": dict(matched.get("mirror_view") or {}),
            "message": "ROI 边界与镜面排除配置已成功保存",
            "roi_revision": mirror_context.profile_revision(self._stream(stream_id)),
        }

    def _stream_from_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        stream_id = str(payload.get("stream_id") or "").strip()
        if stream_id == LOCAL_VIDEO_ID:
            video_id = str(payload.get("video_id") or "")
            if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|mkv|avi|webm|m4v)", video_id):
                raise ValueError("请先选择并上传本地视频")
            directory = (self.workspace / "data" / "control_uploads").resolve()
            source = (directory / video_id).resolve()
            if source.parent != directory or not source.is_file():
                raise ValueError("本地视频不存在，请重新上传")

            mapped_id = str(payload.get("mapped_stream_id") or "").strip()
            matched = next((s for s in self.streams if s["stream_id"] == mapped_id), None) if mapped_id else None
            if payload.get("history_key"):
                from control_panel.video_context import resolve_history
                matched = resolve_history(self._session_store, self.streams, source,
                                          payload["history_key"], mapped_id)
            if mapped_id and not matched:
                raise ValueError("未找到所选机位，请重新选择")
            if matched:
                return {
                    **({"historical_profile": matched} if payload.get("history_key") else {}),
                    "stream_id": LOCAL_VIDEO_ID,
                    "mapped_stream_id": mapped_id,
                    "label": f"本地视频 ({matched['label']})",
                    "source": str(source),
                    "public_source": video_id,
                    "roi_enabled": bool(matched.get("roi_enabled", True)),
                    "points": list(matched.get("points") or []),
                    "frame_size": list(matched.get("frame_size") or [0, 0]),
                    "mirror_view": dict(matched.get("mirror_view") or {}),
                    "exclusion_polygons": matched.get("exclusion_polygons") or [],
                    "default": False,
                }
            return {
                "stream_id": LOCAL_VIDEO_ID,
                "mapped_stream_id": "",
                "label": "本地视频",
                "source": str(source),
                "public_source": video_id,
                "roi_enabled": False,
                "points": [],
                "frame_size": [0, 0],
                "mirror_view": {},
                "default": False,
            }
        if stream_id != CUSTOM_STREAM_ID:
            return self._stream(stream_id)

        source = validate_custom_stream_source(
            str(payload.get("custom_stream_source") or "")
        )
        public_source = sanitize_stream_source(source)
        matched = next(
            (
                stream
                for stream in self.streams
                if stream["source"] == public_source
            ),
            None,
        )
        return {
            "stream_id": CUSTOM_STREAM_ID,
            "credentials_stream_id": (matched or {}).get("stream_id", CUSTOM_STREAM_ID),
            "label": "自定义码流",
            "source": source,
            "public_source": public_source,
            "roi_enabled": bool((matched or {}).get("roi_enabled", False)),
            "points": list((matched or {}).get("points") or []),
            "frame_size": list((matched or {}).get("frame_size") or [0, 0]),
            "default": False,
        }

    @staticmethod
    def _camera_variable_names(stream_id: str):
        key = re.sub(r"[^A-Za-z0-9_]", "_", stream_id).upper()
        return f"TENNIS_CAMERA_{key}_USERNAME", f"TENNIS_CAMERA_{key}_PASSWORD"

    def _saved_credentials(self, stream_id: str):
        username_key, password_key = self._camera_variable_names(stream_id)
        username = os.environ.get(username_key, "")
        if username:
            # Credentials are a pair: never combine one camera's user with a default password.
            return username, os.environ.get(password_key, "")
        return os.environ.get(self.username_env, ""), os.environ.get(self.password_env, "")

    def _authenticated_source(
        self,
        stream: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> str:
        username = str(payload.get("username") or "").strip()
        password = str(payload.get("password") or "")
        if not username:
            username, password = self._saved_credentials(
                stream.get("credentials_stream_id") or stream.get("stream_id", "")
            )
        return inject_rtsp_credentials(
            stream["source"],
            username,
            password,
        )

    def _safe_output_directory(self, value: str) -> Path:
        requested = Path(value).expanduser()
        candidate = (
            requested.resolve()
            if requested.is_absolute()
            else (self.workspace / requested).resolve()
        )
        if candidate != self.workspace and self.workspace not in candidate.parents:
            raise ValueError("输出目录必须位于项目工作区内")
        return candidate

    _build_command = command_builder.build_command

    _draw_roi_preview = roi_preview.draw_roi_preview

    def _read_output(self, launch: AnalysisLaunch) -> None:
        process = launch.process
        stream = process.stdout
        try:
            if stream is not None:
                for line in stream:
                    if not (message := line.rstrip()):
                        continue
                    with self._lock:
                        if launch.signature is not None and message == "TENNIS_START_READY":
                            launch.ready = True
                        else:
                            launch.logs.append(message)
                    self._notify_change()
            returncode = process.wait()
            with self._lock:
                if self._preparation is launch:
                    self._preparation = None
                if self._canceling_preparation is process:
                    self._canceling_preparation = None
                if launch.activated and self._process is process:
                    self._returncode = int(returncode)
                    self._stopped_at = time.time()
                    self._state = "stopped" if returncode == 0 else "failed"
                    launch.logs.append(f"[control] 进程结束，返回码 {returncode}")
            self._notify_change()
            if launch.activated and returncode == 0:
                try:
                    self.list_sessions()
                except Exception:
                    launch.logs.append("[control] 成长记录将在下次读取时重试同步")
            if launch.review_on_completion and returncode == 0:
                try:
                    self.review_center.start(launch.artifacts['session_id'])
                except (ValueError, RuntimeError, OSError) as exc:
                    launch.logs.append(f"[control] Astra 未启动：{exc}")
        finally:
            if stream is not None:
                stream.close()
            if process.stdin is not None:
                with suppress(OSError):
                    process.stdin.close()
            shutil.rmtree(launch.runtime_directory, ignore_errors=True)

    def _refresh_process_state(self) -> None:
        if self._process is None:
            return
        returncode = self._process.poll()
        if returncode is None:
            return
        old_state = self._state
        self._returncode = int(returncode)
        if self._state in {"running", "stopping"}:
            self._state = "stopped" if returncode == 0 else "failed"
            self._stopped_at = time.time()
            if self._state != old_state:
                self._notify_change()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="启动本地 ROI 与 Swing 分析控制面板",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--config",
        default="configs/yolo26_tennis_config.yaml",
    )
    parser.add_argument(
        "--roi-config",
        default="configs/roi_config.yaml",
    )
    parser.add_argument(
        "--frontend",
        default="local_control_panel.html",
    )
    parser.add_argument(
        "--username-env",
        default="TENNIS_RTSP_USERNAME",
    )
    parser.add_argument(
        "--password-env",
        default="TENNIS_RTSP_PASSWORD",
    )
    parser.add_argument("--open", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("控制面板仅允许绑定本机回环地址")
    workspace = Path(__file__).resolve().parent
    config_path = (workspace / args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    deepseek_config = (config.get("realtime_swing") or {}).get("deepseek") or {}
    deepseek_api_key_env = str(
        deepseek_config.get("api_key_env") or "DEEPSEEK_API_KEY"
    )
    load_local_environment_variable(
        workspace / ".env.local",
        deepseek_api_key_env,
    )
    controller = LocalPipelineController(
        workspace=workspace,
        config_path=config_path,
        roi_config_path=workspace / args.roi_config,
        frontend_path=workspace / args.frontend,
        username_env=args.username_env,
        password_env=args.password_env,
    )
    try:
        with ThreadingHTTPServer(
            (args.host, int(args.port)), create_handler(controller), bind_and_activate=False,
        ) as server:
            server.server_bind()
            controller.start_resident_models(config)
            server.server_activate()
            url = f"http://{args.host}:{server.server_port}/"
            print(f"🎛️ 本地控制面板: {url}", flush=True)
            print(f"🔐 摄像头凭据环境变量: {args.username_env} / {args.password_env}")
            print(
                f"🧠 DeepSeek密钥环境变量: {deepseek_api_key_env} | "
                f"{'已配置' if os.environ.get(deepseek_api_key_env) else '未配置'}"
            )
            if args.open:
                threading.Timer(0.4, lambda: webbrowser.open(url)).start()
            server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n🛑 正在关闭本地控制面板…")
    finally:
        controller.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
