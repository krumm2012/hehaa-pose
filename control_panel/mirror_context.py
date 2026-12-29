"""Pin a calibration tab to one original or a single camera frame and one ROI revision."""
from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibrate_mirror import MirrorCalibrationServer
from control_panel.settings import CUSTOM_STREAM_ID, LOCAL_VIDEO_ID, load_stream_profiles


def profile_revision(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def revision(panel):
    return hashlib.sha256(panel.roi_config_path.read_bytes()).hexdigest()


def open_context(panel, payload, capture):
    if not payload.get("stream_id") or payload["stream_id"] == CUSTOM_STREAM_ID:
        raise ValueError("请先选择已配置的球场机位或绑定机位的本地视频")
    version = revision(panel)
    stream = panel._stream_from_payload(payload)
    local = stream["stream_id"] == LOCAL_VIDEO_ID
    camera = stream.get("mapped_stream_id") if local else stream["stream_id"]
    if not camera:
        raise ValueError("请先为本地视频选择匹配的球场机位")
    profile = next((s for s in load_stream_profiles(panel.roi_config_path) if s["stream_id"] == camera), None)
    if not profile or profile != panel._stream(camera):
        raise ValueError("机位配置已变化，请刷新控制台后重新选择")
    from mirror_depth_visualization import preview_camera
    analysis_config = yaml.safe_load(panel.config_path.read_text(encoding="utf-8")) or {}
    path = stamp = snapshot = None
    if local:
        path = Path(stream["source"])
        stamp = panel._file_stamp(path)
        digest = panel._session_store._file_sha256(str(path))
        if not digest:
            raise ValueError("无法核对视频摘要，请重新上传")
    else:
        try:
            snapshot = capture(panel._authenticated_source(stream, payload), analysis_config, warmup_frames=3)
            digest = hashlib.sha256(snapshot.tobytes()).hexdigest()
        except Exception:
            raise ValueError("当前机位取帧失败，请检查连接或登录信息") from None
    # Only the selected camera profile may be written. Never change the global fallback.
    editor = MirrorCalibrationServer(path, panel.roi_config_path, panel.workspace/"mirror_calibration.html",
                                     stream_id=camera, roi_config_path=panel.roi_config_path, snapshot=snapshot)
    if min(editor.width, editor.height, editor.total_frames) <= 0:
        raise ValueError("无法读取视频尺寸或帧数")
    historical = stream.get("historical_profile")
    config = dict((historical or profile).get("mirror_view") or {})
    config.update(stream_id=camera, available_streams=[dict(stream_id=camera, label=profile["label"])])
    key = secrets.token_hex(16)
    info = dict(context_id=key, video_path=path.name if local else "实时机位快照",
                source_sha256=digest, width=editor.width, height=editor.height,
                total_frames=editor.total_frames, fps=editor.fps, current_config=config,
                optics_camera=preview_camera({} if historical else analysis_config, camera,
                                             [editor.width, editor.height]),
                historical=bool(historical), revision=version)
    with panel._lock:
        if version != revision(panel) or (path and panel._file_stamp(path) != stamp):
            raise ValueError("图像或机位配置已更改，请重新打开标定")
        panel._mirror_contexts[key] = (editor, stamp, info)
        while len(panel._mirror_contexts) > 8:
            panel._mirror_contexts.pop(next(iter(panel._mirror_contexts)))
    return {"context_id":key}


def resolve(panel, key, camera=None):
    with panel._lock:
        context = panel._mirror_contexts.get(key) if isinstance(key, str) else None
        if not context:
            raise ValueError("标定页面已失效，请从控制台重新打开")
        editor, stamp, info = context
        if camera is not None and camera != editor.stream_id:
            raise ValueError("标定机位与预览不符，请重新打开")
        if info["revision"] != revision(panel):
            raise ValueError("机位配置已有更新，请从控制台重新打开标定")
        if stamp and (not editor.video_path.is_file() or panel._file_stamp(editor.video_path) != stamp):
            raise ValueError("原片已更改或移走，请重新选择")
        return editor, info


def geometry(payload):
    def points(name, optional=False):
        value = payload.get(name, [])
        if optional and value == []:
            return []
        if (not isinstance(value, list) or not 3 <= len(value) <= 128 or
                any(not isinstance(p, list) or len(p) != 2 or any(
                    type(v) not in (int, float) or not 0 <= v <= 1 for v in p) for p in value)):
            raise ValueError("请核对标定坐标")
        contour = np.float32(value)
        if cv2.contourArea(contour) < 1e-6 or (name == "polygon" and not cv2.isContourConvex(contour)):
            raise ValueError("请按边界顺序描点，镜面区域不能交叉或重叠")
        return value
    polygon = points("polygon")
    xs, ys = zip(*polygon)
    return [min(xs), min(ys), max(xs), max(ys)], polygon, points("mask_polygon", True)


def save(panel, payload):
    with panel._lock:
        editor, info = resolve(panel, payload.get("context_id"), payload.get("stream_id") or "")
        if info["historical"]:
            raise ValueError("历史标定仅供本次预览，请切换到当前机位配置后再编辑")
        result = editor.save_config(*geometry(payload), stream_id=editor.stream_id)
        panel.streams = load_stream_profiles(panel.roi_config_path)
        info["revision"] = revision(panel)
        info["current_config"].update({k:result[k] for k in ("reflection_roi","polygon","mask_polygon")})
        return dict(result, revision=info["revision"])
