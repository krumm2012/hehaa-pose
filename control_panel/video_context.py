"""Local upload suggestions. Only server-side, visible history can supply geometry."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def local_source(workspace, raw):
    """Never open an arbitrary manifest path or network stream as a reference."""
    directory = (workspace / "data/control_uploads").resolve()
    path = (directory / Path(str(raw or "")).name).resolve()
    if path.parent == directory and path.is_file() and path.suffix.lower() in {
        ".mp4", ".mov", ".avi", ".m4v", ".webm", ".mkv"
    }:
        return path


def _polygon(points, width=1, height=1):
    return (isinstance(points, list) and 3 <= len(points) <= 128 and
            all(isinstance(p, list) and len(p) == 2 and
                all(isinstance(n, (int, float)) and 0 <= n <= limit for n, limit in zip(p, (width, height)))
                for p in points) and cv2.contourArea(np.float32(points)) > 0)


def geometry(roi):
    if not roi.get("enabled") or not roi.get("matched") or not roi.get("stream_id"):
        return None
    w, h = roi["frame_size"]
    if not all(isinstance(v, int) and 0 < v <= 32768 for v in (w, h)):
        return None
    if len(roi["points"]) != 4 or not _polygon(roi["points"], w, h):
        return None
    mirror = roi.get("mirror_view") or {"enabled": False}
    front = roi.get("front_view") or {"enabled": False}
    exclusions = roi.get("exclusion_polygons") or []
    if any(not _polygon(p, w, h) for p in exclusions):
        return None
    for name in ("polygon", "mask_polygon"):
        if mirror.get(name) and not _polygon(mirror[name]):
            return None
    return {"stream_id": roi["stream_id"], "enabled": True, "frame_size": [w, h],
            "points": roi["points"], "mirror_view": mirror, "front_view": front,
            "exclusion_polygons": exclusions}


@lru_cache(maxsize=64)
def _features(path, stamp):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    image = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Suppress timestamp/watermark strips. Retain coordinates, not decoded frames.
    gray[:45] = 0
    gray[-50:] = 0
    keys, descriptors = cv2.SIFT_create(nfeatures=1200).detectAndCompute(gray, None)
    return w/h, np.float32([k.pt for k in keys]), descriptors


def features(path):
    try:
        stat = path.stat()
        return _features(path, (stat.st_size, stat.st_mtime_ns, stat.st_ino))
    except (OSError, cv2.error):
        return None


def aligned_points(upload, reference):
    """Require distributed stationary matches. Never warp a moved camera's mask."""
    if not upload or not reference or abs(upload[0]/reference[0]-1) > .01:
        return 0
    _, a, da = upload
    _, b, db = reference
    if min(len(a), len(b)) < 32:
        return 0
    pairs = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [m for m, n in pairs if m.distance < .73*n.distance]
    stable = {m.trainIdx for m in good if np.linalg.norm(a[m.trainIdx]-b[m.queryIdx]) <= 3}
    if len(stable) < max(32, .6*len(good)):
        return 0
    xy = a[list(stable)]
    if np.ptp(xy[:, 0]) < 320 or np.ptp(xy[:, 1]) < 135:
        return 0
    return len(stable)


def _profiles(store, sessions, streams, digest):
    names = {s["stream_id"]: s["label"] for s in streams}
    for row in sessions:
        directory = store._resolve_session_dir(row["session_id"])
        path = next(directory.glob("*_evidence_manifest.json"), None)
        if not path:
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("status") not in (None, "completed", "stopped"):
                continue
            capture = manifest["capture"]
            profile = geometry(capture["roi"])
            if not profile or profile["stream_id"] not in names:
                continue
            key = hashlib.sha256((digest + json.dumps(profile, sort_keys=True, allow_nan=False)).encode()).hexdigest()
            profile["label"] = names[profile["stream_id"]]
            source = capture.get("source") or (manifest.get("session") or {}).get("source")
            yield key, profile, row, local_source(store.workspace, source)
        except (KeyError, TypeError, ValueError, AttributeError, OSError, cv2.error):
            continue


def resolve_history(store, streams, source, key, camera):
    digest = store._file_sha256(str(source))
    if digest and camera:
        for token, profile, _, _ in _profiles(store, store.list_sessions(), streams, digest):
            if token == key and profile["stream_id"] == camera:
                return profile
    raise ValueError("历史标定已失效或与视频、机位不符，请重新匹配")


def _reference_key(key, digest):
    return hashlib.sha256((key + digest).encode()).hexdigest()


def reference_frame(store, streams, source, payload):
    """Revalidate the specific visible recording that supplied this suggestion."""
    digest = store._file_sha256(str(source))
    if not digest or not payload.get("reference_key"):
        raise ValueError("请先重新匹配历史标定")
    for key, profile, row, path in _profiles(store, store.list_sessions(), streams, digest):
        original = row.get("source_sha256")
        if (key != payload.get("history_key") or profile["stream_id"] != payload.get("mapped_stream_id")
                or not path or not original or original == digest
                or _reference_key(key, original) != payload["reference_key"]
                or store._file_sha256(str(path)) != original):
            continue
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            continue
        height, width = frame.shape[:2]
        if width > 1600:
            frame = cv2.resize(frame, (1600, round(height * 1600 / width)), interpolation=cv2.INTER_AREA)
        ok, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if ok:
            return image.tobytes()
    raise ValueError("历史原片已更改、不可读取或不再可见，请重新匹配")


def video_context(store, streams, source):
    digest = store._file_sha256(str(source))
    if not digest:
        raise ValueError("无法读取本地视频")
    sessions = store.list_sessions()
    owners = {s["player_id"] for s in sessions if s["source_sha256"] == digest and s["player_id"] != "default"}
    upload = features(source)
    options, seen = {}, set()
    for key, profile, row, path in _profiles(store, sessions, streams, digest):
        w, h = profile["frame_size"]
        if upload and abs(upload[0]/(w/h)-1) > .01:
            continue
        item = options.setdefault(key, {
            **profile, "key": key, "date": datetime.fromtimestamp(row["timestamp"]).strftime("%Y/%m/%d %H:%M"),
            "exact": False, "aligned": 0,
        })
        if row["source_sha256"] == digest:
            item["exact"] = True
        elif path and (key, path) not in seen and not item["aligned"]:
            seen.add((key, path))
            item["aligned"] = aligned_points(upload, features(path))
            if row.get("source_sha256") and (item["aligned"] or not item.get("reference_key")):
                item["reference_key"] = _reference_key(key, row["source_sha256"])
                item["reference_date"] = datetime.fromtimestamp(row["timestamp"]).strftime("%Y/%m/%d %H:%M")
    exact = [key for key, item in options.items() if item["exact"]]
    candidates = exact or [key for key, item in options.items() if item["aligned"]]
    return {"profiles": list(options.values()), "suggested": candidates[0] if len(candidates) == 1 else None,
            "ambiguous": len(candidates) > 1, "player_id": next(iter(owners)) if len(owners) == 1 else None,
            "owner_conflict": len(owners) > 1}
