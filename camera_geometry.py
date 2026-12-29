"""Versioned camera geometry recorded from the inputs actually used by analysis."""

from __future__ import annotations

import hashlib
import json
import math
import re


SCHEMA = "tennis.applied-camera-geometry.v1"
SAFE_STREAM_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")
ROI_SETTINGS_DEFAULTS = {
    "enabled": False,
    "auto_load_config": True,
    "crop_margin": 12,
    "preserve_upper_airspace": True,
    "filter_balls_outside_roi": True,
}


def geometry_stream_id(value):
    return value if isinstance(value, str) and SAFE_STREAM_ID.fullmatch(value) else ""


def geometry_sha256(geometry):
    payload = json.dumps(
        geometry, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _coordinates(values):
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("camera geometry coordinates and sizes must be finite numbers")
    return list(values)


def _ground_geometry(reference):
    if reference is None:
        return None
    calibration = reference.calibration
    geometry = {key: calibration[key] for key in (
        "schema", "policy_version", "image_size", "width_m", "length_m",
        "dimensions_measured", "camera_geometry_confirmed", "correspondence_confirmed",
    )}
    geometry["unavailable_reasons"] = list(reference.reasons)
    geometry["views"] = {
        name: {"corner_ids": view["corner_ids"], "points_px": view["points"]}
        for name, view in calibration["views"].items()
    }
    return geometry


def applied_camera_geometry(roi_profile, config, dual_view_manager=None, ground_reference=None, *,
                            target_stream_id=None):
    """Capture source-pixel polygons, resolved dual view and ground geometry for replay."""
    roi_settings = config.get("roi_settings") or {}
    mirror_exclusion = []
    if roi_profile.enabled and roi_profile.has_mirror_view:
        mirror_exclusion = roi_profile.get_mirror_polygon_pixels()
    stream_id = geometry_stream_id(roi_profile.stream_id)
    has_identity = roi_profile.match_method in ("stream_id", "source") and (
        not target_stream_id or stream_id == target_stream_id
    )
    status = "resolved" if roi_profile.matched and stream_id and has_identity else "unresolved"
    if not roi_settings.get("enabled", False) or not roi_settings.get("auto_load_config", True):
        status = "disabled"

    geometry = {
        "schema": SCHEMA,
        "status": status,
        "stream_id": stream_id,
        "frame_size": list(roi_profile.frame_size),
        "roi": {
            "enabled": roi_profile.enabled,
            "configured_frame_size": list(roi_profile.configured_frame_size),
            "points_px": [list(point) for point in roi_profile.points],
            "mirror_exclusion_px": [list(point) for point in mirror_exclusion],
            "exclusion_polygons_px": [
                [list(point) for point in polygon] for polygon in roi_profile.exclusion_polygons
            ],
            "crop_margin_px": int(roi_settings.get("crop_margin", 12)),
            "preserve_upper_airspace": bool(roi_settings.get("preserve_upper_airspace", True)),
            "filter_balls_outside_roi": bool(roi_settings.get("filter_balls_outside_roi", True)),
        },
        "dual_view": None,
        "ground_reference": _ground_geometry(ground_reference),
    }
    if dual_view_manager is not None:
        manager = dual_view_manager
        geometry["dual_view"] = {
            "front_view": {
                "default_roi": _coordinates(manager.front_default_roi_norm),
                "bbox_padding": manager.front_bbox_padding,
                "target_size": _coordinates(manager.front_target_size),
            },
            "mirror_view": {
                "reflection_roi": _coordinates(manager.mirror_reflection_roi_norm),
                "polygon": manager.mirror_polygon_norm.tolist(),
                "mask_polygon": (
                    manager.mirror_mask_polygon_norm.tolist()
                    if manager.mirror_mask_polygon_norm is not None else []
                ),
                "padding": manager.mirror_padding,
                "horizontal_flip": manager.mirror_flip,
                "target_size": _coordinates(manager.mirror_target_size),
            },
        }
    if status == "resolved" and config.get("swing_camera_profiles"):
        from swing_camera import configured_profile
        profile = configured_profile(config, stream_id, geometry["frame_size"])
        if profile is not None:
            geometry["swing_camera"] = profile
            from player_depth import wall_depth
            wall = wall_depth(config, stream_id)
            if wall is not None:
                geometry["mirror_wall_depth_m"] = wall
    return {**geometry, "sha256": geometry_sha256(geometry)}
