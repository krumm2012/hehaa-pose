"""Freeze credential-free camera geometry and verify what the pipeline actually used."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera_geometry import ROI_SETTINGS_DEFAULTS, applied_camera_geometry, geometry_sha256, geometry_stream_id
from pipeline import effective_config as ec
from roi_stream_config import _candidate_profiles, resolve_roi_stream_profile


SCHEMA = "tennis.benchmark-camera-geometry.v1"
FRONT_KEYS = ("enabled", "default_roi", "bbox_padding", "target_size")
MIRROR_KEYS = ("enabled", "reflection_roi", "polygon", "padding", "horizontal_flip", "target_size",
               "mask_polygon", "exclusion_enabled")
FILES = {"roi": "roi.yaml", "dual_view": "dual_view.yaml"}


def _numeric_value(value):
    if isinstance(value, (list, tuple)):
        return [_numeric_value(item) for item in value]
    if type(value) in (bool, int) or (type(value) is float and math.isfinite(value)):
        return value
    raise ValueError("geometry must contain finite numeric values and boolean flags")


def _settings(document, keys):
    if not isinstance(document, dict):
        raise ValueError("geometry section must be a mapping")
    return {key: _numeric_value(document[key]) for key in keys if key in document}


def _view_geometry(document):
    return {
        key: _settings(document[key], keys)
        for key, keys in (("front_view", FRONT_KEYS), ("mirror_view", MIRROR_KEYS))
        if key in document
    }


def sanitize_roi(document, stream_ids):
    """Drop all source addresses, labels and notes. Benchmark inputs match explicit stream IDs."""
    profiles = {}
    for candidate in _candidate_profiles(document):
        stream_id = geometry_stream_id(candidate.get("stream_id") or candidate.get("id"))
        if stream_id not in stream_ids:
            continue
        if stream_id in profiles:
            raise ValueError(f"duplicate ROI geometry for {stream_id}")
        profiles[stream_id] = {
            "stream_id": stream_id,
            "enabled": bool(candidate.get("enabled", candidate.get("roi_enabled", False))),
            "frame_size": _numeric_value(candidate.get("frame_size") or candidate.get("resolution")),
            "roi_points": _numeric_value(candidate.get("roi_points") or candidate.get("points")),
            "exclusion_polygons": [
                _numeric_value(item.get("points") if isinstance(item, dict) else item)
                for item in (candidate.get("exclusion_polygons") or candidate.get("exclusion_zones") or [])
            ],
            **_view_geometry(candidate),
        }
    if set(profiles) != stream_ids:
        raise ValueError(f"ROI geometry missing for {sorted(stream_ids - set(profiles))}")
    return {"streams": [profiles[key] for key in sorted(profiles)]}


def _roi_settings(config):
    options = config.get("roi_settings") or {}
    return {
        "enabled": bool(options.get("enabled", False)),
        "auto_load_config": bool(options.get("auto_load_config", True)),
        "crop_margin": int(options.get("crop_margin", 12)),
        "preserve_upper_airspace": bool(options.get("preserve_upper_airspace", True)),
        "filter_balls_outside_roi": bool(options.get("filter_balls_outside_roi", True)),
    }


def load_pinned_geometry(manifest_path, manifest):
    """Validate immutable fixture bytes and exact stream coverage before running inference."""
    spec = manifest.get("geometry")
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValueError("benchmark manifest lacks versioned camera geometry")
    stream_ids = {video["stream_id"] for video in manifest["videos"]}
    if not stream_ids or any(not geometry_stream_id(stream_id) for stream_id in stream_ids):
        raise ValueError("benchmark manifest requires explicit camera stream IDs")
    settings = spec.get("roi_settings")
    if not isinstance(settings, dict) or set(settings) != set(ROI_SETTINGS_DEFAULTS) or any(
        type(value) is not type(ROI_SETTINGS_DEFAULTS[key]) for key, value in settings.items()
    ):
        raise ValueError("benchmark manifest has invalid camera ROI settings")

    fixtures = {}
    for key in FILES:
        entry = spec.get(key) or {}
        if not entry.get("path"):
            raise ValueError(f"benchmark manifest lacks pinned {key} geometry")
        path = manifest_path.parent / entry["path"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry.get("sha256"):
            raise ValueError(f"pinned {key} geometry SHA-256 differs from manifest")
        document = yaml.safe_load(payload)
        if not isinstance(document, dict):
            raise ValueError(f"pinned {key} geometry must be a mapping")
        sanitized = sanitize_roi(document, stream_ids) if key == "roi" else _view_geometry(document)
        if document != sanitized:
            raise ValueError(f"pinned {key} fixture contains fields outside camera geometry")
        fixtures[key] = payload
    return settings, fixtures


def _load_experiment_yaml(path, name):
    try:
        return ec.load_yaml(ROOT / Path(path).expanduser())
    except yaml.YAMLError:
        raise ValueError(f"invalid YAML in experiment {name} geometry") from None


def prepare_geometry(config, manifest_path, manifest, run_dir, experiment):
    settings, fixtures = load_pinned_geometry(manifest_path, manifest)
    if experiment and (config.get("ground_reference") or {}).get("calibration") is not None:
        raise ValueError("benchmark geometry needs a source-bound ground calibration for each video")
    config.pop("ground_reference", None)
    roi_settings = config.setdefault("roi_settings", {})
    dual_view = config.setdefault("algo2_dual_view", {})
    if experiment:
        settings = _roi_settings(config)
        stream_ids = {video["stream_id"] for video in manifest["videos"]}
        source_roi = _load_experiment_yaml(roi_settings.get("roi_config_path") or "configs/roi_config.yaml", "ROI")
        source_dual = _load_experiment_yaml(dual_view.get("config_path") or "configs/dual_view_config.yaml",
                                            "dual-view")
        fixtures = {
            "roi": yaml.safe_dump(sanitize_roi(source_roi, stream_ids), sort_keys=False).encode(),
            "dual_view": yaml.safe_dump(_view_geometry(source_dual), sort_keys=False).encode(),
        }
    directory = run_dir / "geometry"
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {"schema": SCHEMA, "mode": "experiment" if experiment else "pinned", "roi_settings": settings}
    for key, filename in FILES.items():
        path = directory / filename
        payload = fixtures[key]
        path.write_bytes(payload)
        inputs[key] = {"path": str(path.relative_to(run_dir)), "sha256": hashlib.sha256(payload).hexdigest()}
    roi_settings.update(settings, roi_config_path=str((directory / FILES["roi"]).resolve()))
    dual_view["config_path"] = str((directory / FILES["dual_view"]).resolve())
    return inputs


def expected_geometry(entry, config):
    from dual_view_manager import DualViewManager

    dimensions = (entry["width"], entry["height"])
    profile = resolve_roi_stream_profile(config, entry["path"], dimensions, entry["stream_id"])
    if not profile.enabled or not profile.matched or profile.stream_id != entry["stream_id"]:
        raise ValueError(f"no enabled ROI geometry for {entry['stream_id']}")
    manager = DualViewManager(config_path=config["algo2_dual_view"]["config_path"], stream_profile=profile)
    return applied_camera_geometry(profile, config, manager, target_stream_id=entry["stream_id"])


def read_applied_geometry(analysis):
    session = analysis.get("session") if isinstance(analysis, dict) else None
    geometry = session.get("camera_geometry") if isinstance(session, dict) else None
    if not isinstance(geometry, dict):
        raise ValueError("swing output lacks applied camera geometry")
    payload = {key: value for key, value in geometry.items() if key != "sha256"}
    if geometry.get("sha256") != geometry_sha256(payload):
        raise ValueError("swing output geometry SHA-256 does not match its coordinates")
    return geometry


def verify_run_geometry(run_dir, run):
    """Check the geometry fixture copies kept with a run."""
    inputs = run.get("geometry_inputs")
    if inputs is None:  # Historical run records predate geometry capture.
        return
    for key, filename in FILES.items():
        path = run_dir / "geometry" / filename
        expected = (inputs.get(key) or {}).get("sha256")
        if not path.is_file() or ec.file_sha256(path) != expected:
            raise ValueError(f"run {key} geometry does not match its recorded SHA-256")


def verify_result_geometry(analysis, result):
    """Check a swing artifact against the pipeline and expected geometry digests."""
    actual = read_applied_geometry(analysis)["sha256"]
    if actual != result.get("geometry_sha256") or actual != result.get("expected_geometry_sha256"):
        raise ValueError("swing output geometry differs from its run record")


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/manifest.json")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        load_pinned_geometry(args.manifest, manifest)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"geometry lock: {exc}\n")
    print("geometry lock: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
