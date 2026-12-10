"""Versioned configuration helpers: base YAML + overlay layers -> effective config + fingerprint.

An overlay is a (usually small) YAML file deep-merged on top of a base config. Every analysis run
can persist an ``effective_config.json`` record so that the run is reproducible from the record alone.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml

SCHEMA = "tennis.effective-config.v1"


def deep_merge(base: Any, overlay: Any) -> Any:
    """Return ``base`` with ``overlay`` merged in. Dicts merge recursively; everything else is replaced."""
    if isinstance(base, dict) and isinstance(overlay, dict):
        merged = {key: copy.deepcopy(value) for key, value in base.items()}
        for key, value in overlay.items():
            merged[key] = deep_merge(merged[key], value) if key in merged else copy.deepcopy(value)
        return merged
    return copy.deepcopy(overlay)


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping, got {type(data).__name__}")
    return data


def load_effective(base_path: os.PathLike, overlays: Sequence[os.PathLike] = ()) -> Dict[str, Any]:
    """Load ``base_path`` and deep-merge each overlay in order (later wins)."""
    config = load_yaml(base_path)
    for overlay in overlays:
        config = deep_merge(config, load_yaml(overlay))
    return config


def parse_override(spec: str) -> Dict[str, Any]:
    """Parse ``a.b.c=value`` (value parsed as YAML scalar) into a nested overlay dict."""
    if "=" not in spec:
        raise ValueError(f"override must look like dotted.key=value, got {spec!r}")
    dotted, raw = spec.split("=", 1)
    keys = [part for part in dotted.strip().split(".") if part]
    if not keys:
        raise ValueError(f"override has empty key: {spec!r}")
    node: Dict[str, Any] = {}
    cursor = node
    for key in keys[:-1]:
        cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = yaml.safe_load(raw)
    return node


def apply_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    for spec in overrides:
        config = deep_merge(config, parse_override(spec))
    return config


def _git_head(cwd: Optional[os.PathLike]) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                             text=True, timeout=5, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def build_record(
    config: Dict[str, Any],
    *,
    base_path: Optional[os.PathLike] = None,
    overlays: Sequence[os.PathLike] = (),
    overrides: Sequence[str] = (),
    argv: Optional[Sequence[str]] = None,
    repo_root: Optional[os.PathLike] = None,
) -> Dict[str, Any]:
    return {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "effective_config_sha256": canonical_sha256(config),
        "base_config": (
            {"path": str(base_path), "sha256": file_sha256(base_path)} if base_path and os.path.isfile(base_path) else None
        ),
        "overlays": [
            {"path": str(path), "sha256": file_sha256(path) if os.path.isfile(path) else None} for path in overlays
        ],
        "overrides": list(overrides),
        "argv": list(argv) if argv is not None else list(sys.argv[1:]),
        "git_head": _git_head(repo_root),
        "python": sys.version.split()[0],
        "config": config,
    }


def write_record(path: os.PathLike, record: Dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, destination)
    return destination


def write_effective_yaml(config: Dict[str, Any], destination: os.PathLike) -> Path:
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out
