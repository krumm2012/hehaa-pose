#!/usr/bin/env python3
"""Build benchmarks/manifest.json: pinned regression videos (path, SHA-256, probe info, stream_id)
and a fingerprint of the currently effective configs. Stdlib only; needs ffprobe on PATH.

Usage: ./scripts/bench.sh manifest [--count 8] [--output benchmarks/manifest.json]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifest.json"

# (directory, stream_id, how many to pick evenly from the sorted list; None = take --count)
POOLS = [
    (HOME / "Desktop" / "学员12月", "court01-main", None),
]
FIXED = [
    (ROOT / "data" / "16.10.mp4", "court01-main"),
    (ROOT / "data" / "input_video_court02.mp4", "court02-main"),
]
CONFIGS = [
    "configs/yolo26_tennis_config.yaml",
    "configs/dual_view_config.yaml",
    "configs/roi_config.yaml",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    st = (data.get("streams") or [{}])[0]
    # avg_frame_rate is the real rate; r_frame_rate is a container time-base guess (reads 50 for ~25fps clips)
    num, _, den = str(st.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "width": st.get("width"), "height": st.get("height"),
        "fps": round(fps, 3),
        "nb_frames": int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else None,
        "duration_seconds": round(float(data.get("format", {}).get("duration", 0)), 3),
    }


def pick_even(items, n):
    if n == 0:
        return []
    if len(items) <= n:
        return items
    if n == 1:
        return [items[(len(items) - 1) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--output", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()
    if args.count < 0:
        ap.error("--count must be nonnegative")

    entries = []
    for directory, stream_id, _ in POOLS:
        vids = sorted(directory.glob("*.mp4"))
        for p in pick_even(vids, args.count):
            entries.append((p, stream_id))
    entries.extend(FIXED)

    videos = []
    for p, stream_id in entries:
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            continue
        videos.append({
            "id": f"{stream_id}_{p.stem}",
            "path": str(p),
            "stream_id": stream_id,
            "sha256": sha256(p),
            "size_bytes": p.stat().st_size,
            **probe(p),
            "expected_events": None,  # filled by build_reference / human review
        })

    configs = {c: sha256(ROOT / c) for c in CONFIGS if (ROOT / c).exists()}
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--"] + CONFIGS, cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    out = Path(args.output).resolve()
    geometry = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))["geometry"]
    for key in ("roi", "dual_view"):
        fixture = (DEFAULT_MANIFEST.parent / geometry[key]["path"]).resolve()
        geometry[key]["path"] = os.path.relpath(fixture, out.parent)
    manifest = {
        "schema": "tennis.benchmark-manifest.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head,
        "configs_dirty_vs_head": dirty,
        "config_sha256": configs,
        "geometry": geometry,
        "videos": videos,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(videos)} videos, configs_dirty={dirty})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
