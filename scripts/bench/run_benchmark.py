#!/usr/bin/env python3
"""Run the pinned benchmark manifest through the offline pipeline into benchmarks/runs/<run_id>/.

Examples:
  bench_python=$HOME/.venvs/tennis_yolo26/bin/python
  $bench_python scripts/bench/run_benchmark.py --run-id baseline
  $bench_python scripts/bench/run_benchmark.py --run-id exp-thr --set unified_detection.ball_confidence_threshold=0.55
  $bench_python scripts/bench/run_benchmark.py --run-id quick --only court01-main_16.10 --max-frames 120
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bench import benchmark_geometry as geometry  # noqa: E402
from pipeline import effective_config as ec  # noqa: E402

BATCH_SCRIPT = ROOT / ".agents" / "skills" / "batch-swing-json" / "scripts" / "batch_swing_json.py"
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifest.json"
RUNS_DIR = ROOT / "benchmarks" / "runs"
BASE_CONFIG = ROOT / "configs" / "yolo26_tennis_config.yaml"


def load_batch_module():
    spec = importlib.util.spec_from_file_location("batch_swing_json", BATCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["batch_swing_json"] = module
    spec.loader.exec_module(module)
    return module


def verify_video(entry: dict) -> str | None:
    path = Path(entry["path"])
    if not path.is_file():
        return f"missing source video: {path}"
    if path.stat().st_size != entry.get("size_bytes"):
        return "size differs from manifest"
    if ec.file_sha256(path) != entry["sha256"]:
        return "sha256 differs from manifest"
    return None


def run_benchmark(args) -> dict:
    manifest_path = Path(args.manifest).expanduser().resolve()
    contents = manifest_path.read_bytes()
    manifest = json.loads(contents)
    videos = [v for v in manifest["videos"] if not args.only or v["id"] in args.only]
    if not videos:
        raise SystemExit("no videos selected")
    run_dir = RUNS_DIR / args.run_id
    if run_dir.exists() and not args.force:
        raise SystemExit(f"run dir exists: {run_dir} (use --force or a new --run-id)")
    config = ec.apply_overrides(ec.load_effective(args.config, args.overlay), args.set)
    inputs = geometry.prepare_geometry(config, manifest_path, manifest, run_dir, args.geometry_experiment)
    expected = {entry["id"]: geometry.expected_geometry(entry, config) for entry in videos}
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    configured_max_frames = (config.get("video_processing") or {}).get("max_frames", 0)
    max_frames = max(0, int(configured_max_frames if args.max_frames is None else args.max_frames))
    effective_yaml = ec.write_effective_yaml(config, run_dir / "effective_config.yaml")
    record = ec.build_record(config, base_path=args.config, overlays=args.overlay, overrides=args.set,
                             argv=sys.argv[1:], repo_root=ROOT)
    record["geometry_inputs"] = inputs
    ec.write_record(run_dir / "effective_config.json", record)

    batch = load_batch_module()
    python_executable = Path(args.python) if args.python else batch.resolve_python_executable(ROOT)

    results = []
    started = time.perf_counter()
    for index, entry in enumerate(videos, start=1):
        problem = None if args.skip_verify else verify_video(entry)
        print(f"[{index}/{len(videos)}] {entry['id']}", flush=True)
        if problem:
            results.append({"id": entry["id"], "status": "failed", "error": problem})
            print(f"  FAILED: {problem}", flush=True)
            continue
        # Per-video stem uses the manifest id so same-named clips from different dirs never collide.
        result = batch.process_video(
            Path(entry["path"]),
            force=True,
            repo_root=ROOT,
            python_executable=python_executable,
            config_path=str(effective_yaml),
            pose_model=args.pose_model,
            racket_pose_mode=args.racket_pose_mode,
            stream_id=entry["stream_id"],
            det_workers=args.det_workers,
            max_frames=args.max_frames,
            quiet=not args.verbose,
            output_dir=run_dir / "events",
        )
        produced = Path(result.target_json)
        final = run_dir / "events" / f"{entry['id']}.json"
        status, error = result.status, result.error
        expected_sha = expected[entry["id"]]["sha256"]
        observed_sha = None
        if status == "ok":
            try:
                observed = geometry.read_applied_geometry(json.loads(produced.read_text(encoding="utf-8")))
                observed_sha = observed["sha256"]
                if observed_sha != expected_sha:
                    raise ValueError("swing output geometry differs from the verified benchmark inputs")
                os.replace(produced, final)
            except (OSError, ValueError) as exc:
                status, error = "failed", str(exc)
        results.append({
            "id": entry["id"], "status": status, "events": result.events_count,
            "elapsed_s": round(result.elapsed_s, 2), "error": error,
            "geometry_sha256": observed_sha, "expected_geometry_sha256": expected_sha,
            "events_file": str(final.relative_to(run_dir)) if status == "ok" else None,
        })
        print(f"  {status} events={result.events_count} {result.elapsed_s:.1f}s"
              + (f" error={error}" if error else ""), flush=True)

    run = {
        "schema": "tennis.benchmark-run.v1",
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_elapsed_s": round(time.perf_counter() - started, 2),
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "geometry_inputs": inputs,
        "effective_config_sha256": record["effective_config_sha256"],
        "overlays": list(args.overlay), "overrides": list(args.set),
        "git_head": record["git_head"],
        "python": str(python_executable),
        "max_frames": max_frames or None,
        "pose_model": args.pose_model,
        "racket_pose_mode": args.racket_pose_mode,
        "results": results,
    }
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failed = [r for r in results if r["status"] != "ok"]
    print(f"run {args.run_id}: {len(results) - len(failed)}/{len(results)} ok -> {run_dir}")
    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--config", default=str(BASE_CONFIG))
    p.add_argument("--overlay", action="append", default=[], help="overlay YAML (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override (repeatable)")
    p.add_argument("--only", action="append", default=[], help="manifest video id (repeatable)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--det-workers", type=int, default=None)
    p.add_argument("--pose-model", default="yolo26n-pose.mlpackage")
    p.add_argument("--racket-pose-mode", default="legacy")
    p.add_argument("--python", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--geometry-experiment", action="store_true",
                   help="snapshot geometry from the effective config instead of the historical fixtures")
    p.add_argument("--skip-verify", action="store_true", help="skip SHA-256 check of source videos")
    p.add_argument("--verbose", action="store_true", help="stream pipeline logs")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    try:
        run = run_benchmark(parser.parse_args(argv))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"benchmark: {exc}\n")
    return 0 if all(r["status"] == "ok" for r in run["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
