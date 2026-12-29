#!/usr/bin/env python3
"""Parameter sweep over the benchmark: grid of dotted overrides -> run -> compare -> matrix + EXP record.

  python scripts/bench/sweep.py --name ball-thr \
      --param unified_detection.ball_confidence_threshold=0.55,0.62,0.692 --python "$PY"

Each grid point is a normal benchmark run (run id sweep-<name>-<k>) so every number is reproducible
from its effective_config.json. Output: benchmarks/runs/sweep-<name>/summary.{json,md} and
docs/experiments/EXP-<NNN>-<name>.md (auto skeleton; fill in the conclusion by hand).
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bench_common as bc  # noqa: E402
import compare_runs  # noqa: E402
import run_benchmark  # noqa: E402

EXPERIMENTS_DIR = bc.ROOT / "docs" / "experiments"


def parse_grid(params):
    axes = []
    for spec in params:
        if "=" not in spec:
            raise SystemExit(f"--param must be key=v1,v2,...: {spec}")
        key, values = spec.split("=", 1)
        axes.append([f"{key.strip()}={v.strip()}" for v in values.split(",") if v.strip()])
    return [list(combo) for combo in itertools.product(*axes)]


def next_exp_number() -> int:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    numbers = [int(m.group(1)) for p in EXPERIMENTS_DIR.glob("EXP-*.md") if (m := re.match(r"EXP-(\d+)", p.name))]
    return max(numbers, default=0) + 1


def sweep(args) -> dict:
    grid = parse_grid(args.param)
    if not grid:
        raise SystemExit("empty grid")
    sweep_id = f"sweep-{args.name}"
    summary = {"name": args.name, "created": date.today().isoformat(), "points": []}
    for index, overrides in enumerate(grid, start=1):
        run_id = f"{sweep_id}-{index}"
        argv = ["--run-id", run_id, "--force"]
        for item in overrides:
            argv += ["--set", item]
        for item in args.only:
            argv += ["--only", item]
        if args.max_frames:
            argv += ["--max-frames", str(args.max_frames)]
        if args.python:
            argv += ["--python", args.python]
        if args.geometry_experiment:
            argv.append("--geometry-experiment")
        for item in args.overlay:
            argv += ["--overlay", item]
        print(f"== {run_id}: {overrides}", flush=True)
        run = run_benchmark.run_benchmark(run_benchmark.build_parser().parse_args(argv))
        point = {"run_id": run_id, "overrides": overrides,
                 "videos_ok": sum(r["status"] == "ok" for r in run["results"]), "videos": len(run["results"]),
                 "events": sum(r.get("events") or 0 for r in run["results"]),
                 "elapsed_s": run["total_elapsed_s"]}
        try:
            diff = compare_runs.compare(run_id, compare_runs.DEFAULT_GATES)
            point.update(verdict=diff["verdict"], hard=diff["hard_failures"], soft=diff["soft_warnings"],
                         contact_gaps_ms=[m["contact_gap_ms"] for v in diff["videos"] for m in v["matched"]])
        except SystemExit as exc:
            point.update(verdict="NO_REFERENCE", hard=None, soft=None, contact_gaps_ms=[], note=str(exc))
        gaps = point.pop("contact_gaps_ms")
        point["matched_events"] = len(gaps)
        point["median_contact_gap_ms"] = sorted(gaps)[len(gaps) // 2] if gaps else None
        summary["points"].append(point)

    out_dir = bc.RUNS_DIR / sweep_id
    bc.write_json(out_dir / "summary.json", summary)
    table = ["| run | overrides | videos ok | events | matched | median gap ms | hard | soft | verdict | s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p in summary["points"]:
        table.append(f"| {p['run_id']} | `{' '.join(p['overrides'])}` | {p['videos_ok']}/{p['videos']} | {p['events']} "
                     f"| {p['matched_events']} | {p['median_contact_gap_ms']} | {p['hard']} | {p['soft']} "
                     f"| {p['verdict']} | {p['elapsed_s']} |")
    (out_dir / "summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")

    if not args.no_exp:
        number = next_exp_number()
        exp_path = EXPERIMENTS_DIR / f"EXP-{number:03d}-{args.name}.md"
        exp_path.write_text(
            f"# EXP-{number:03d} {args.name}\n\n- date: {summary['created']}\n- params: `{' | '.join(args.param)}`\n"
            f"- videos: {', '.join(args.only) or 'all manifest videos'}  max_frames: {args.max_frames or 'full'}\n"
            f"- runs: `benchmarks/runs/{sweep_id}-*` (not tracked; reproducible via each effective_config.json)\n\n"
            f"## Result\n\n" + "\n".join(table) + "\n\n## Conclusion\n\n"
            "_TODO: accept / reject, and why. Reference tiers are agreement/drift, not accuracy._\n",
            encoding="utf-8")
        summary["experiment_record"] = str(exp_path)
        print(f"experiment record: {exp_path}")
    print("\n".join(table))
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--param", action="append", required=True, metavar="KEY=V1,V2")
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--overlay", action="append", default=[])
    p.add_argument("--geometry-experiment", action="store_true")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--python", default=None)
    p.add_argument("--no-exp", action="store_true", help="do not write docs/experiments/EXP-*.md")
    sweep(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
