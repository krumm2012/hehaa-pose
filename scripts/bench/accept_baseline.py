#!/usr/bin/env python3
"""Accept a run as the new frozen reference/baseline - only after a human confirms.

Refuses when the run has hard-gate failures. Requires --reason and --confirm; keeps human /
llm_assisted tiers of swings that are matched in the old reference. Writes an audit line to
benchmarks/reference/CHANGELOG.jsonl and benchmarks/baseline/ACCEPTED.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bench_common as bc  # noqa: E402
import build_reference  # noqa: E402
from pipeline import effective_config as ec  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--reason", required=True, help="why the drift is accepted (logged)")
    p.add_argument("--confirm", action="store_true", help="required: a human has reviewed diff.html")
    args = p.parse_args(argv)
    if not args.confirm:
        raise SystemExit("refusing without --confirm (review benchmarks/runs/<run>/diff.html first)")
    run_dir = bc.run_dir(args.run_id)
    diff_path = run_dir / "diff.json"
    if not diff_path.exists():
        raise SystemExit("run has no diff.json; run compare_runs.py first")
    diff = bc.read_json(diff_path)
    if diff["hard_failures"]:
        raise SystemExit(f"run has {diff['hard_failures']} hard-gate failures; fix them instead of accepting")
    lock_path = bc.REFERENCE_DIR / "reference.lock.json"
    if (diff.get("run_sha256") != ec.file_sha256(run_dir / "run.json")
            or not lock_path.exists()
            or diff.get("reference_lock_sha256") != ec.file_sha256(lock_path)):
        raise SystemExit("comparison is out of date; run compare and review the new diff.html before accepting")

    rc = build_reference.main(["--run-id", args.run_id, "--force", "--reason", args.reason])
    if rc == 0:
        bc.BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": args.run_id,
                 "reason": args.reason, "verdict": diff["verdict"], "soft_warnings": diff["soft_warnings"],
                 "effective_config_sha256": diff["effective_config_sha256"]}
        with (bc.BASELINE_DIR / "ACCEPTED.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"accepted {args.run_id} as new reference baseline")
    return rc


if __name__ == "__main__":
    sys.exit(main())
