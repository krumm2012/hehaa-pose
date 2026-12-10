#!/usr/bin/env python3
"""Generate a release note skeleton from a benchmark run's diff.json (+ run.json, accepted log).

  python scripts/bench/release_notes.py --run-id <id> --title "short title" [--output docs/releases/x.md]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bench_common as bc  # noqa: E402


def render(run: dict, diff: dict, title: str, accepted: list) -> str:
    out = [f"# {title}", "", f"- date: {date.today().isoformat()}", f"- benchmark run: `{run['run_id']}`",
           f"- git head: `{(run.get('git_head') or '')[:10]}`",
           f"- effective config sha256: `{run['effective_config_sha256'][:16]}`",
           f"- overlays: {run.get('overlays') or 'none'}  overrides: {run.get('overrides') or 'none'}",
           f"- verdict: **{diff['verdict']}** (hard {diff['hard_failures']}, soft {diff['soft_warnings']})",
           "- claim: agreement/drift against frozen reference tiers; not an accuracy claim", "",
           "## Per-video", "", "| video | events cand/ref | hard | soft |", "|---|---|---|---|"]
    for v in diff["videos"]:
        out.append(f"| {v['video_id']} | {v.get('events', '-')}/{v.get('reference_events', '-')} "
                   f"| {', '.join(g['gate'] for g in v['hard']) or '-'} | {', '.join(sorted({g['gate'] for g in v['soft']})) or '-'} |")
    drifts = [(v["video_id"], s) for v in diff["videos"] for s in v["soft"] if s["gate"] == "metric_drift"]
    if drifts:
        out += ["", "## Metric drift (soft)", ""]
        out += [f"- {vid} event {s['event_id']} `{s['metric']}` {s['reference']} -> {s['candidate']} ({s['rel']:+.0%} rel)"
                for vid, s in drifts[:30]]
    accepted_here = [a for a in accepted if a.get("run_id") == run["run_id"]]
    out += ["", "## Baseline", "", (f"accepted: {accepted_here[-1]['reason']}" if accepted_here
                                    else "not accepted as baseline (use scripts/bench.sh accept)")]
    out += ["", "## Notes", "", "_TODO: user-visible changes, known regressions, follow-ups._", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    rdir = bc.run_dir(args.run_id)
    if not (rdir / "diff.json").exists():
        raise SystemExit("run has no diff.json; run compare_runs.py first")
    accepted_path = bc.BASELINE_DIR / "ACCEPTED.jsonl"
    accepted = [__import__("json").loads(l) for l in accepted_path.read_text().splitlines() if l.strip()] \
        if accepted_path.exists() else []
    text = render(bc.read_json(rdir / "run.json"), bc.read_json(rdir / "diff.json"), args.title, accepted)
    out = Path(args.output) if args.output else bc.ROOT / "docs" / "releases" / f"bench-{args.run_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
