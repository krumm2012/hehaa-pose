#!/usr/bin/env python3
"""Compare a benchmark run against the frozen reference set with tiered gates.

Hard gates (exit 2): contract violations, failed videos, source SHA mismatch, event-count delta,
unmatched events, contact timing beyond tolerance (judged on source PTS milliseconds).
Soft gates (warn, exit 0; exit 3 with --strict-soft): metric drift, stroke flips, validity flips.

Outputs <run>/diff.json and <run>/diff.html. The comparison measures agreement/drift against the
reference tiers (human / llm_assisted / frozen_output); it is NOT an accuracy claim.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import bench_common as bc  # noqa: E402
import benchmark_geometry as geometry  # noqa: E402
from pipeline import effective_config as ec  # noqa: E402

DEFAULT_GATES = bc.BENCH_DIR / "gates.json"


def metric_threshold(key: str, soft: dict) -> tuple:
    override = (soft.get("metric_overrides") or {}).get(key) or {}
    return override.get("rel", soft["metric_rel_drift"]), override.get("abs", soft["metric_abs_floor"])


def compare_video(entry: dict, ref: dict, analysis: dict, gates: dict) -> dict:
    hard_cfg, soft_cfg = gates["hard"], gates["soft"]
    rows = bc.normalize_events(analysis)
    pairs, extra, missing = bc.match_events(
        rows, ref["events"], None, hard_cfg["match_window_s"],
        ref_frame_key="reference_contact_frame", ref_ts_key="reference_contact_ts")

    hard, soft, matched = [], [], []
    violations = bc.contract_violations(analysis)
    if len(violations) > hard_cfg["contract_violations_max"]:
        hard.append({"gate": "contract", "detail": violations[:5], "count": len(violations)})
    missing_pts = [event["event_id"] for event in ref["events"]
                   if bc.valid_pts(event.get("reference_contact_ts")) is None]
    if missing_pts:
        hard.append({"gate": "reference_contact_pts", "events": missing_pts})
    delta = len(rows) - len(ref["events"])
    if abs(delta) > hard_cfg["event_count_delta_max"]:
        hard.append({"gate": "event_count", "candidate": len(rows), "reference": len(ref["events"])})
    if len(extra) + len(missing) > hard_cfg["unmatched_events_max"]:
        hard.append({"gate": "unmatched_events",
                     "extra": [e["contact_frame"] for e in extra],
                     "missing": [m["reference_contact_frame"] for m in missing]})

    stroke_flips = validity_flips = 0
    for cand, refrow, gap in pairs:
        gap_ms = gap * 1000.0
        item = {"event_id": cand["event_id"], "tier": refrow["tier"], "contact_gap_ms": round(gap_ms, 1),
                "candidate_contact_frame": cand["contact_frame"],
                "reference_contact_frame": refrow["reference_contact_frame"], "metric_drift": {}}
        if gap_ms > hard_cfg["contact_tolerance_ms"]:
            hard.append({"gate": "contact_tolerance", "event_id": cand["event_id"], "gap_ms": round(gap_ms, 1),
                         "tier": refrow["tier"]})
        if cand["stroke_type"] != refrow["stroke_type"]:
            stroke_flips += 1
            item["stroke_flip"] = [refrow["stroke_type"], cand["stroke_type"]]
        if cand["validity"] != refrow["validity"]:
            validity_flips += 1
            item["validity_flip"] = [refrow["validity"], cand["validity"]]
        for key, ref_value in (refrow.get("metrics") or {}).items():
            cand_value = (cand.get("metrics") or {}).get(key)
            if cand_value is None:
                soft.append({"gate": "metric_missing", "event_id": cand["event_id"], "metric": key})
                continue
            rel_limit, abs_floor = metric_threshold(key, soft_cfg)
            diff = abs(cand_value - ref_value)
            rel = diff / max(abs(ref_value), 1e-9)
            if diff > abs_floor and rel > rel_limit:
                item["metric_drift"][key] = {"reference": ref_value, "candidate": cand_value, "rel": round(rel, 3)}
                soft.append({"gate": "metric_drift", "event_id": cand["event_id"], "metric": key,
                             "reference": ref_value, "candidate": cand_value, "rel": round(rel, 3)})
        matched.append(item)
    if stroke_flips > soft_cfg["stroke_flip_max"]:
        soft.append({"gate": "stroke_flip", "count": stroke_flips})
    if validity_flips > soft_cfg["validity_flip_max"]:
        soft.append({"gate": "validity_flip", "count": validity_flips})
    return {"video_id": entry["id"], "events": len(rows), "reference_events": len(ref["events"]),
            "matched": matched, "hard": hard, "soft": soft}


def compare(run_id: str, gates_path: Path) -> dict:
    run_dir = bc.run_dir(run_id)
    run_path = run_dir / "run.json"
    run = bc.read_json(run_path)
    gates = bc.read_json(gates_path)
    manifest = bc.read_json(run["manifest_path"])
    by_id = {v["id"]: v for v in manifest["videos"]}
    report = {"schema": "tennis.benchmark-diff.v1", "run_id": run_id, "gates_sha256": ec.file_sha256(gates_path),
              "claim": "agreement_and_drift_only_not_accuracy", "videos": [], "hard_failures": 0, "soft_warnings": 0}
    lock_path = bc.REFERENCE_DIR / "reference.lock.json"
    if not lock_path.exists():
        raise SystemExit("no frozen reference; run build_reference.py first")
    lock = bc.read_json(lock_path)
    tampered = [n for n, d in lock["files"].items() if not (bc.REFERENCE_DIR / n).exists()
                or ec.file_sha256(bc.REFERENCE_DIR / n) != d]
    if tampered:
        raise SystemExit(f"reference files changed since freeze: {tampered}")

    locked_files = lock["files"].keys()
    manifest_files = {f"{video_id}.json" for video_id in by_id}
    report["run_hard"] = bc.run_coverage_failures(run, by_id)
    try:
        geometry.verify_run_geometry(run_dir, run)
    except ValueError as exc:
        report["run_hard"].append({"gate": "camera_geometry", "detail": str(exc)})
    if manifest_files != locked_files:
        report["run_hard"].append({"gate": "reference_coverage",
                                   "missing_from_manifest": sorted(locked_files - manifest_files),
                                   "missing_from_reference": sorted(manifest_files - locked_files)})

    for result in run["results"]:
        if result["id"] not in by_id:
            continue
        ref_name = f"{result['id']}.json"
        if ref_name not in locked_files:
            report["videos"].append({"video_id": result["id"], "hard": [{"gate": "no_reference"}], "soft": [], "matched": []})
            continue
        ref = bc.read_json(bc.REFERENCE_DIR / ref_name)
        if result["status"] != "ok":
            report["videos"].append({"video_id": result["id"], "hard": [
                {"gate": "video_failed", "detail": result.get("error")}], "soft": [], "matched": []})
            continue
        if gates["hard"]["source_sha256_must_match"] and ref["source_sha256"] != by_id[result["id"]]["sha256"]:
            report["videos"].append({"video_id": result["id"], "hard": [{"gate": "source_sha256"}], "soft": [], "matched": []})
            continue
        analysis = bc.read_json(run_dir / result["events_file"])
        comparison = compare_video(result, ref, analysis, gates)
        if run.get("geometry_inputs") is not None:
            comparison["geometry_sha256"] = result.get("geometry_sha256")
            try:
                geometry.verify_result_geometry(analysis, result)
            except ValueError as exc:
                comparison["hard"].append({"gate": "camera_geometry", "detail": str(exc)})
        report["videos"].append(comparison)
    report["hard_failures"] = len(report["run_hard"]) + sum(len(v["hard"]) for v in report["videos"])
    report["soft_warnings"] = sum(len(v["soft"]) for v in report["videos"])
    report["effective_config_sha256"] = run["effective_config_sha256"]
    report["run_sha256"] = ec.file_sha256(run_path)
    report["reference_lock_sha256"] = ec.file_sha256(lock_path)
    report["geometry_inputs"] = run.get("geometry_inputs")
    report["overrides"] = run.get("overrides", [])
    report["overlays"] = run.get("overlays", [])
    report["verdict"] = "BLOCK" if report["hard_failures"] else ("WARN" if report["soft_warnings"] else "PASS")
    bc.write_json(run_dir / "diff.json", report)
    (run_dir / "diff.html").write_text(render_html(report), encoding="utf-8")
    return report


def render_html(report: dict) -> str:
    def esc(x):
        return html.escape(str(x))
    rows = []
    for video in report["videos"]:
        status = "block" if video["hard"] else ("warn" if video["soft"] else "pass")
        gates = "; ".join(f"{g['gate']}" for g in video["hard"] + video["soft"]) or "-"
        rows.append(f"<tr class='{status}'><td>{esc(video['video_id'])}</td><td>{status}</td>"
                    f"<td>{esc(video.get('events', '-'))}/{esc(video.get('reference_events', '-'))}</td>"
                    f"<td>{esc(gates)}</td></tr>")
    detail = [f"<li><b>Run</b> {esc(item)}</li>" for item in report.get("run_hard", [])]
    for video in report["videos"]:
        for item in video["hard"] + video["soft"]:
            detail.append(f"<li><b>{esc(video['video_id'])}</b> {esc(item)}</li>")
    return f"""<!doctype html><meta charset="utf-8"><title>Benchmark diff {esc(report['run_id'])}</title>
<style>body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:32px;max-width:960px;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #e3e3e3;text-align:left}}
.block td:nth-child(2){{color:#b3261e}}.warn td:nth-child(2){{color:#8a6100}}.pass td:nth-child(2){{color:#1a6b3a}}
li{{margin:4px 0;font-family:ui-monospace,monospace;font-size:12px}}.note{{color:#666}}</style>
<h1>Benchmark diff: {esc(report['run_id'])} <small>{esc(report['verdict'])}</small></h1>
<p class="note">Agreement/drift against frozen reference tiers; not an accuracy claim. config {esc(report['effective_config_sha256'][:12])}
overrides {esc(report['overrides'])}</p>
<p>Hard failures: {report['hard_failures']} &middot; soft warnings: {report['soft_warnings']}</p>
<table><tr><th>video</th><th>status</th><th>events (cand/ref)</th><th>gates</th></tr>{''.join(rows)}</table>
<h2>Details</h2><ul>{''.join(detail) or '<li>none</li>'}</ul>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--gates", default=str(DEFAULT_GATES))
    p.add_argument("--strict-soft", action="store_true")
    args = p.parse_args(argv)
    report = compare(args.run_id, Path(args.gates))
    print(f"{report['verdict']}: hard={report['hard_failures']} soft={report['soft_warnings']} "
          f"-> {bc.RUNS_DIR / args.run_id / 'diff.html'}")
    if report["hard_failures"]:
        return 2
    return 3 if (args.strict_soft and report["soft_warnings"]) else 0


if __name__ == "__main__":
    sys.exit(main())
