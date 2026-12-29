#!/usr/bin/env python3
"""Freeze a benchmark reference set from a run.

Each reference event carries a ``tier``:
  human          - confirmed by a human receipt (pass --human-anchors JSON: {video_id: {event_id: contact_frame}})
  llm_assisted   - contact frame selected by the configured LLM among recheck candidates (--llm-review)
  frozen_output  - plain snapshot of the pipeline output (drift baseline only, NOT accuracy)

Reports must never call llm_assisted / frozen_output references "accuracy"; they only measure agreement/drift.
A reference set is immutable once written: rebuilding needs --force and is logged in reference/CHANGELOG.jsonl.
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
import benchmark_geometry as geometry  # noqa: E402
from pipeline import effective_config as ec  # noqa: E402


def llm_select_contacts(analysis: dict, config_path: Path) -> dict:
    """Ask the configured LLM to choose between original contact and the recheck suggestion.

    Returns {event_id: contact_frame} for events where the LLM picked the suggestion.
    Only numeric facts are sent (never frames, video paths or credentials)."""
    from manual_review_llm import MAX_REVIEW_CASES, ReviewCase, ReviewChoice, review_uncertain_events

    cases = []
    for event in analysis.get("events") or []:
        recheck = event.get("contact_recheck") or {}
        suggested = recheck.get("suggested_frame")
        if (event.get("swing_validity") or {}).get("status") == "invalid" or type(suggested) is not int:
            continue
        if suggested == event.get("contact_frame"):
            continue
        cases.append(ReviewCase(
            int(event["event_id"]),
            {
                "current_stroke_type": event.get("stroke_type"),
                "model_confidence": event.get("confidence"),
                "draft_contact_score": None,
                "motion_energy_peak": event.get("peak_energy"),
                "review_reasons": (event.get("swing_validity") or {}).get("reasons") or [],
            },
            {"contact:1": ReviewChoice("contact", suggested, {
                "offset_from_draft_contact": suggested - event["contact_frame"],
                "recheck_status": recheck.get("status"),
            })},
        ))
    outcome = review_uncertain_events(cases, config_path)
    chosen = {}
    # review_uncertain_events numbers cases 1..N in submission order.
    for index, case in enumerate(cases[:MAX_REVIEW_CASES], start=1):
        keys = outcome.selections.get(index) or ()
        if "contact:1" in keys:
            chosen[case.event_id] = case.choices["contact:1"].value
    return {"status": outcome.status, "model": outcome.model, "candidates": len(cases), "chosen": chosen}


def reference_ts(row: dict, features: dict):
    """Source PTS of the reference contact frame (None if it cannot be resolved to media time)."""
    if row["reference_contact_frame"] == row["contact_frame"]:
        return row["contact_ts"]
    from image_motion_measurements import source_timestamp
    ts, basis = source_timestamp(features.get(row["reference_contact_frame"], {}))
    return float(ts) if basis == "media_pts" and ts is not None else None


def build(args) -> int:
    run_dir = bc.run_dir(args.run_id)
    run = bc.read_json(run_dir / "run.json")
    human = bc.read_json(args.human_anchors) if args.human_anchors else {}
    out_dir = bc.REFERENCE_DIR
    lock_path = out_dir / "reference.lock.json"
    if lock_path.exists() and not args.force:
        raise SystemExit(f"reference already frozen ({lock_path}); use --force to rebuild (will be logged)")

    manifest = bc.read_json(run["manifest_path"])
    if manifest.get("geometry") and (run.get("geometry_inputs") or {}).get("mode") != "pinned":
        raise SystemExit("a frozen reference requires a run with the manifest's pinned camera geometry")
    by_id = {v["id"]: v for v in manifest["videos"]}
    coverage = bc.run_coverage_failures(run, by_id)
    failed = [result["id"] for result in run["results"] if result["status"] != "ok"]
    if coverage or failed:
        raise SystemExit(f"reference requires a complete successful run: coverage={coverage}, failed={failed}")

    if run.get("geometry_inputs") is not None:
        try:
            geometry.verify_run_geometry(run_dir, run)
            for result in run["results"]:
                geometry.verify_result_geometry(bc.read_json(run_dir / result["events_file"]), result)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    llm_log = {}
    for result in run["results"]:
        analysis = bc.read_json(run_dir / result["events_file"])
        rows = bc.normalize_events(analysis)
        features = {r.get("frame_id"): r for r in analysis.get("features") or [] if type(r.get("frame_id")) is int}
        llm = {"chosen": {}}
        if args.llm_review:
            llm = llm_select_contacts(analysis, Path(run_dir / "effective_config.yaml"))
            llm_log[result["id"]] = {k: v for k, v in llm.items() if k != "chosen"}
        for row in rows:
            row["tier"] = "frozen_output"
            row["reference_contact_frame"] = row["contact_frame"]
            eid = row["event_id"]
            if eid in llm["chosen"]:
                row["tier"] = "llm_assisted"
                row["reference_contact_frame"] = llm["chosen"][eid]
            hv = (human.get(result["id"]) or {}).get(str(eid))
            if type(hv) is int:
                row["tier"] = "human"
                row["reference_contact_frame"] = hv
            row["reference_contact_ts"] = reference_ts(row, features)
        old_path = out_dir / f"{result['id']}.json"
        if args.carry_tiers and old_path.exists():
            # keep stronger tiers (human / llm_assisted) across a forced rebuild when the same swing is matched
            old = bc.read_json(old_path)
            fps = by_id[result["id"]]["fps"]
            pairs, _, _ = bc.match_events(rows, [e for e in old["events"] if e["tier"] != "frozen_output"], fps,
                                          0.25, "reference_contact_frame", "reference_contact_ts")
            for new_row, old_row, _ in pairs:
                if new_row["tier"] == "human" or (new_row["tier"] == "llm_assisted" and old_row["tier"] == "llm_assisted"):
                    continue
                new_row["tier"] = old_row["tier"]
                new_row["reference_contact_frame"] = old_row["reference_contact_frame"]
                new_row["reference_contact_ts"] = old_row["reference_contact_ts"]
        tiers = {t: sum(1 for r in rows if r["tier"] == t) for t in bc.TIERS}
        doc = {
            "schema": bc.REFERENCE_SCHEMA,
            "video_id": result["id"],
            "source_sha256": by_id[result["id"]]["sha256"],
            "stream_id": by_id[result["id"]]["stream_id"],
            "fps_avg": by_id[result["id"]]["fps"],
            "built_from_run": args.run_id,
            "effective_config_sha256": run["effective_config_sha256"],
            "claim": "agreement_and_drift_only_not_accuracy",
            "tier_counts": tiers,
            "events": rows,
        }
        if result.get("geometry_sha256"):
            doc["geometry_sha256"] = result["geometry_sha256"]
        path = bc.write_json(out_dir / f"{result['id']}.json", doc)
        files[path.name] = ec.file_sha256(path)

    lock = {
        "schema": "tennis.benchmark-reference-lock.v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "built_from_run": args.run_id,
        "manifest_sha256": run["manifest_sha256"],
        "files": files,
        "llm_review": llm_log or None,
    }
    bc.write_json(lock_path, lock)
    with (out_dir / "CHANGELOG.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"at": lock["created_at"], "run": args.run_id, "force": bool(args.force),
                              "files": len(files), "reason": args.reason}, ensure_ascii=False) + "\n")
    print(f"froze reference: {len(files)} videos -> {out_dir}")
    return 0


def verify_lock() -> list:
    """Return list of reference files whose hash no longer matches the lock (tamper check)."""
    lock_path = bc.REFERENCE_DIR / "reference.lock.json"
    if not lock_path.exists():
        return ["reference.lock.json missing"]
    lock = bc.read_json(lock_path)
    bad = []
    for name, digest in lock["files"].items():
        path = bc.REFERENCE_DIR / name
        if not path.exists() or ec.file_sha256(path) != digest:
            bad.append(name)
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--human-anchors", default=None)
    p.add_argument("--llm-review", action="store_true", help="call the configured LLM (numeric facts only)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-carry-tiers", dest="carry_tiers", action="store_false")
    p.add_argument("--reason", default="", help="why the reference is (re)built; logged")
    return build(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
