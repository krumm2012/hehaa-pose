"""Shared helpers for the benchmark regression loop (normalization, contract checks, IO)."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "benchmarks"
RUNS_DIR = BENCH_DIR / "runs"
REFERENCE_DIR = BENCH_DIR / "reference"
BASELINE_DIR = BENCH_DIR / "baseline"

REFERENCE_SCHEMA = "tennis.benchmark-reference.v1"
NORMALIZED_SCHEMA = "tennis.benchmark-normalized.v1"
TIERS = ("human", "llm_assisted", "frozen_output")


def read_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _finite(value) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def contact_timestamp(event: Dict[str, Any]) -> Optional[float]:
    """Source-media contact time (PTS seconds) from phase_timing anchors; None if unavailable."""
    timing = event.get("phase_timing") or {}
    if (timing.get("basis"), timing.get("status")) != ("media_pts", "reported_media_time"):
        return None
    anchor = (timing.get("anchors") or {}).get("contact_frame") or {}
    if anchor.get("source_frame_id") != event.get("contact_frame"):
        return None
    return valid_pts(anchor.get("timestamp_seconds"))


def valid_pts(value) -> Optional[float]:
    seconds = _finite(value)
    return seconds if seconds is not None and seconds >= 0 else None


def event_metrics(event: Dict[str, Any]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for item in event.get("analysis_metrics") or []:
        key, value = item.get("key"), _finite(item.get("value"))
        if isinstance(key, str) and value is not None:
            metrics[key] = value
    peak = _finite(event.get("peak_energy"))
    if peak is not None:
        metrics["peak_energy"] = peak
    score = _finite(event.get("swing_score"))
    if score is not None:
        metrics["swing_score"] = score
    return metrics


def normalize_events(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for event in analysis.get("events") or []:
        rows.append({
            "event_id": event.get("event_id"),
            "start_frame": event.get("start_frame"),
            "contact_frame": event.get("contact_frame"),
            "end_frame": event.get("end_frame"),
            "contact_ts": contact_timestamp(event),
            "stroke_type": event.get("stroke_type"),
            "contact_status": event.get("contact_status"),
            "validity": (event.get("swing_validity") or {}).get("status"),
            "recheck_status": (event.get("contact_recheck") or {}).get("status"),
            "recheck_suggested_frame": (event.get("contact_recheck") or {}).get("suggested_frame"),
            "confidence": _finite(event.get("confidence")),
            "metrics": event_metrics(event),
        })
    return rows


def contract_violations(analysis: Dict[str, Any]) -> List[str]:
    """Hard-contract checks on one swing JSON: structure, anchors, source-time basis."""
    problems: List[str] = []
    if not isinstance(analysis.get("events"), list):
        return ["events_missing"]
    if "schema_version" not in analysis:
        problems.append("schema_version_missing")
    frames = {row.get("frame") for row in analysis.get("frame_trace") or [] if isinstance(row.get("frame"), int)}
    for event in analysis["events"]:
        eid = event.get("event_id")
        anchors = [event.get(k) for k in ("start_frame", "contact_frame", "peak_frame", "end_frame")]
        if any(type(a) is not int or a < 0 for a in anchors):
            problems.append(f"event {eid}: non-integer anchors")
            continue
        start, contact, peak, end = anchors
        if not (start < end and start <= contact <= end and start <= peak <= end):
            problems.append(f"event {eid}: anchors out of order")
        if frames and not {start, contact, peak, end} <= frames:
            problems.append(f"event {eid}: anchor not in frame_trace")
        if contact_timestamp(event) is None:
            problems.append(f"event {eid}: missing qualified source PTS for contact")
        if not isinstance(event.get("stroke_type"), str):
            problems.append(f"event {eid}: stroke_type missing")
    return problems


def run_dir(run_id: str) -> Path:
    path = RUNS_DIR / run_id
    if not path.is_dir():
        raise SystemExit(f"unknown run: {run_id} ({path})")
    return path


def run_coverage_failures(run: dict, expected_ids: Iterable[str]) -> List[dict]:
    expected = set(expected_ids)
    counts = Counter(result["id"] for result in run["results"])
    missing = sorted(expected - counts.keys())
    unexpected = sorted(counts.keys() - expected)
    duplicates = sorted(video_id for video_id, count in counts.items() if count > 1)
    hard = []
    if not expected or missing or unexpected or duplicates:
        hard.append({"gate": "video_coverage", "expected_count": len(expected), "missing": missing,
                     "unexpected": unexpected, "duplicates": duplicates})
    if (run.get("max_frames") or 0) > 0:
        hard.append({"gate": "frame_limit", "max_frames": run["max_frames"]})
    return hard


def event_time(row: Dict[str, Any], fps: Optional[float], frame_key: str = "contact_frame",
               ts_key: str = "contact_ts") -> Optional[float]:
    """Use source PTS, with a frame/fps estimate only when fps is supplied."""
    ts = valid_pts(row.get(ts_key))
    if ts is not None:
        return ts
    frame = row.get(frame_key)
    return frame / fps if type(frame) is int and fps else None


def match_events(candidate: List[Dict[str, Any]], reference: List[Dict[str, Any]], fps: Optional[float],
                 max_gap_s: float = 0.5, ref_frame_key: str = "contact_frame", ref_ts_key: str = "contact_ts"):
    """Greedy one-to-one match by nearest contact time.

    Returns (pairs, extra_candidate, missing_reference); pairs = [(candidate_row, reference_row, gap_seconds)]."""
    options = []
    for ci, c in enumerate(candidate):
        ct = event_time(c, fps)
        for ri, r in enumerate(reference):
            rt = event_time(r, fps, ref_frame_key, ref_ts_key)
            if ct is None or rt is None:
                continue
            gap = abs(ct - rt)
            if gap <= max_gap_s:
                options.append((gap, ci, ri))
    options.sort()
    used_c, used_r, pairs = set(), set(), []
    for gap, ci, ri in options:
        if ci in used_c or ri in used_r:
            continue
        used_c.add(ci)
        used_r.add(ri)
        pairs.append((candidate[ci], reference[ri], gap))
    extra = [c for i, c in enumerate(candidate) if i not in used_c]
    missing = [r for i, r in enumerate(reference) if i not in used_r]
    return pairs, extra, missing
