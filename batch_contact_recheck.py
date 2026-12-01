"""Two-sided ball-track evidence for the offline batch contact recheck."""

from collections import Counter
import math

from ball_observation_contract import measurement_ball
from image_motion_measurements import source_timestamp

POLICY_VERSION = "batch_contact_recheck_v1"
RECHECK_THRESHOLD = .550
ANCHOR_WINDOW_SECONDS = .32
BRIDGE_SECONDS = .16
ADJACENT_SECONDS = .10
MAX_STEP_PX = 140
MIN_DISTANCE_CHANGE_PX = 12
MAX_CONTACT_DISTANCE_PX = 180
CONTACT_STATUSES = {"candidate", "confirmed"}


def _frames_by_id(analysis):
    frames = analysis.get("features") or []
    indexed = {frame["frame_id"]: frame for frame in frames}
    if len(indexed) != len(frames):
        raise ValueError("Duplicate frame ID in swing features")
    return indexed


def pending_anchors(analysis):
    """Choose unknown contacts with an original, time-qualified source anchor."""
    frames = _frames_by_id(analysis)
    pending = {}
    for event in analysis["events"]:
        if event.get("contact_status") != "unknown" or event.get("is_shadow_swing") is True:
            continue
        anchor = event.get("contact_frame")
        timestamp, basis = source_timestamp(frames.get(anchor, {}))
        if type(anchor) is int and basis == "media_pts" and timestamp is not None:
            pending[event["event_id"]] = timestamp
    return pending


def _track_evidence(frames, event, original_time):
    anchor = event["contact_frame"]
    frame = frames.get(anchor, {})
    timestamp, basis = source_timestamp(frame)
    racket = frame.get("racket_center")
    if (basis != "media_pts" or timestamp is None or abs(timestamp - original_time) > ANCHOR_WINDOW_SECONDS
            or frame.get("racket_center_source") != "detected"
            or not isinstance(racket, (list, tuple)) or len(racket) != 2
            or not all(type(v) in (float, int) and math.isfinite(v) for v in racket)):
        return None

    samples = []
    for fid in range(event["start_frame"], event["end_frame"] + 1):
        row = frames.get(fid, {})
        time, basis = source_timestamp(row)
        ball, provenance = measurement_ball(row)
        if (basis == "media_pts" and time is not None and abs(time - timestamp) <= BRIDGE_SECONDS
                and provenance == "fresh_model_observation"):
            samples.append((fid, time, ball))
    index = next((i for i, sample in enumerate(samples) if sample[0] == anchor), -1)
    if not 2 <= index <= len(samples) - 3:
        return None
    track = samples[index - 2:index + 3]

    steps = []
    for index, (left, right) in enumerate(zip(track, track[1:])):
        # Only the last incoming interval may bridge up to two missing detections.
        limit_frames, limit_time = (3, BRIDGE_SECONDS) if index == 1 else (1, ADJACENT_SECONDS)
        if not (1 <= right[0] - left[0] <= limit_frames and 0 < right[1] - left[1] <= limit_time
                and 0 < math.dist(left[2], right[2]) <= MAX_STEP_PX):
            return None
        steps.append(tuple(b - a for a, b in zip(left[2], right[2])))
    if any(sum(a * b for a, b in zip(steps[i], steps[i + 1])) <= 0 for i in (0, 2)):
        return None
    first, second, closest, fourth, fifth = (math.dist(sample[2], racket) for sample in track)
    if not (first > second > closest < fourth < fifth and closest <= MAX_CONTACT_DISTANCE_PX
            and min(first, fifth) - closest >= MIN_DISTANCE_CHANGE_PX):
        return None
    return {
        "status": "candidate",
        "reason": "approach_and_departure",
        "suggested_frame": anchor,
        "suggested_timestamp_seconds": timestamp,
        "ball_sample_frame_ids": [sample[0] for sample in track],
        "ball_to_racket_reference_px": round(closest, 2),
    }


def annotate_contact_recheck(analysis, pending, trial=None):
    """Add the final batch contact decision while preserving the source event."""
    frames, proposals = {}, {}
    if trial is not None:
        primary_frames = _frames_by_id(analysis)
        frames = _frames_by_id(trial)
        primary_session = analysis.get("session") or {}
        trial_session = trial.get("session") or {}
        if (any(primary_session.get(key) != trial_session.get(key) for key in ("source", "stream_id", "models"))
                or frames.keys() != primary_frames.keys()
                or any(source_timestamp(row) != source_timestamp(primary_frames[fid]) for fid, row in frames.items())):
            raise ValueError("Contact recheck frames do not match the primary analysis")
        proposals = {event["event_id"]: event for event in trial["events"]}
        if len(proposals) != len(trial["events"]):
            raise ValueError("Duplicate event ID in contact recheck")

    counts = Counter(candidate=0, insufficient=0)
    recovered = 0
    for event in analysis["events"]:
        event_id = event.get("event_id")
        result = None
        if event.get("is_shadow_swing") is True:
            reason = "shadow_swing"
        elif event.get("contact_status") in CONTACT_STATUSES:
            result = {"status": "candidate", "reason": "primary_contact"}
        elif event_id not in pending:
            reason = "missing_qualified_anchor"
        elif trial is None:
            reason = "no_lower_threshold"
        else:
            reason = "insufficient_trajectory"
            proposal = proposals.get(event_id)
            if (proposal and proposal.get("contact_status") in CONTACT_STATUSES
                    and proposal.get("is_shadow_swing") is not True
                    and all(event.get(field) == proposal.get(field) for field in ("start_frame", "end_frame", "stroke_type"))):
                result = _track_evidence(frames, proposal, pending[event_id])
                recovered += result is not None
        event["contact_recheck"] = result or {"status": "insufficient", "reason": reason}
        counts[event["contact_recheck"]["status"]] += 1

    analysis.setdefault("summary", {})["contact_recheck"] = {
        "policy_version": POLICY_VERSION,
        "counts": dict(counts),
        "supplemented_candidates": recovered,
        "recheck_ball_threshold": RECHECK_THRESHOLD if trial is not None else None,
        "accuracy_validated": False,
    }
