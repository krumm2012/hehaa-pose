#!/usr/bin/env python3
"""Temporal swing event segmentation using pose, ball, and racket features."""

from __future__ import annotations

import math
from bisect import bisect_left
from statistics import median
from typing import Dict, List, Optional, Tuple

from swing_event_classifier import classify_swing_event
from motion_time_contract import (REFERENCE_HZ, SMOOTH_SECONDS, candidate_timeline,
                                  attach_candidate_timing)
from metric_source_windows import MetricWindowContext
from ball_observation_contract import measurement_ball
from observation_policy import finite_number, finite_point
from racket_identity import BOX_PADDING_RATIO, feature_identity, valid_box, wrist_gap
from swing_quality_policy import (
    BALL_CONTACT_WINDOW_RADIUS, RACKET_CONTACT_DISTANCE_PX,
    ball_tracking_requires_capture,
)

PHASE_POLICY_VERSION = 'model_phase_labels_v2_source_recovery'
MANUAL_ANCHOR_POLICY_VERSION = 'manual_event_anchors_v2_preserve_reference'
RECOVERY_SUPPORT_SECONDS = 2 / REFERENCE_HZ


def _phase_policy(features):
    qualified = bool(features) and all(f.get('candidate_timing', {}).get('source_time_qualified') for f in features)
    return {'policy_version': PHASE_POLICY_VERSION,
            'basis': 'media_pts' if qualified else 'observation_order_unverified',
            'source_time_qualified': qualified,
            'recovery_support_seconds': RECOVERY_SUPPORT_SECONDS if qualified else None,
            'minimum_recovery_observations': 3,
            'legacy_recovery_observations': 3,
            'accuracy_validated': False, 'coach_eligible': False,
            'semantics': 'candidate_energy_labels_not_independent_phase_truth'}


def _smooth(values: List[float], window: int = 3, times=None) -> List[float]:
    if not values:
        return []
    w = max(1, int(window))
    if w <= 1:
        return list(values)
    out = []
    for idx in range(len(values)):
        lo = (bisect_left(times, times[idx]-SMOOTH_SECONDS-1e-9, 0, idx+1)
              if times is not None else max(0, idx-w+1))
        chunk = sorted(values[lo : idx + 1])
        out.append(chunk[len(chunk) // 2])
    return out


def _kinematic_energy(feature: Dict) -> float:
    signal = feature.get('candidate_motion')
    if isinstance(signal, dict):
        wrist = float(signal.get('wrist_rate') or 0.)
        racket = float(signal.get('racket_rate') or 0.)
        accel = max(0., float(signal.get('wrist_accel') or 0.))
    else:
        wrist = float(feature.get("wrist_speed") or 0.0)
        racket = float(feature.get("racket_speed") or 0.0)
        accel = max(0.0, float(feature.get("wrist_accel") or 0.0))
    return max(wrist, racket * 0.75, accel * 0.6)


def _motion_energy(feature: Dict) -> float:
    contact = float(feature.get("contact_score") or 0.0) * 10.0
    return max(_kinematic_energy(feature), contact)


def _smoothed_motion_energy(features, timing, *, include_contact=True):
    times = [row['timestamp'] for row in features] if timing['source_time_qualified'] else None
    energy = _motion_energy if include_contact else _kinematic_energy
    return _smooth([energy(row) for row in features], window=3, times=times)


def motion_energy_by_frame(features):
    prepared, timing = candidate_timeline(features)
    return dict(zip((row['frame_id'] for row in prepared), _smoothed_motion_energy(prepared, timing)))


def _median_absolute_deviation(values: List[float]) -> float:
    if not values:
        return 0.0
    center = median(values)
    return float(median([abs(value - center) for value in values]))


def _sustained_change(values: List[bool]) -> bool:
    """Allow one noisy sample in the four-frame onset confirmation window."""
    return bool(values) and sum(values) >= max(1, len(values) - 1)


def _timeline_time(features: List[Dict], idx: int, fps: float) -> float:
    timestamp = features[idx].get("timestamp")
    if timestamp is not None:
        return float(timestamp)
    frame_id = features[idx].get("frame_id")
    if frame_id is not None:
        return float(frame_id) / max(float(fps), 1e-6)
    return float(idx) / max(float(fps), 1e-6)


def _first_index_at_or_after(
    features: List[Dict],
    target_time: float,
    fps: float,
    lower: int,
    upper: int,
) -> int:
    for idx in range(max(0, lower), min(len(features) - 1, upper) + 1):
        if _timeline_time(features, idx, fps) >= target_time:
            return idx
    return min(len(features) - 1, upper)


def _last_index_at_or_before(
    features: List[Dict],
    target_time: float,
    fps: float,
    lower: int,
    upper: int,
) -> int:
    result = max(0, lower)
    for idx in range(max(0, lower), min(len(features) - 1, upper) + 1):
        if _timeline_time(features, idx, fps) > target_time:
            break
        result = idx
    return result


def _refine_event_start(
    features: List[Dict],
    energy: List[float],
    search_start_idx: int,
    peak_idx: int,
    fps: float,
    active_energy: float,
) -> Tuple[int, Dict, Optional[int]]:
    """Find the preparation onset after a stable quiet basin.

    A fixed pre-peak window routinely starts after unit turn has already begun.
    This search instead identifies a short, stable ready basin and then requires
    a sustained rise in motion energy or shoulder turn.  If no quiet basin is
    visible, the seam is explicitly marked as a recovery/preparation transition
    rather than inventing a static ready phase.
    """
    search_start_idx = max(0, min(int(search_start_idx), peak_idx))
    peak_time = _timeline_time(features, peak_idx, fps)
    search_end_idx = max(
        search_start_idx,
        _last_index_at_or_before(
            features,
            peak_time - 0.30,
            fps,
            search_start_idx,
            peak_idx - 1,
        ),
    )
    quiet_windows = []
    for window_start in range(search_start_idx, search_end_idx + 1):
        window_end = _first_index_at_or_after(
            features,
            _timeline_time(features, window_start, fps) + 0.16,
            fps,
            window_start,
            search_end_idx,
        )
        window_times = [
            _timeline_time(features, idx, fps)
            for idx in range(window_start, window_end + 1)
        ]
        if (
            window_end > search_end_idx
            or window_end - window_start + 1 < 3
            or window_times[-1] - window_times[0] < 0.12
            or any(
                later - earlier > max(0.12, 2.5 / fps)
                for earlier, later in zip(window_times, window_times[1:])
            )
        ):
            continue
        values = [float(value) for value in energy[window_start : window_end + 1]]
        quiet_windows.append(
            {
                "start": window_start,
                "end": window_end,
                "median": float(median(values)),
                "mad": _median_absolute_deviation(values),
            }
        )

    if not quiet_windows:
        start_idx = search_start_idx
        evidence = {
            "mode": "recovery_ready_transition",
            "confidence": "low",
            "reason": "insufficient_pre_peak_window",
            "search_start_frame": int(features[search_start_idx]["frame_id"]),
            "search_end_frame": int(features[search_end_idx]["frame_id"]),
        }
        return start_idx, evidence, start_idx

    best_median = min(window["median"] for window in quiet_windows)
    near_best_tolerance = max(1.0, best_median * 0.18)
    stable_windows = [
        window
        for window in quiet_windows
        if window["median"] <= best_median + near_best_tolerance
        and window["mad"] <= max(1.5, window["median"] * 0.30)
    ]
    quiet = stable_windows[0] if stable_windows else min(
        quiet_windows,
        key=lambda window: (window["median"], window["mad"], window["start"]),
    )
    quiet_start = int(quiet["start"])
    quiet_end = int(quiet["end"])
    quiet_is_confident = bool(stable_windows) and quiet["median"] <= max(
        float(active_energy) * 1.8,
        float(active_energy) + 3.0,
    )

    shoulder_values = [
        float(features[idx]["shoulder_turn_deg"])
        for idx in range(quiet_start, quiet_end + 1)
        if features[idx].get("shoulder_turn_deg") is not None
    ]
    shoulder_baseline = float(median(shoulder_values)) if shoulder_values else None
    shoulder_mad = _median_absolute_deviation(shoulder_values)
    shoulder_threshold = max(4.0, shoulder_mad * 3.0)
    energy_threshold = float(quiet["median"]) + max(2.5, float(quiet["mad"]) * 2.0)

    onset_idx = None
    onset_signal = "none"
    onset_search_end_idx = max(search_end_idx, peak_idx - 1)
    for idx in range(quiet_start, onset_search_end_idx + 1):
        horizon_end = _first_index_at_or_after(
            features,
            _timeline_time(features, idx, fps) + 0.16,
            fps,
            idx,
            onset_search_end_idx,
        )
        horizon = list(range(idx, min(onset_search_end_idx, horizon_end) + 1))
        if len(horizon) < 3:
            break
        horizon_times = [_timeline_time(features, pos, fps) for pos in horizon]
        if any(
            later - earlier > max(0.12, 2.5 / fps)
            for earlier, later in zip(horizon_times, horizon_times[1:])
        ):
            continue
        energy_rise = _sustained_change(
            [float(energy[pos]) >= energy_threshold for pos in horizon]
        )
        shoulder_rise = False
        if shoulder_baseline is not None:
            shoulder_rise = _sustained_change(
                [
                    features[pos].get("shoulder_turn_deg") is not None
                    and abs(float(features[pos]["shoulder_turn_deg"]) - shoulder_baseline)
                    >= shoulder_threshold
                    for pos in horizon
                ]
            )
        if energy_rise or shoulder_rise:
            onset_idx = idx
            onset_signal = (
                "energy_and_shoulder"
                if energy_rise and shoulder_rise
                else "energy"
                if energy_rise
                else "shoulder"
            )
            break

    if onset_idx is None:
        onset_idx = quiet_end + 1
        onset_signal = "quiet_basin_end"
        quiet_is_confident = False
    mode = "quiet_onset" if quiet_is_confident else "recovery_ready_transition"
    start_idx = max(search_start_idx, min(peak_idx - 1, onset_idx - 1))
    transition_end_idx = start_idx if mode == "recovery_ready_transition" else None
    confidence = (
        "high"
        if quiet_is_confident and onset_signal == "energy_and_shoulder"
        else "medium"
        if quiet_is_confident
        else "low"
    )
    evidence = {
        "mode": mode,
        "confidence": confidence,
        "onset_signal": onset_signal,
        "search_start_frame": int(features[search_start_idx]["frame_id"]),
        "search_end_frame": int(features[search_end_idx]["frame_id"]),
        "quiet_start_frame": int(features[quiet_start]["frame_id"]),
        "quiet_end_frame": int(features[quiet_end]["frame_id"]),
        "onset_frame": int(features[onset_idx]["frame_id"]),
        "energy_baseline": round(float(quiet["median"]), 4),
        "energy_mad": round(float(quiet["mad"]), 4),
        "energy_onset_threshold": round(energy_threshold, 4),
        "shoulder_turn_baseline_deg": (
            round(shoulder_baseline, 4) if shoulder_baseline is not None else None
        ),
        "shoulder_turn_onset_threshold_deg": (
            round(shoulder_threshold, 4) if shoulder_baseline is not None else None
        ),
    }
    return start_idx, evidence, transition_end_idx


def _estimate_fps(features: List[Dict]) -> Optional[float]:
    timestamps = [float(f["timestamp"]) for f in features if f.get("timestamp") is not None]
    if len(timestamps) < 8:
        return None
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
    if not deltas:
        return None
    frame_delta = median(deltas)
    if frame_delta <= 0:
        return None
    return 1.0 / frame_delta


def _robust_peak_floor(energy: List[float], min_peak_energy: float) -> float:
    center = median(energy)
    deviations = [abs(v - center) for v in energy]
    mad = median(deviations) if deviations else 0.0
    return max(float(min_peak_energy), float(center + mad * 3.0))


def _peak_quality(feature: Dict, energy_value: float) -> float:
    quality = float(energy_value)
    if feature.get("ball") is not None:
        quality += 30.0
    if feature.get("racket_center") is not None:
        quality += 20.0
    if feature.get("raw_swing_type") in {"Backhand", "Two-Handed Backhand"}:
        quality += 45.0
    return quality


def _local_peak_candidates(
    features: List[Dict],
    energy: List[float],
    peak_floor: float,
    edge_margin_seconds: float,
    fps: float,
) -> List[Tuple[int, float]]:
    candidates = []
    first_time = _timeline_time(features, 0, fps)
    last_time = _timeline_time(features, len(features) - 1, fps)
    for idx in range(1, len(energy) - 1):
        current_time = _timeline_time(features, idx, fps)
        if (
            current_time - first_time < edge_margin_seconds
            or last_time - current_time < edge_margin_seconds
        ):
            continue
        if energy[idx] >= peak_floor and energy[idx] >= energy[idx - 1] and energy[idx] >= energy[idx + 1]:
            candidates.append((idx, _peak_quality(features[idx], energy[idx])))
    return candidates


def _select_peak_indices(
    candidates: List[Tuple[int, float]],
    peak_min_distance: float,
    positions: Optional[Dict[int, float]] = None,
) -> List[int]:
    if not candidates:
        return []

    # Use quality-ordered non-maximum suppression. Grouping candidates by the
    # distance to the previous candidate creates transitive chains: a sequence
    # of weak intermediate peaks can join two genuinely separate swings and
    # suppress the later one for the lifetime of the realtime rolling window.
    selected = []
    for peak_idx, _quality in sorted(candidates, key=lambda item: item[1], reverse=True):
        peak_position = positions.get(peak_idx, float(peak_idx)) if positions else float(peak_idx)
        if all(
            abs(
                peak_position
                - (positions.get(kept_idx, float(kept_idx)) if positions else float(kept_idx))
            )
            > peak_min_distance
            for kept_idx in selected
        ):
            selected.append(peak_idx)
    return sorted(selected)


def _peak_event_ranges(
    features: List[Dict],
    peak_indices: List[int],
    fps: float,
) -> List[Tuple[int, int, int]]:
    ranges = []
    for pos, peak_idx in enumerate(peak_indices):
        peak_time = _timeline_time(features, peak_idx, fps)
        prev_boundary = _first_index_at_or_after(
            features,
            peak_time - 1.80,
            fps,
            0,
            peak_idx,
        )
        next_boundary = _last_index_at_or_before(
            features,
            peak_time + 1.25,
            fps,
            peak_idx,
            len(features) - 1,
        )
        if pos > 0:
            previous_peak_time = _timeline_time(features, peak_indices[pos - 1], fps)
            prev_boundary = max(
                prev_boundary,
                _first_index_at_or_after(
                    features,
                    previous_peak_time + 0.45,
                    fps,
                    peak_indices[pos - 1] + 1,
                    peak_idx,
                ),
            )
        if pos + 1 < len(peak_indices):
            next_peak_time = _timeline_time(features, peak_indices[pos + 1], fps)
            next_boundary = min(
                next_boundary,
                _last_index_at_or_before(
                    features,
                    (peak_time + next_peak_time) / 2.0,
                    fps,
                    peak_idx,
                    peak_indices[pos + 1] - 1,
                ),
            )
        ranges.append((prev_boundary, next_boundary, peak_idx))
    return ranges


def _phase_reference_energy(energy: List[float], start_idx: int, end_idx: int) -> float:
    values = sorted(float(value) for value in energy[start_idx : end_idx + 1])
    if not values:
        return 1.0
    return max(1.0, values[int(round((len(values) - 1) * 0.90))])


def _phase_counts(
    features: List[Dict],
    energy: List[float],
    start_idx: int,
    end_idx: int,
    contact_idx: int,
    transition_end_idx: Optional[int] = None,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    phases = {}
    frame_phases = {}
    reference_energy = _phase_reference_energy(energy, start_idx, end_idx)
    ready_threshold = reference_energy * 0.25
    forward_threshold = reference_energy * 0.78
    motion_started = False
    forward_started = False
    recovered = False
    source_timed = _phase_policy(features)['source_time_qualified']
    times = [f['timestamp'] for f in features] if source_timed else None
    for idx in range(start_idx, end_idx + 1):
        feature = features[idx]
        energy_value = float(energy[idx])
        if transition_end_idx is not None and idx <= transition_end_idx:
            phase = "recovery_ready_transition"
        elif idx == contact_idx and float(feature.get("contact_score") or 0.0) >= 0.35:
            phase = "contact_candidate"
        elif idx < contact_idx:
            if forward_started or energy_value >= forward_threshold:
                forward_started = True
                motion_started = True
                phase = "forward_swing"
            elif motion_started or energy_value >= ready_threshold:
                motion_started = True
                phase = "backswing"
            else:
                phase = "ready"
        elif idx == contact_idx:
            phase = "forward_swing"
        else:
            if not recovered:
                stop = (bisect_left(times, times[idx]+RECOVERY_SUPPORT_SECONDS-1e-9, idx, end_idx+1)
                        if source_timed else idx+2)
                recovery_horizon = energy[idx:stop+1] if stop <= end_idx else []
                continuous = stop <= end_idx and (not source_timed or all(
                    features[j+1]['frame_id'] == features[j]['frame_id']+1
                    for j in range(idx, stop)))
                recovered = continuous and len(recovery_horizon) >= 3 and all(
                    float(value) < ready_threshold for value in recovery_horizon
                )
            phase = "ready" if recovered else "follow_through"
        phases[phase] = phases.get(phase, 0) + 1
        frame_phases[feature["frame_id"]] = phase
    return phases, frame_phases


def _evaluate_swing_kinematic_bounds(
    features: List[Dict],
    start_idx: int,
    end_idx: int,
    dominant_hand: str = "right",
) -> Tuple[float, Optional[float]]:
    """Calculate absolute 2D wrist displacement and arm extension dynamic range.

    Returns:
        (wrist_sweep_px, arm_extension_range_deg)
        where arm_extension_range_deg is None if arm extension was not tracked.
    """
    wrist_name = f"{dominant_hand}_wrist"
    shoulder_name = f"{dominant_hand}_shoulder"

    xs, ys = [], []
    dists = []
    arm_exts = []

    for idx in range(start_idx, end_idx + 1):
        f = features[idx]
        w = f.get("wrist")
        if w is None:
            pose = f.get("pose") or {}
            w = pose.get(wrist_name)
        if w is not None and len(w) >= 2:
            xs.append(w[0])
            ys.append(w[1])

        # Track arm extension angle in degrees
        ext = f.get("arm_extension_deg")
        if ext is not None:
            arm_exts.append(float(ext))
        else:
            # Fallback to direct 2D distance between shoulder and wrist
            pose = f.get("pose") or {}
            rs = pose.get(shoulder_name)
            if w is not None and rs is not None and len(w) >= 2 and len(rs) >= 2:
                dists.append(math.hypot(w[0] - rs[0], w[1] - rs[1]))

    if len(xs) < 2:
        return 0.0, None

    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    wrist_sweep = math.hypot(dx, dy)

    if len(arm_exts) >= 4:
        arm_range = max(arm_exts) - min(arm_exts)
    elif len(dists) >= 4:
        arm_range = max(dists) - min(dists)
    else:
        arm_range = None

    return wrist_sweep, arm_range


def _observed_review_racket(row):
    """Only a current measurement with a hand-supported detector box may anchor review."""
    support = row.get("racket_support_box")
    point = finite_point(row.get("racket_measurement_point"))
    wrist = finite_point(row.get("wrist"))
    if (point is None or wrist is None or row.get("racket_center_source") != "detected"
            or not isinstance(support, dict) or type(support.get("source_frame_id")) is not int
            or support["source_frame_id"] != row["frame_id"] or not valid_box(support.get("box"))):
        return None
    box = support["box"]
    padding = BOX_PADDING_RATIO * math.dist(box[:2], box[2:])
    if max(wrist_gap(box, [wrist]), wrist_gap(box, [point])) > padding:
        return None
    identity = feature_identity(row), support.get("source"), support.get("track_id")
    return point, box, identity


def _racket_review_anchor(window):
    """Locate an unknown hit for review without creating a ball or a contact score.

    A corrected racket track can lose a false peak and leave follow-through as
    the strongest motion. Consider only one short gap with a reversal of the
    observed ball direction and consecutive front-racket support in the gap.
    """
    if not window.qualified or list(window.by_id) != window.ids:
        return None
    rows, times = window.by_id, window.times
    balls = {}
    for fid, row in rows.items():
        if not isinstance(row.get("ball_observation"), dict):
            return None
        ball, provenance = measurement_ball(row)
        if provenance == "fresh_model_observation":
            # Do not re-anchor a real contact even at a rounded zero score.
            distance = finite_number(row.get("ball_racket_distance"))
            if distance is not None and distance <= RACKET_CONTACT_DISTANCE_PX:
                return None
            balls[fid] = ball
    observed = list(balls)
    radius = BALL_CONTACT_WINDOW_RADIUS / REFERENCE_HZ
    proposals = []
    for left, right in zip(observed, observed[1:]):
        if (not 2 <= right-left-1 <= BALL_CONTACT_WINDOW_RADIUS
                or left-1 not in balls or right+1 not in balls):
            continue
        gap = range(left+1, right)
        if (any(i not in times or times[i]-times[i-1] > SMOOTH_SECONDS
                for i in range(left, right+2))
                or any(rows[i].get("ball") is not None for i in gap)):
            continue
        a, b, c, d = (balls[i] for i in (left-1, left, right, right+1))
        if sum((y-x)*(v-u) for x, y, u, v in zip(a, b, c, d)) >= 0:
            continue
        rackets = {i: _observed_review_racket(rows[i]) for i in gap}
        ranked = []
        for i, racket in rackets.items():
            if not racket or max(times[i]-times[left], times[right]-times[i]) > radius:
                continue
            point, box, identity = racket
            neighbors = [j for j in (i-1, i+1) if rackets.get(j) and rackets[j][2] == identity
                         and wrist_gap(box, [rackets[j][0]]) == 0]
            if not neighbors:
                continue
            if max(wrist_gap(box, [b]), wrist_gap(box, [c])) > RACKET_CONTACT_DISTANCE_PX:
                continue
            before, after = math.dist(point, b), math.dist(point, c)
            if before < math.dist(point, a) and after < math.dist(point, d):
                ranked.append((max(before, after), i, neighbors))
        ranked.sort()
        if ranked:
            if len(ranked) > 1 and math.isclose(ranked[0][0], ranked[1][0]):
                return None
            _, fid, neighbors = ranked[0]
            proposals.append({"review_frame_id": fid, "racket_frame_ids": sorted([fid] + neighbors),
                              "observed_ball_frame_ids": [left-1, left, right, right+1],
                              "missing_ball_frame_ids": list(gap), "measurement_eligible": False})
    return proposals[0] if len(proposals) == 1 else None


def _best_contact_frame(features: List[Dict], start_idx: int, end_idx: int,
                        peak_idx: int, evidence: Optional[Dict] = None) -> int:
    event_features = features[start_idx : end_idx + 1]
    windows = MetricWindowContext(event_features)
    scored = [f for f in event_features
              if type(f.get('contact_score')) in (int, float)
              and math.isfinite(f['contact_score']) and f['contact_score'] > 0]
    peak_frame = int(features[peak_idx]["frame_id"])
    qualified = windows.qualified and peak_frame in windows.times
    def distance(feature):
        fid = int(feature['frame_id'])
        return abs(windows.times[fid] - windows.times[peak_frame]) if qualified else abs(fid - peak_frame)
    best = max(scored, key=lambda f: (float(f['contact_score']), -distance(f))) if scored else None
    review = _racket_review_anchor(windows) if qualified and not best else None
    selected = int(best['frame_id']) if best else (review['review_frame_id'] if review else peak_frame)
    if evidence is not None:
        fallback = 'unconfirmed_racket_review_inside_ball_gap' if review else 'no_positive_contact_score_using_motion_peak_candidate'
        evidence.update(policy_version='contact_candidate_selection_v3_front_racket',
            source_time_qualified=qualified,
            tie_break_basis='media_pts' if qualified else 'source_frame_offsets_unverified',
            tie_break_semantics=('minimize_worst_distance_to_observed_ball_endpoints' if review
                                 else 'nearest_motion_peak_among_equal_candidate_scores'),
            selected_source_frame_id=selected, peak_source_frame_id=peak_frame,
            selected_score=best['contact_score'] if best else None,
            tied_candidate_frame_ids=[f['frame_id'] for f in scored
                if best and f['contact_score'] == best['contact_score']],
            reasons=list(windows.reasons) + ([] if qualified else ['candidate_window_time_unverified'])
                + ([] if best else [fallback]),
            accuracy_validated=False, sensor_exposure_verified=False, coach_eligible=False)
        if review:
            evidence['racket_gap_review'] = review
    return selected


def _event_quality_flags(features: List[Dict], start_idx: int, end_idx: int, classification: Dict, contact_frame: int) -> Dict:
    event_features = features[start_idx : end_idx + 1]
    total = max(1, len(event_features))
    pose_frames = sum(1 for f in event_features if f.get("has_pose"))
    ball_frames = sum(1 for f in event_features if f.get("ball") is not None)
    racket_frames = sum(1 for f in event_features if f.get("racket_center") is not None)
    diagnostic_counts = {}
    continuity_disabled = 0
    for feature in event_features:
        diagnostics = feature.get("detection_diagnostics") or {}
        for key, value in (diagnostics.get("rejections") or {}).items():
            diagnostic_counts[key] = diagnostic_counts.get(key, 0) + int(value or 0)
        if diagnostics.get("continuity_disabled"):
            continuity_disabled += 1

    evidence = classification.get("evidence") or {}
    warnings = []
    ball_ratio = ball_frames / total
    racket_ratio = racket_frames / total
    pose_ratio = pose_frames / total
    contact_feature = next((f for f in event_features if int(f.get('frame_id', -1)) == contact_frame), None)
    source_timed = bool(contact_feature and contact_feature.get('candidate_timing', {}).get('source_time_qualified'))
    radius_seconds = BALL_CONTACT_WINDOW_RADIUS / REFERENCE_HZ
    if contact_feature is None:
        contact_window = []
    elif source_timed:
        contact_window = [f for f in event_features
                          if abs(f['timestamp']-contact_feature['timestamp']) <= radius_seconds+1e-9]
    else:
        contact_window = [f for f in event_features
                          if abs(int(f['frame_id'])-int(contact_frame)) <= BALL_CONTACT_WINDOW_RADIUS]
    contact_window_ball_frames = sum(
        1 for feature in contact_window if feature.get("ball") is not None
    )
    contact_window_ratio = contact_window_ball_frames / max(
        1,
        len(contact_window),
    )
    ball_quality = {
        "ball_frame_ratio": ball_ratio,
        "ball_contact_window_ratio": contact_window_ratio,
        "ball_contact_window_frames": len(contact_window),
        "ball_contact_window_detection_frames": contact_window_ball_frames,
        "ball_contact_window_basis": 'unavailable' if contact_feature is None else ('media_pts' if source_timed else 'source_frame_identity_heuristic'),
        "ball_contact_window_reasons": ['contact_anchor_observation_missing'] if contact_feature is None else [],
        "ball_contact_window_seconds": [-radius_seconds, radius_seconds] if source_timed else None,
        "ball_contact_window_frame_ids": [int(f['frame_id']) for f in contact_window],
        "ball_contact_window_coverage_semantics": 'ratio_among_retained_observations_not_time_coverage',
    }
    if ball_tracking_requires_capture(ball_quality):
        warnings.append("ball_track_gaps")
    if racket_ratio < 0.65:
        warnings.append("racket_track_gaps")
    if pose_ratio < 0.90:
        warnings.append("pose_gaps")
    classification_context = evidence.get("classification_context") or {}
    camera_context = classification_context.get("camera") or {}
    if camera_context.get("view") in {"unknown", "side_or_uncertain"}:
        warnings.append("camera_view_uncertain")
    if diagnostic_counts.get("static_hard_mask", 0) > 0:
        warnings.append("static_ball_mask_in_event")
    if diagnostic_counts.get("upper_mirror_unsupported", 0) > 0:
        warnings.append("mirror_ball_rejection_in_event")
    if continuity_disabled > 0:
        warnings.append("ball_continuity_disabled")
    midpoint_frame = int(features[start_idx + max(0, min(end_idx - start_idx, (end_idx - start_idx) // 2))]["frame_id"])
    contact_feature = next((f for f in event_features if int(f.get("frame_id", -1)) == contact_frame), None)
    has_contact_evidence = (
        (contact_feature is not None and float(contact_feature.get("contact_score") or 0.0) > 0.0)
        or contact_window_ball_frames >= 2
    )
    classification_context = evidence.get("classification_context") or {}
    contact_analysis = classification_context.get("contact_analysis") or {}
    if contact_analysis.get("is_valid_contact"):
        has_contact_evidence = True

    if contact_frame == midpoint_frame and not has_contact_evidence:
        warnings.append("contact_frame_needs_review")



    return {
        "pose_frame_ratio": round(pose_ratio, 4),
        "ball_frame_ratio": round(ball_ratio, 4),
        "ball_contact_window_ratio": round(contact_window_ratio, 4),
        "ball_contact_window_frames": len(contact_window),
        "ball_contact_window_detection_frames": contact_window_ball_frames,
        "racket_frame_ratio": round(racket_ratio, 4),
        "ball_contact_window_basis": ball_quality['ball_contact_window_basis'],
        "ball_contact_window_reasons": ball_quality['ball_contact_window_reasons'],
        "ball_contact_window_seconds": [-radius_seconds, radius_seconds] if source_timed else None,
        "ball_contact_window_frame_ids": [int(f['frame_id']) for f in contact_window],
        "ball_contact_window_coverage_semantics": 'ratio_among_retained_observations_not_time_coverage',
        "diagnostic_rejection_counts": dict(sorted(diagnostic_counts.items())),
        "continuity_disabled_frames": int(continuity_disabled),
        "warnings": sorted(set(warnings)),
        "review_recommended": bool(warnings),
    }


def summarize_manual_event_range(
    features: List[Dict],
    start_frame: int,
    contact_frame: int,
    end_frame: int,
    classification_evidence: Optional[Dict] = None,
) -> Dict:
    """Rebuild range-dependent evidence for one human-confirmed event.

    Manual review may change the temporal boundaries without rerunning event
    segmentation.  This public seam keeps quality and phase aggregation inside
    the segmenter instead of duplicating its thresholds in the review workflow.
    """
    if not features:
        raise ValueError("Cannot summarize a manual event without frame features")
    features, timing = candidate_timeline(features)

    if any(type(fid) is not int or fid < 0 for fid in (start_frame, contact_frame, end_frame)):
        raise ValueError('Manual anchors must be nonnegative integer source identities')
    if not start_frame <= contact_frame <= end_frame:
        raise ValueError("Manual event must satisfy start <= contact <= end")

    indices = [
        index
        for index, feature in enumerate(features)
        if start_frame <= int(feature.get("frame_id", -1)) <= end_frame
    ]
    if not indices:
        raise ValueError("Manual event range does not contain any frame features")
    start_idx, end_idx = indices[0], indices[-1]
    requested = {'start_frame':start_frame, 'contact_frame':contact_frame, 'end_frame':end_frame}
    anchors = {}
    for key, fid in requested.items():
        matches = [idx for idx in indices if features[idx]['frame_id'] == fid]
        anchors[key] = {'source_frame_id':fid, 'record_count':len(matches),
                        'status':'observed' if len(matches)==1 else ('missing' if not matches else 'ambiguous')}
    contacts = [idx for idx in indices if features[idx]['frame_id'] == contact_frame]
    contact_idx = contacts[0] if len(contacts)==1 else None
    energy = _smoothed_motion_energy(features, timing)
    peak_idx = max(indices, key=lambda index: float(energy[index]))
    classification = {
        "evidence": dict(classification_evidence or {}),
    }
    quality_flags = _event_quality_flags(
        features,
        start_idx,
        end_idx,
        classification,
        contact_frame,
    )
    phase_counts, frame_phases = _phase_counts(
        features,
        energy,
        start_idx,
        end_idx,
        contact_idx,
    ) if contact_idx is not None else ({}, {})
    anchor_reasons = [f'manual_{key}_{anchor["status"]}' for key, anchor in anchors.items()
                      if anchor['status'] != 'observed']
    quality_flags['warnings'].extend(anchor_reasons)
    phase_evidence = _phase_policy(features)
    if contact_idx is None:
        phase_evidence.update(status='unavailable', reasons=['manual_contact_observation_missing_or_ambiguous'])
    return {
        **requested,
        "duration_frames": end_frame-start_frame+1,
        "peak_frame": int(features[peak_idx]["frame_id"]),
        "peak_energy": round(float(energy[peak_idx]), 4),
        "quality_flags": quality_flags,
        "candidate_timing": timing,
        "manual_anchor_evidence": {'policy_version':MANUAL_ANCHOR_POLICY_VERSION,
            'anchors':anchors, 'reasons':anchor_reasons,
            'observed_frame_count':len(indices),
            'observed_source_frame_ids':[features[idx]['frame_id'] for idx in indices],
            'duration_frame_semantics':'inclusive_requested_source_id_span_not_observation_count',
            'reference_semantics':'human_annotation_preserved_not_sensor_or_geometry_confirmation'},
        "phase_evidence": phase_evidence,
        "phase_counts": dict(sorted(phase_counts.items())),
        "frame_phases": {
            str(frame_id): phase
            for frame_id, phase in sorted(frame_phases.items())
        },
    }


def _classify_impact_event(
    features: List[Dict],
    start_idx: int,
    end_idx: int,
    contact_idx: int,
    fps: float,
) -> Dict:
    """Classify from late preparation through impact, excluding recovery.

    Ready and follow-through frames often put both hands close together.  They
    are useful for segmentation but are misleading swing-side evidence, so the
    classifier receives only the impact-centred window.
    """
    contact_time = _timeline_time(features, contact_idx, fps)
    core_start = max(
        start_idx,
        _first_index_at_or_after(
            features,
            contact_time - 0.56,
            fps,
            start_idx,
            contact_idx,
        ),
    )
    core_end = min(
        end_idx,
        _last_index_at_or_before(
            features,
            contact_time + 0.12,
            fps,
            contact_idx,
            end_idx,
        ),
    )
    classification = classify_swing_event(
        features[core_start : core_end + 1],
        contact_frame=int(features[contact_idx]["frame_id"]),
    )
    classification["evidence"]["core_start_frame"] = int(features[core_start]["frame_id"])
    classification["evidence"]["core_end_frame"] = int(features[core_end]["frame_id"])
    classification["evidence"]["classification_anchor_frame"] = int(
        features[contact_idx]["frame_id"]
    )
    return classification


def _segment_by_peaks(
    features: List[Dict],
    energy: List[float],
    active_motion: List[bool],
    min_peak_energy: float,
    active_energy: float,
    min_event_frames: int,
    min_event_gap: int,
    fps: float,
    min_wrist_sweep: float = 0.0,
    min_arm_extension_range: float = 0.0,
    dominant_hand: str = "right",
) -> Optional[Dict]:
    source_timed = features[0].get('candidate_timing', {}).get('source_time_qualified', False)
    if (source_timed and (len(features) < max(3, min_event_frames)
                         or features[-1]['timestamp']-features[0]['timestamp'] < 2.4)):
        return None
    if not source_timed and len(features) < 60:
        return None

    # A step with suspect PTS has observation-order units. Keep it as a
    # candidate cue, but never use it to set a rate threshold for the clip.
    reference = [value for value, row in zip(energy, features)
                 if not source_timed or not (row.get('candidate_motion') or {}).get('interval_exclusion')]
    peak_floor = _robust_peak_floor(reference or energy, min_peak_energy)
    peak_min_distance_seconds = max(float(min_event_gap) / REFERENCE_HZ, 1.6)
    edge_margin_seconds = max(float(min_event_frames) / REFERENCE_HZ, 0.35)
    candidates = _local_peak_candidates(
        features,
        energy,
        peak_floor,
        edge_margin_seconds,
        fps,
    )
    positions = {
        idx: _timeline_time(features, idx, fps)
        for idx, _quality in candidates
    }
    peak_indices = _select_peak_indices(
        candidates,
        peak_min_distance_seconds,
        positions=positions,
    )
    if not peak_indices:
        return None

    events = []
    frame_to_event = {}
    frame_phases = {}
    refined_ranges = []
    broad_ranges = _peak_event_ranges(features, peak_indices, fps)
    for search_start_idx, end_idx, peak_idx in broad_ranges:
        start_idx, boundary_evidence, transition_end_idx = _refine_event_start(
            features,
            energy,
            search_start_idx,
            peak_idx,
            fps,
            active_energy,
        )
        refined_ranges.append(
            (start_idx, end_idx, peak_idx, boundary_evidence, transition_end_idx)
        )

    for range_pos, (
        start_idx,
        end_idx,
        peak_idx,
        boundary_evidence,
        transition_end_idx,
    ) in enumerate(refined_ranges):
        if range_pos + 1 < len(refined_ranges):
            end_idx = min(end_idx, refined_ranges[range_pos + 1][0] - 1)
        if (end_idx - start_idx + 1) < min_event_frames:
            continue
        peak_energy = max(energy[start_idx : end_idx + 1])
        if peak_energy < min_peak_energy or not any(active_motion[start_idx : end_idx + 1]):
            continue
        if min_wrist_sweep > 0.0 or min_arm_extension_range > 0.0:
            sweep, arm_range = _evaluate_swing_kinematic_bounds(
                features, start_idx, end_idx, dominant_hand=dominant_hand
            )
            if min_wrist_sweep > 0.0 and sweep > 0.0 and sweep < min_wrist_sweep:
                continue
            if min_arm_extension_range > 0.0 and arm_range is not None and arm_range < min_arm_extension_range:
                continue
        event_id = len(events) + 1
        contact_selection = {}
        contact_frame = _best_contact_frame(features, start_idx, end_idx, peak_idx, contact_selection)
        contact_idx = next(
            (
                idx
                for idx in range(start_idx, end_idx + 1)
                if int(features[idx]["frame_id"]) == int(contact_frame)
            ),
            peak_idx,
        )
        classification = _classify_impact_event(
            features,
            start_idx,
            end_idx,
            contact_idx,
            fps,
        )
        classification["evidence"]["start_boundary"] = boundary_evidence
        classification['evidence']['contact_anchor_selection'] = contact_selection
        quality_flags = _event_quality_flags(features, start_idx, end_idx, classification, contact_frame)
        phase_counts, event_frame_phases = _phase_counts(
            features,
            energy,
            start_idx,
            end_idx,
            contact_idx,
            transition_end_idx=transition_end_idx,
        )
        for idx in range(start_idx, end_idx + 1):
            frame_to_event[features[idx]["frame_id"]] = event_id
        frame_phases.update(event_frame_phases)
        events.append(
            {
                "event_id": event_id,
                "start_frame": int(features[start_idx]["frame_id"]),
                "end_frame": int(features[end_idx]["frame_id"]),
                "duration_frames": int(end_idx - start_idx + 1),
                "peak_frame": int(features[peak_idx]["frame_id"]),
                "contact_frame": contact_frame,
                "peak_energy": round(float(peak_energy), 4),
                "stroke_type": classification["stroke_type"],
                "confidence": classification["confidence"],
                "is_shadow_swing": bool(classification.get("is_shadow_swing", False)),
                "contact_status": classification.get("contact_status", "unknown"),
                "evidence": classification["evidence"],
                "quality_flags": quality_flags,
                "phase_counts": dict(sorted(phase_counts.items())),
            }
        )

    if not events:
        return None
    return _build_result(features, energy, events, frame_to_event, frame_phases)


def _build_result(features: List[Dict], energy: List[float], events: List[Dict], frame_to_event: Dict[int, int], frame_phases: Optional[Dict[int, str]] = None) -> Dict:
    frame_trace = []
    frame_phases = frame_phases or {}
    for event in events:
        event['phase_evidence'] = _phase_policy(features)
    for idx, feature in enumerate(features):
        event_id = frame_to_event.get(feature["frame_id"])
        phase = (
            frame_phases.get(feature["frame_id"], "ready")
            if event_id is not None
            else "ready"
        )
        frame_trace.append(
            {
                "frame": int(feature["frame_id"]),
                "event_id": event_id,
                "phase": phase,
                "motion_energy": round(float(energy[idx]), 4),
                "raw_swing_type": feature.get("raw_swing_type"),
                "wrist_speed": feature.get("wrist_speed"),
                "racket_speed": feature.get("racket_speed"),
                "ball_racket_distance": feature.get("ball_racket_distance"),
                "contact_score": feature.get("contact_score"),
                "two_hand_distance": feature.get("two_hand_distance"),
                "candidate_timestamp_seconds": feature.get('timestamp'),
                "candidate_time_basis": feature.get('candidate_timing', {}).get('basis'),
                "candidate_motion": feature.get('candidate_motion'),
            }
        )
    return {"events": events, "frame_trace": frame_trace}


def segment_swing_events(
    features: List[Dict],
    min_peak_energy: float = 9.0,
    active_energy: float = 5.5,
    min_event_frames: int = 8,
    max_internal_gap: int = 3,
    min_event_gap: int = 18,
    min_wrist_sweep: float = 0.0,
    min_arm_extension_range: float = 0.0,
    dominant_hand: str = "right",
) -> Dict:
    """Segment complete swing events from frame features.

    The algorithm first finds broad motion islands, then merges nearby islands
    that are likely the same swing's follow-through/recovery.
    """
    if not features:
        _, timing = candidate_timeline(features)
        return attach_candidate_timing({'events': [], 'frame_trace': []}, timing)

    features, timing = candidate_timeline(features)
    source_timed = timing['source_time_qualified']
    times = [f['timestamp'] for f in features]
    energy = _smoothed_motion_energy(features, timing)
    # Require independent wrist or racket motion within each candidate range.
    active_motion = [
        value >= active_energy
        for value in _smoothed_motion_energy(features, timing, include_contact=False)
    ]
    fps = _estimate_fps(features)
    if fps:
        peak_result = _segment_by_peaks(
            features,
            energy,
            active_motion,
            min_peak_energy,
            active_energy,
            min_event_frames,
            min_event_gap,
            fps,
            min_wrist_sweep=min_wrist_sweep,
            min_arm_extension_range=min_arm_extension_range,
            dominant_hand=dominant_hand,
        )
        if peak_result is not None:
            return attach_candidate_timing(peak_result, timing)

    active = [e >= active_energy for e in energy]

    islands = []
    start = None
    gap = 0
    last_active = None
    for idx, is_active in enumerate(active):
        if is_active:
            if start is None:
                start = idx
            gap = 0
            last_active = idx
        elif start is not None:
            gap += 1
            gap_exceeded = (times[idx]-times[last_active] > max_internal_gap/REFERENCE_HZ+1e-9
                            if source_timed else gap > max_internal_gap)
            if gap_exceeded:
                islands.append((start, idx - gap))
                start = None
                gap = 0
    if start is not None:
        islands.append((start, len(features) - 1))

    merged = []
    for island in islands:
        if not merged:
            merged.append(list(island))
            continue
        prev = merged[-1]
        merge = (times[island[0]]-times[prev[1]] <= min_event_gap/REFERENCE_HZ+1e-9
                 if source_timed else island[0]-prev[1] <= min_event_gap)
        if merge:
            prev[1] = island[1]
        else:
            merged.append(list(island))

    events = []
    frame_to_event = {}
    frame_phases = {}
    for start_idx, end_idx in merged:
        segment_energy = energy[start_idx : end_idx + 1]
        peak_energy = max(segment_energy) if segment_energy else 0.0
        if (
            (end_idx - start_idx + 1) < min_event_frames
            or peak_energy < min_peak_energy
            or not any(active_motion[start_idx : end_idx + 1])
        ):
            continue
        if min_wrist_sweep > 0.0 or min_arm_extension_range > 0.0:
            sweep, arm_range = _evaluate_swing_kinematic_bounds(
                features, start_idx, end_idx, dominant_hand=dominant_hand
            )
            if min_wrist_sweep > 0.0 and sweep > 0.0 and sweep < min_wrist_sweep:
                continue
            if min_arm_extension_range > 0.0 and arm_range is not None and arm_range < min_arm_extension_range:
                continue

        event_id = len(events) + 1
        peak_rel = segment_energy.index(peak_energy) if segment_energy else 0
        peak_idx = start_idx + peak_rel
        contact_selection = {}
        contact_frame = _best_contact_frame(features, start_idx, end_idx, peak_idx, contact_selection)
        contact_idx = next(
            (
                idx
                for idx in range(start_idx, end_idx + 1)
                if int(features[idx]["frame_id"]) == int(contact_frame)
            ),
            peak_idx,
        )
        classification = _classify_impact_event(
            features,
            start_idx,
            end_idx,
            contact_idx,
            fps or 25.0,
        )
        classification["evidence"]["start_boundary"] = {
            "mode": "active_island",
            "confidence": "medium",
            "onset_frame": int(features[start_idx]["frame_id"]),
        }
        classification['evidence']['contact_anchor_selection'] = contact_selection
        quality_flags = _event_quality_flags(features, start_idx, end_idx, classification, contact_frame)
        phase_counts, event_frame_phases = _phase_counts(
            features,
            energy,
            start_idx,
            end_idx,
            contact_idx,
        )
        frame_phases.update(event_frame_phases)
        for idx in range(start_idx, end_idx + 1):
            frame_to_event[features[idx]["frame_id"]] = event_id

        events.append(
            {
                "event_id": event_id,
                "start_frame": int(features[start_idx]["frame_id"]),
                "end_frame": int(features[end_idx]["frame_id"]),
                "duration_frames": int(end_idx - start_idx + 1),
                "peak_frame": int(features[peak_idx]["frame_id"]),
                "contact_frame": contact_frame,
                "peak_energy": round(float(peak_energy), 4),
                "stroke_type": classification["stroke_type"],
                "confidence": classification["confidence"],
                "is_shadow_swing": bool(classification.get("is_shadow_swing", False)),
                "contact_status": classification.get("contact_status", "unknown"),
                "evidence": classification["evidence"],
                "quality_flags": quality_flags,
                "phase_counts": dict(sorted(phase_counts.items())),
            }
        )

    return attach_candidate_timing(_build_result(
        features,
        energy,
        events,
        frame_to_event,
        frame_phases,
    ), timing)
