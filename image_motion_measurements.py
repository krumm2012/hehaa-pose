"""Source-time image measurements, without guessed metric calibration."""
import math
from statistics import median

POLICY_VERSION = 'image_motion_v3_fixed_point_local_pts'
INTERVAL_POLICY = 'source_interval_v1_local_median'
NEIGHBORS_PER_SIDE = 12
MIN_NEIGHBORS = 5
MIN_INTERVAL_RATIO, MAX_INTERVAL_RATIO = .5, 2.
DEFAULT_SPEED_CAMERA_HEIGHT_M = 3.10
DEFAULT_SPEED_RACKET_HEIGHT_M = 1.20


def source_timestamp(frame):
    source = frame.get('source_time')
    if 'source_time' in frame:
        if not isinstance(source, dict):
            return None, 'invalid_source_time'
        value = source.get('timestamp_seconds')
        basis = source.get('basis')
        fid = frame.get('frame_id')
        source_kind = source.get('source_kind')
        if (source.get('schema_version') != 'tennis.source-time.v1'
                or type(fid) is not int or fid < 0
                or type(source.get('source_frame_id')) is not int
                or source['source_frame_id'] != fid
                or source_kind not in ('video_file', 'stream')):
            return None, 'invalid_source_identity'
        if source_kind == 'stream':
            if (basis, source.get('quality')) != ('nominal_fps', 'estimated'):
                return None, basis
        else:
            if source.get('quality') not in ('reported', 'estimated') or basis not in ('media_pts', 'nominal_fps'):
                return None, basis
            if (basis, source.get('quality')) not in (('media_pts', 'reported'), ('nominal_fps', 'estimated')):
                return None, basis
    else:
        value, basis = frame.get('timestamp'), 'legacy_unverified'
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None, basis
    return float(value), basis


def _is_stream_nominal_pair(previous, current, basis):
    if basis != 'nominal_fps':
        return False
    prev_src = previous.get('source_time') if isinstance(previous, dict) else None
    curr_src = current.get('source_time') if isinstance(current, dict) else None
    return (
        isinstance(prev_src, dict)
        and isinstance(curr_src, dict)
        and prev_src.get('source_kind') == 'stream'
        and curr_src.get('source_kind') == 'stream'
    )


def source_intervals(rows, samples=None, *, stride=1):
    """Audit adjacent source intervals without changing PTS or filling gaps.

    Leave the tested interval out of its own local reference. Never borrow
    cadence across a missing frame, a clock change or a discontinuity. This
    is a derivative quality screen, not a claim about sensor exposure.
    """
    samples = samples if samples is not None else [source_timestamp(r) for r in rows]
    intervals = []
    for i, (row, (t, basis)) in enumerate(zip(rows, samples)):
        fid = row.get('frame_id')
        prev_id = rows[i-1].get('frame_id') if i else None
        prev_t, prev_basis = samples[i-1] if i else (None, None)
        dt = t - prev_t if t is not None and prev_t is not None and basis == prev_basis else None
        if not i:
            reason = 'no_previous_frame'
        elif dt is None or dt <= 0:
            reason = 'invalid_source_time'
        elif type(fid) is not int or type(prev_id) is not int or fid != prev_id + stride:
            reason = 'nonconsecutive_observations'
        elif basis == 'nominal_fps' and not _is_stream_nominal_pair(rows[i-1], row, basis):
            reason = 'estimated_time_not_a_speed_measurement'
        else:
            reason = None
        intervals.append(dict(policy=INTERVAL_POLICY, start_frame_id=prev_id, end_frame_id=fid,
                              basis=basis, dt_seconds=dt, reference_seconds=None,
                              reference_count=0, ratio=None, reason=reason))
    # A rejected interval must not make the next one fail just by changing
    # its reference. Compute neighborhoods from the immutable raw differences.
    deltas = [v['dt_seconds'] if v['reason'] is None else None for v in intervals]
    for i, item in enumerate(intervals):
        if deltas[i] is None or item['basis'] not in ('media_pts', 'legacy_unverified'):
            continue
        neighbors = []
        for direction in (-1, 1):
            for n in range(1, NEIGHBORS_PER_SIDE+1):
                j = i + direction*n
                if not 0 <= j < len(deltas) or deltas[j] is None or intervals[j]['basis'] != item['basis']:
                    break
                neighbors.append(deltas[j])
        item['reference_count'] = len(neighbors)
        if len(neighbors) < MIN_NEIGHBORS:
            continue  # Only basic pair checks are available for short legacy clips.
        reference = median(neighbors)
        ratio = item['dt_seconds'] / reference
        item.update(reference_seconds=reference, ratio=ratio)
        if ratio < MIN_INTERVAL_RATIO - 1e-9:
            item['reason'] = 'source_interval_short'
        elif ratio > MAX_INTERVAL_RATIO + 1e-9:
            item['reason'] = 'source_interval_long'
    return intervals


def racket_image_velocity(previous, current, previous_point, current_point):
    """Fresh consecutive observations only; missing data stays missing."""
    if previous is None or previous_point is None or current_point is None:
        return None, 'missing_observation'
    t0, b0 = source_timestamp(previous)
    t1, b1 = source_timestamp(current)
    if t0 is None or t1 is None or b0 != b1 or t1 <= t0:
        return None, 'invalid_source_time'
    if b1 == 'nominal_fps' and not _is_stream_nominal_pair(previous, current, b1):
        return None, 'estimated_time_not_a_speed_measurement'
    if current.get('frame_id', 0) - previous.get('frame_id', 0) != 1:
        return None, 'nonconsecutive_observations'
    speed = math.dist(previous_point, current_point) / (t1-t0)
    return (round(speed, 3), b1) if math.isfinite(speed) else (None, 'nonfinite_position')


def racket_physical_velocity(
    previous,
    current,
    previous_point,
    current_point,
    homography=None,
    height_m=None,
    camera_height_m=DEFAULT_SPEED_CAMERA_HEIGHT_M,
    camera_center_xy=(0., 0.),
):
    """Compute physical ground-plane or height-compensated speed (m/s and km/h) via calibrated Homography.

    Adheres strictly to the source-time measurement contract:
    - Same consecutive frame and time criteria as racket_image_velocity.
    - Requires non-singular 3x3 Homography projection to ground meters.
    - When height_m > 0, debiases perspective ground-dilation of elevated racket/ball.
    - Applies biomechanical centripetal acceleration ceiling to prevent detection jitter spikes.
    - Returns: (speed_mps, speed_kmh, status_or_basis)
      When uncalibrated or homography is absent, returns (None, None, 'uncalibrated').
    """
    if homography is None:
        return None, None, 'uncalibrated'
    if previous is None or previous_point is None or current_point is None:
        return None, None, 'missing_observation'
    t0, b0 = source_timestamp(previous)
    t1, b1 = source_timestamp(current)
    if t0 is None or t1 is None or b0 != b1 or t1 <= t0:
        return None, None, 'invalid_source_time'
    if b1 != 'media_pts':
        return None, None, 'estimated_time_not_a_speed_measurement'
    if current.get('frame_id', 0) - previous.get('frame_id', 0) != 1:
        return None, None, 'nonconsecutive_observations'

    from ground_reference import validate_homography_matrix
    valid_h, cond, det, reason = validate_homography_matrix(homography)
    if not valid_h:
        return None, None, f'degraded_ill_conditioned_homography: {reason}'

    h = height_m if height_m is not None else current.get('racket_height_m', 0.)
    from observation_policy import finite_number
    h, camera_height_m = finite_number(h), finite_number(camera_height_m)
    if h is None or camera_height_m is None or not 0 <= h < camera_height_m:
        return None, None, 'invalid_projection_height'
    for row in (previous, current):
        if row.get('racket_height_m') is not None and finite_number(row['racket_height_m']) != h:
            return None, None, 'inconsistent_projection_height'
    try:
        from ground_reference import map_point, map_point_at_height
        if h > 0.0:
            p0_m = map_point_at_height(homography, previous_point, h, camera_height_m, camera_center_xy)
            p1_m = map_point_at_height(homography, current_point, h, camera_height_m, camera_center_xy)
            status = 'homography_height_debiased'
        else:
            p0_m = map_point(homography, previous_point)
            p1_m = map_point(homography, current_point)
            status = 'homography_ground_calibrated'
    except Exception as exc:
        return None, None, f'degraded_homography_mapping_failed: {exc}'

    if any(abs(v) > 100.0 for v in p0_m + p1_m):
        return None, None, f'degraded_projection_out_of_bounds: p0={p0_m}, p1={p1_m}'

    dist_m = math.dist(p0_m, p1_m)
    dt = t1 - t0
    mps = dist_m / dt
    if not math.isfinite(mps):
        return None, None, 'nonfinite_metric_velocity'

    if dist_m > 4.0 or mps > 90.0:
        return None, None, f'degraded_unphysical_displacement: dist={dist_m:.2f}m, speed={mps*3.6:.0f}km/h'

    from kinematic_smoothing import clamp_centripetal_speed
    mps_filtered, _ = clamp_centripetal_speed(mps)
    kmh = mps_filtered * 3.6
    return round(mps_filtered, 3), round(kmh, 2), status


