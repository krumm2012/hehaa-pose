#!/usr/bin/env python3
"""
Frame-level motion feature extraction for tennis swing analysis.

This module consumes the JSON frame records already produced by the
existing video pipeline. It does not run models; it derives richer
temporal features from pose, ball, and racket detections.
"""

from __future__ import annotations

import math
import hashlib
import json
import re
import swing_camera
from typing import Dict, List, Optional, Tuple
from observation_policy import (measurement_pose_with_evidence, finite_number,
                                finite_point, image_joint_angle)
from image_motion_measurements import (
    racket_image_velocity, racket_physical_velocity, source_timestamp, source_intervals,
    DEFAULT_SPEED_CAMERA_HEIGHT_M, DEFAULT_SPEED_RACKET_HEIGHT_M,
)
from racket_identity import IDENTITY_POLICY, front_racket_measurement, speed_measurements, speed_point_kind
from racket_projection import elevated_support, projection_audit, snapshot_mismatch, supported_pair
from swing_quality_policy import RACKET_CONTACT_DISTANCE_PX
from motion_time_contract import REFERENCE_HZ, RACKET_GAP_SECONDS, POLICY_VERSION


Point = Tuple[float, float]


def _point(value) -> Optional[Point]:
    return finite_point(value)


def _distance(a: Optional[Point], b: Optional[Point]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(p1: Optional[Point], p2: Optional[Point], p3: Optional[Point]) -> Optional[float]:
    return image_joint_angle(p1, p2, p3)


def _vector_angle(a: Optional[Point], b: Optional[Point]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _parse_number(value) -> Optional[float]:
    if isinstance(value, (int, float)):
        return finite_number(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match:
            return finite_number(float(match.group(0)))
    return None


def estimate_racket_height_from_pose(
    racket_point: Optional[Point],
    wrist_point: Optional[Point],
    left_ankle: Optional[Point],
    right_ankle: Optional[Point],
    left_shoulder: Optional[Point],
    right_shoulder: Optional[Point],
    nominal_shoulder_height_m: float = 1.40,
) -> Optional[float]:
    """Estimate physical elevation of racket (meters above ground) from 2D pose keypoints.

    Uses anatomical proportion: human shoulder height averages ~1.40m above court ground.
    In perspective geometry, the vertical pixel span from ankles (ground) to shoulders
    serves as a robust local vertical yardstick.
    """
    target = racket_point if racket_point is not None else wrist_point
    if target is None:
        return None
    ankles = [pt for pt in (left_ankle, right_ankle) if pt is not None]
    shoulders = [pt for pt in (left_shoulder, right_shoulder) if pt is not None]
    if not ankles or not shoulders:
        return None
    ground_y = max(pt[1] for pt in ankles)
    shoulder_y = sum(pt[1] for pt in shoulders) / len(shoulders)
    body_span = ground_y - shoulder_y
    if body_span < 25.0:
        return None
    target_y = target[1]
    elev_px = ground_y - target_y
    ratio = elev_px / body_span
    h = nominal_shoulder_height_m * ratio
    # Clamp to realistic tennis racket elevation range [0.15m, 2.70m]
    return round(float(max(0.15, min(2.70, h))), 3)


def _metric(metrics: Dict, category: str, key: str) -> Optional[float]:
    if not isinstance(metrics, dict):
        return None
    return _parse_number((metrics.get(category) or {}).get(key))


def _heal_short_racket_gaps(
    raw_rackets: List[Optional[Point]],
    max_gap: int = 2,
    max_step_distance: float = 200.0,
    times=None,
    frame_ids=None,
    identities=None,
    intervals=None,
) -> List[Tuple[Optional[Point], str]]:
    """Candidate-only interpolation, bounded in source elapsed time when known."""
    n = len(raw_rackets)
    result = [(p, "detected" if p is not None else "missing") for p in raw_rackets]
    i = 0
    while i < n:
        if result[i][0] is not None:
            i += 1
            continue
        gap_start = i
        while i < n and result[i][0] is None:
            i += 1
        gap_end = i
        gap_len = gap_end - gap_start
        if gap_len <= max_gap and gap_start > 0 and gap_end < n:
            if intervals and any(v['reason'] for v in intervals[gap_start:gap_end+1]):
                continue
            if identities is not None and identities[gap_start - 1] != identities[gap_end]:
                continue
            p_prev = result[gap_start - 1][0]
            p_next = result[gap_end][0]
            interval = None
            if times is not None:
                local_times = times[gap_start-1:gap_end+1]
                local_ids = frame_ids[gap_start-1:gap_end+1]
                if (any(t is None for t in local_times)
                        or any(b <= a for a,b in zip(local_times,local_times[1:]))
                        or any(b != a+1 for a,b in zip(local_ids,local_ids[1:]))
                        or local_times[-1]-local_times[0] > RACKET_GAP_SECONDS+1e-9):
                    continue
                interval = local_times[-1]-local_times[0]
            if p_prev is not None and p_next is not None:
                dist = _distance(p_prev, p_next)
                if dist is not None and dist <= max_step_distance * (gap_len + 1):
                    for k in range(gap_len):
                        alpha = ((times[gap_start+k]-times[gap_start-1]) / interval
                                 if interval is not None else (k+1) / float(gap_len+1))
                        interp_x = p_prev[0] + alpha * (p_next[0] - p_prev[0])
                        interp_y = p_prev[1] + alpha * (p_next[1] - p_prev[1])
                        result[gap_start + k] = (
                            (round(interp_x, 2), round(interp_y, 2)),
                            "interpolated",
                        )
    return result


def _front_speed_projection(frames, session, explicit):
    """Use one eligible, frozen front calibration. Never rebind a replay from disk."""
    camera = session.get('camera_geometry') or {}
    geometry = camera.get('ground_reference') if isinstance(camera, dict) else None
    if not isinstance(camera, dict) or (geometry is not None and not isinstance(geometry, dict)):
        return None, 'camera_geometry_mismatch'
    geometry = geometry or {}
    if geometry.get('unavailable_reasons'):
        return None, geometry['unavailable_reasons'][0]
    session_calibration = session.get('ground_calibration') or session.get('calibration')
    calibration = session_calibration
    application = session.get('ground_calibration_application')
    snapshots = references = applications = 0
    for frame in frames:
        ref = frame.get('ground_reference') or {}
        if not isinstance(ref, dict):
            return None, 'missing_calibration_snapshot'
        if ref.get('reasons'):
            return None, ref['reasons'][0]
        if ref:
            references += 1
            if ref.get('source_frame_id', frame.get('frame_id')) != frame.get('frame_id'):
                return None, 'source_frame_mismatch'
        candidate = frame.get('ground_calibration') or ref.get('calibration')
        if candidate:
            snapshots += 1
            if calibration is not None and candidate != calibration:
                return None, 'mixed_calibrations'
            calibration = candidate
        if ref and not calibration:
            return None, 'missing_calibration_snapshot'
        if not calibration:
            continue
        if not isinstance(calibration, dict):
            return None, 'missing_calibration_snapshot'
        if ref.get('application'):
            applications += 1
            if application is not None and application != ref['application']:
                return None, 'mixed_applications'
            application = ref['application']
        if ref.get('calibration_id') and ref['calibration_id'] != calibration.get('calibration_id'):
            return None, 'mixed_calibrations'
        if ref.get('binding') and ref['binding'] != calibration.get('binding'):
            return None, 'source_binding_mismatch'
        if ref.get('dimensions_measured') is False:
            return None, 'dimensions_not_measured'
        size = calibration.get('image_size')
        if size and any(s is not None and (not isinstance(s, (list, tuple)) or list(s) != size)
                        for s in (frame.get('source_frame_size'), ref.get('image_size'))):
            return None, 'source_image_size_mismatch'
    if references not in (0, len(frames)) or (not session_calibration and 0 < snapshots < len(frames)):
        return None, 'missing_calibration_snapshot'
    if applications not in (0, references):
        return None, 'mixed_applications'
    if not calibration:
        if application or geometry:
            return None, 'missing_calibration_snapshot'
        return ({'views': {'front': {'H': explicit}}}, None) if explicit is not None else (None, 'uncalibrated')
    if application and (not isinstance(application, dict)
                        or application.get('input_binding') != calibration.get('binding')):
        return None, 'application_binding_mismatch'
    # Legacy callers can supply a bare {views: {front: {H}}} for synthetic measurements.
    for flag, reason in (('camera_geometry_confirmed', 'camera_geometry_not_confirmed'),
                         ('dimensions_measured', 'dimensions_not_measured')):
        if (flag in calibration or 'schema' in calibration) and calibration.get(flag) is not True:
            return None, reason
    mismatch = snapshot_mismatch(calibration, session, application)
    if mismatch:
        return None, mismatch
    matrix = ((calibration.get('views') or {}).get('front') or {}).get('H')
    if matrix is None:
        return None, 'missing_calibration_snapshot'
    if explicit is not None:
        supplied = explicit.tolist() if hasattr(explicit, 'tolist') else explicit
        frozen = matrix.tolist() if hasattr(matrix, 'tolist') else matrix
        if supplied != frozen:
            return None, 'mixed_calibrations'
    return calibration, None


def extract_motion_features(
    frames: List[Dict],
    dominant_hand: str = "right",
    homography: Optional[Any] = None,
    camera_height_m: float = DEFAULT_SPEED_CAMERA_HEIGHT_M,
    assumed_racket_height_m: Optional[float] = DEFAULT_SPEED_RACKET_HEIGHT_M,
    session_metadata: Optional[Dict] = None,
) -> List[Dict]:
    """Return one feature dictionary per frame.

    The output deliberately keeps both raw detections and derived metrics so
    later stages can be audited frame by frame.
    A frozen camera overrides the legacy H=3.10 m. Default point height is 1.20 m.
    Frame height takes priority; pass assumed_racket_height_m=None to use the
    prior pose-height heuristic. Displacement and time always come from frames.
    """
    session = session_metadata or {}
    calibration, projection_reason = _front_speed_projection(frames, session, homography)
    camera_audit = swing_camera.session_projection(session, frames)
    if camera_audit is not None:
        geometry_audit = camera_audit
        camera_height_m = camera_audit.get('camera_height_m')
        # A resolved seven-point camera can stand alone. Never override a rejected source binding.
        if projection_reason == 'uncalibrated' and homography is None:
            projection_reason = None
        projection_reason = projection_reason or camera_audit['reason']
        homography = camera_audit.get('fitted_image_to_ground')
        calibration_digest = camera_audit.get('profile_sha256')
    else:
        homography = calibration['views']['front']['H'] if calibration else None
        geometry_audit = (projection_audit(calibration, camera_height_m)
                          if calibration and 'schema' in calibration else None)
        calibration_digest = (hashlib.sha256(json.dumps(
            homography.tolist() if hasattr(homography, 'tolist') else homography,
            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if homography is not None else None)
    features: List[Dict] = []
    prev = {}

    wrist_key = "right_wrist" if dominant_hand == "right" else "left_wrist"
    off_wrist_key = "left_wrist" if dominant_hand == "right" else "right_wrist"
    shoulder_key = "right_shoulder" if dominant_hand == "right" else "left_shoulder"
    elbow_key = "right_elbow" if dominant_hand == "right" else "left_elbow"

    measurements = [front_racket_measurement(frame, dominant_hand=dominant_hand) for frame in frames]
    raw_rackets = [m.point for m in measurements]
    identities = [m.identity for m in measurements]
    locked_kind = speed_point_kind(frames, session_metadata)
    region, speed_observations = speed_measurements(
        frames, measurements, session_metadata, dominant_hand=dominant_hand)
    speed_points = [m.point if m.kind == locked_kind else None for m in speed_observations]

    projection_points = speed_points
    if camera_audit and camera_audit['eligible']:
        profile = session['camera_geometry']['swing_camera']
        projection_points = [swing_camera.ideal_point(profile, p) for p in speed_points]

    time_samples = [source_timestamp(row) for row in frames]
    intervals = source_intervals(frames, time_samples)
    declared_source = any('source_time' in row for row in frames)
    interpolation_times = [t if b == 'media_pts' else None for t,b in time_samples] if declared_source else None
    healed_rackets = _heal_short_racket_gaps(raw_rackets, max_gap=2,
        times=interpolation_times, identities=identities, frame_ids=[row.get('frame_id') for row in frames],
        intervals=intervals if declared_source else None)

    for idx, frame in enumerate(frames):
        # Uncalibrated mirror recovery is display-only, never a measurement.
        pose, pose_qualification = measurement_pose_with_evidence(frame)
        metrics = {} if frame.get("pose_observations") is not None else (frame.get("metrics") or {})
        frame_id = int(frame.get("frame_id", len(features)))
        timestamp, time_basis = time_samples[idx]

        wrist = _point(pose.get(wrist_key))
        off_wrist = _point(pose.get(off_wrist_key))
        shoulder = _point(pose.get(shoulder_key))
        elbow = _point(pose.get(elbow_key))
        left_shoulder = _point(pose.get("left_shoulder"))
        right_shoulder = _point(pose.get("right_shoulder"))
        left_hip = _point(pose.get("left_hip"))
        right_hip = _point(pose.get("right_hip"))
        left_knee = _point(pose.get("left_knee"))
        right_knee = _point(pose.get("right_knee"))
        left_ankle = _point(pose.get("left_ankle"))
        right_ankle = _point(pose.get("right_ankle"))
        from ball_observation_contract import measurement_ball
        selected_ball, ball_provenance_status = measurement_ball(frame)
        ball = _point(selected_ball)
        racket, racket_source = healed_rackets[idx]
        measurement = measurements[idx]
        pt_type = measurement.kind
        switched = (idx > 0 and identities[idx] is not None and identities[idx-1] is not None
                    and identities[idx-1] != identities[idx])

        wrist_speed = _distance(wrist, prev.get("wrist")) or 0.0
        racket_speed = 0.0 if switched else (_distance(racket, prev.get("racket")) or 0.0)
        # 异常跳变抑制：防止单帧误检瞬移造成虚假超高速
        if racket_speed > 250.0:
            racket_speed = 0.0
        ball_speed = _distance(ball, prev.get("ball")) or 0.0
        wrist_accel = wrist_speed - float(prev.get("wrist_speed", 0.0))
        racket_accel = 0.0 if switched else racket_speed - float(prev.get("racket_speed", 0.0))

        # Raw compatibility fields stay px/observation. Only candidate energy
        # is normalized to an explicit historical 25Hz tuning reference.
        interval = intervals[idx]
        dt = interval['dt_seconds'] if declared_source and not interval['reason'] else None
        factor = 1. / (dt*REFERENCE_HZ) if dt is not None else 1.
        wrist_rate, racket_rate = wrist_speed*factor, racket_speed*factor
        # A change of landmark is not a displacement. Segmentation may still
        # use an independently supported box-to-box pair on these exact frames.
        paired_boxes = False
        if switched and dt is not None and time_basis == "media_pts":
            before = measurements[idx-1]
            a, b = before.box, measurement.box
            if (before.kind != measurement.kind and a and b and a.verified_detection and b.verified_detection
                    and (a.source, a.track_id) == (b.source, b.track_id)):
                step = math.dist(a.center, b.center)
                if step <= 250.:
                    racket_rate = step * factor
                    paired_boxes = True
        source_gap = idx and declared_source and frame_id != frames[idx-1].get('frame_id', -2)+1
        if source_gap:
            wrist_rate = racket_rate = 0.
        rate_unit = 'px_per_25hz_reference_interval' if dt is not None else 'px_per_observation'
        candidate_motion = {'policy_version': POLICY_VERSION,
            'wrist_rate': wrist_rate, 'racket_rate': racket_rate,
            'wrist_accel': (wrist_rate-prev['candidate_wrist_rate']
                            if prev.get('candidate_rate_unit') == rate_unit and not source_gap else 0.),
            'basis': time_basis if dt is not None else 'processing_order_unverified',
            'units': rate_unit,
            'racket_source': racket_source, 'source_frame_gap': bool(source_gap),
            'interval_exclusion': interval['reason'],
            'racket_rate_from_paired_boxes': paired_boxes,
            'accuracy_validated': False, 'coach_eligible': False}

        body_center_x = None
        shoulder_width = _distance(left_shoulder, right_shoulder)
        if left_shoulder is not None and right_shoulder is not None:
            body_center_x = (left_shoulder[0] + right_shoulder[0]) / 2.0

        sh_mid = ((left_shoulder[0] + right_shoulder[0]) / 2.0, (left_shoulder[1] + right_shoulder[1]) / 2.0) if (left_shoulder and right_shoulder) else (left_shoulder or right_shoulder)
        hip_mid = ((left_hip[0] + right_hip[0]) / 2.0, (left_hip[1] + right_hip[1]) / 2.0) if (left_hip and right_hip) else (left_hip or right_hip)
        torso_length = _distance(sh_mid, hip_mid) if (sh_mid and hip_mid) else None
        if torso_length is not None and torso_length < 15.0:
            torso_length = None
        shoulder_spine_ratio = (
            round(float(shoulder_width / torso_length), 4)
            if shoulder_width is not None and torso_length is not None and torso_length > 0
            else None
        )

        shoulder_line_angle = _vector_angle(left_shoulder, right_shoulder)
        hip_line_angle = _vector_angle(left_hip, right_hip)
        hip_shoulder_sep = None
        if shoulder_line_angle is not None and hip_line_angle is not None:
            hip_shoulder_sep = abs((shoulder_line_angle - hip_line_angle + 180.0) % 360.0 - 180.0)

        # 步法站位分类 (Stance Type Classification: Open vs Semi-Open vs Closed)
        stance_angle = None
        stance_type = "Unknown"
        if left_ankle is not None and right_ankle is not None:
            dx = abs(right_ankle[0] - left_ankle[0])
            dy = abs(right_ankle[1] - left_ankle[1])
            if dx or dy:
                stance_angle = math.degrees(math.atan2(dy, dx))
        # Stance type requires a court/player reference, not an image slope.

        # 身体质心垂直位置 (Vertical Hip/COM Position)
        hip_vertical_pos = None
        if left_hip is not None and right_hip is not None:
            hip_vertical_pos = (left_hip[1] + right_hip[1]) / 2.0

        # 动力链角速度 (Hip & Shoulder Angular Rotation Speed)
        prev_hip_angle = prev.get("hip_line_angle")
        hip_rotation_speed = (
            abs((hip_line_angle - prev_hip_angle + 180.) % 360. - 180.)
            if hip_line_angle is not None and prev_hip_angle is not None
            else 0.0
        )
        prev_shoulder_angle = prev.get("shoulder_line_angle")
        shoulder_rotation_speed = (
            abs((shoulder_line_angle - prev_shoulder_angle + 180.) % 360. - 180.)
            if shoulder_line_angle is not None and prev_shoulder_angle is not None
            else 0.0
        )

        # Segmentation keeps its existing px/frame signal. Measurement uses only
        # raw consecutive detections and source time, never a guessed shoulder scale.
        previous_point = speed_points[idx-1] if idx else None
        current_point = speed_points[idx]
        speed_observation = speed_observations[idx]
        speed_switched = (idx > 0 and speed_observation.identity is not None
                          and speed_observations[idx-1].identity is not None
                          and speed_observation.identity != speed_observations[idx-1].identity)
        point_reason = ('racket_identity_changed' if speed_switched else
                        'missing_fixed_point' if previous_point is None or current_point is None else None)
        speed_time_basis = interval['reason'] or point_reason
        image_speed = None
        if not speed_time_basis:
            image_speed, speed_time_basis = racket_image_velocity(
                frames[idx-1], frame, previous_point, current_point)
        racket_height = frame.get('racket_height_m')
        height_source = 'frame' if racket_height is not None else 'unavailable'
        if racket_height is None and homography is not None and assumed_racket_height_m is not None:
            racket_height = assumed_racket_height_m
            height_source = 'assumed_same_height'
        if racket_height is None and homography is not None:
            racket_height = estimate_racket_height_from_pose(
                current_point, wrist, left_ankle, right_ankle, left_shoulder, right_shoulder
            )
            if racket_height is not None:
                height_source = 'pose_estimate'
        ground_support = supported_pair(calibration, previous_point, current_point)
        use_height_plane = geometry_audit is not None and racket_height != 0
        same_height = (idx > 0 and racket_height == features[-1]['racket_height_m']
                       and height_source == features[-1]['racket_height_source'])
        support = None
        p0 = projection_points[idx-1] if idx else None
        p1 = projection_points[idx]
        if same_height and camera_audit is not None:
            if camera_audit['eligible']:
                support = swing_camera.supports(camera_audit, p0, p1, racket_height)
        elif same_height:
            support = (elevated_support(calibration, geometry_audit, previous_point, current_point, racket_height)
                       if use_height_plane else ground_support)
        model_reason = geometry_audit.get('reason') if use_height_plane else None
        speed_status = projection_reason or model_reason
        racket_mps = racket_kmh = None
        if speed_status is None:
            if image_speed is None:
                speed_status = speed_time_basis
            elif racket_height is None:
                speed_status = 'missing_projection_height'
            elif not same_height:
                speed_status = 'inconsistent_projection_height'
            elif (use_height_plane or camera_audit) and support is None:
                speed_status = 'invalid_projection_height'
            elif support is False:
                speed_status = 'outside_calibrated_footprint'
            else:
                matrix = geometry_audit['fitted_image_to_ground'] if use_height_plane else homography
                camera_xy = geometry_audit['camera_xy_m'] if use_height_plane else (0., 0.)
                racket_mps, racket_kmh, speed_status = racket_physical_velocity(
                    frames[idx-1], frame, p0, p1, homography=matrix,
                    height_m=racket_height, camera_height_m=camera_height_m, camera_center_xy=camera_xy)
        ball_racket_distance = _distance(ball, raw_rackets[idx])
        ball_wrist_distance = _distance(ball, wrist)
        contact_score = 0.0
        if ball_racket_distance is not None:
            contact_score = max(0.0, 1.0 - min(ball_racket_distance, RACKET_CONTACT_DISTANCE_PX) / RACKET_CONTACT_DISTANCE_PX)
        elif ball_wrist_distance is not None:
            contact_score = max(0.0, 1.0 - min(ball_wrist_distance, 220.0) / 220.0)

        dv_biomech = frame.get("dual_view_biomechanics") or frame.get("dual_view") or {}
        robust_turn = None
        takeback_ratio = None
        scapular_ratio = None
        dv_stroke_type = None
        dv_is_two_handed = None
        dv_contact_valid = None

        if dv_biomech:
            st = dv_biomech.get("shoulder_turn") or {}
            robust_turn = st.get("shoulder_turn_deg")
            tb = dv_biomech.get("takeback_depth") or {}
            takeback_ratio = tb.get("takeback_depth_ratio")
            sc = dv_biomech.get("scapular_retraction") or {}
            scapular_ratio = sc.get("scapular_retraction_ratio")
            sc_cls = dv_biomech.get("shot_classification") or {}
            dv_stroke_type = sc_cls.get("stroke_type")
            dv_is_two_handed = sc_cls.get("is_two_handed")
            cd_gate = dv_biomech.get("contact_distance_gate") or {}
            dv_contact_valid = cd_gate.get("is_valid_contact")

        arm_extension = _angle(shoulder, elbow, wrist)
        feature = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "time_basis": time_basis,
            "candidate_motion": candidate_motion,
            "legacy_motion_units": 'pixels_or_degrees_per_observation_not_per_second',
            "dominant_hand": dominant_hand,
            "raw_swing_type": frame.get("swing_type", "No Pose"),
            "has_pose": bool(pose),
            "has_ball": ball is not None,
            "has_racket": racket is not None,
            "wrist": wrist,
            "off_wrist": off_wrist,
            "racket_center": racket,
            "racket_center_source": racket_source,
            "ball": ball,
            "ball_provenance_status": ball_provenance_status,
            "ball_observation": frame.get('ball_observation'),
            "contact_geometry": f'ball_to_observed_racket_{pt_type}' if ball_racket_distance is not None else 'ball_to_observed_wrist_proxy' if ball_wrist_distance is not None else 'unavailable',
            "contact_distance_gate": {'racket_px':RACKET_CONTACT_DISTANCE_PX,'wrist_px':220,'accuracy_validated':False,'status':'uncalibrated_heuristic_candidate_only'},
            "detection_diagnostics": frame.get("detection_diagnostics") or {},
            "wrist_speed": round(wrist_speed, 4),
            "wrist_accel": round(wrist_accel, 4),
            "racket_speed": round(racket_speed, 4),
            "racket_accel": round(racket_accel, 4),
            "ball_speed": round(ball_speed, 4),
            "ball_racket_distance": round(ball_racket_distance, 4) if ball_racket_distance is not None else None,
            "contact_score": round(contact_score, 4),
            "two_hand_distance": round(_distance(wrist, off_wrist), 4) if wrist and off_wrist else None,
            "two_hand_distance_body_width": (
                round(float(_distance(wrist, off_wrist)) / shoulder_width, 4)
                if wrist and off_wrist and shoulder_width
                else None
            ),
            "active_wrist_x_offset": round(wrist[0] - body_center_x, 4) if wrist and body_center_x is not None else None,
            "active_wrist_x_offset_body_width": (
                round(float(wrist[0] - body_center_x) / shoulder_width, 4)
                if wrist and body_center_x is not None and shoulder_width
                else None
            ),
            # COCO keypoints are anatomical.  When the player's right
            # shoulder projects left of the left shoulder, the player faces
            # the camera; the opposite ordering means the camera is behind.
            "camera_facing_score": (
                round(float(right_shoulder[0] - left_shoulder[0]) / shoulder_width, 4)
                if left_shoulder and right_shoulder and shoulder_width
                else None
            ),
            "shoulder_width_px": round(shoulder_width, 4) if shoulder_width else None,
            "torso_length_px": round(torso_length, 4) if torso_length else None,
            "shoulder_spine_ratio": shoulder_spine_ratio,
            "shoulder_line_angle_deg": shoulder_line_angle,
            "arm_extension_deg": (
                round(arm_extension, 4)
                if arm_extension is not None
                else _metric(metrics, "swing_motion", "arm_ext")
            ),
            "shoulder_turn_deg": (
                round(float(robust_turn), 4)
                if robust_turn is not None
                else _metric(metrics, "preparation", "shoulder_turn")
            ),
            "robust_shoulder_turn_deg": (
                round(float(robust_turn), 4) if robust_turn is not None else None
            ),
            "takeback_depth_ratio": (
                round(float(takeback_ratio), 4) if takeback_ratio is not None else None
            ),
            "scapular_retraction_ratio": (
                round(float(scapular_ratio), 4) if scapular_ratio is not None else None
            ),
            "dual_view_stroke_type": dv_stroke_type,
            "dual_view_confidence": (dv_biomech.get("shot_classification") or {}).get("confidence"),
            "dual_view_is_two_handed": dv_is_two_handed,
            "dual_view_contact_valid": dv_contact_valid,
            "hip_shoulder_sep_deg": round(hip_shoulder_sep, 4) if hip_shoulder_sep is not None else _metric(metrics, "power_indicators", "hip_shoulder_sep"),
            "racket_head_speed_kmh": racket_kmh,
            "racket_speed_mps": racket_mps,
            "racket_speed_px_s": image_speed,
            "racket_speed_time_basis": speed_time_basis,
            "racket_speed_calibration_status": speed_status,
            "racket_speed_interval": interval,
            "racket_speed_point_type": locked_kind,
            "racket_speed_point": current_point,
            "racket_speed_point_exclusion": point_reason,
            **({"racket_speed_region": region,
                "racket_speed_observation_type": speed_observation.kind,
                "racket_speed_association": {"policy": IDENTITY_POLICY, **speed_observation.association},
                "racket_speed_track_id": speed_observation.track_id}
               if region is not None else {}),
            "racket_speed_in_footprint": support,
            "racket_speed_in_ground_image": ground_support,
            "racket_speed_geometry_audit": geometry_audit,
            "racket_speed_projection_reason": projection_reason or model_reason,
            "racket_measurement_point": raw_rackets[idx],
            "racket_measurement_point_type": pt_type,
            "racket_sweet_spot": measurement.sweet_spot,
            "racket_head_top": measurement.head_top,
            "racket_association": {"policy": IDENTITY_POLICY, **measurement.association},
            "racket_support_box": (
                {"box": measurement.box.bounds, "source_frame_id": frame_id,
                 "source": measurement.box.source, "track_id": measurement.box.track_id}
                if measurement.box and measurement.box.verified_detection else None
            ),
            "racket_observation_source": measurement.source if measurement.point is not None else None,
            "racket_track_id": measurement.track_id,
            "racket_height_m": racket_height,
            "racket_height_source": height_source,
            "racket_speed_camera_height_m": camera_height_m,
            "racket_speed_is_geometric_estimate": racket_kmh is not None,
            "racket_speed_ground_calibration_sha256": calibration_digest,
            "racket_speed_geometry_assumptions": {
                "model": (camera_audit['model'] if camera_audit else
                          "fitted_camera_horizontal_chord_v3" if use_height_plane else "same_height_horizontal_chord_v2"),
                **({"camera_pitch_deg": camera_audit.get("camera_pitch_deg")} if camera_audit else {}),
                "camera_height_m": camera_height_m,
                "racket_height_m": racket_height,
                "height_source": height_source,
                "speed_cap_kmh": round(3.6 * math.sqrt(1050 * 1.20), 3),
            },
            "stance_angle": round(stance_angle, 1) if stance_angle is not None else None,
            "stance_type": stance_type,
            "hip_vertical_pos": round(hip_vertical_pos, 2) if hip_vertical_pos is not None else None,
            "hip_rotation_speed": round(hip_rotation_speed, 2),
            "shoulder_rotation_speed": round(shoulder_rotation_speed, 2),
        }
        if 'source_time' in frame:
            feature['source_time'] = dict(frame['source_time']) if isinstance(frame['source_time'], dict) else frame['source_time']
        feature['pose_qualification'] = pose_qualification
        features.append(feature)
        prev = {
            "wrist": wrist,
            "racket": racket,
            "ball": ball,
            "timestamp": timestamp,
            "wrist_speed": wrist_speed,
            "racket_speed": racket_speed,
            "candidate_wrist_rate": wrist_rate,
            "candidate_rate_unit": rate_unit,
            "hip_line_angle": hip_line_angle,
            "shoulder_line_angle": shoulder_line_angle,
        }

    return features
