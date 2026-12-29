"""Frame-local racket identity in original image pixels. No model or tracking state."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from joint_racket_2d_analysis import (
    VIEW_AMBIGUITY_RATIO, associate_rackets, current_racket_pose, declared_racket_view, qualified_point,
)
from observation_policy import finite_number, finite_point, qualified_front_point
from racket_pose_regions import POLICY_VERSION as REGION_VERSION

Point = Tuple[float, float]
IDENTITY_POLICY = "front_racket_grip_and_box_v1"
BOX_PADDING_RATIO = .10
SEPARATE_HANDS_RATIO = .75


def valid_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    return (all(finite_number(v) is not None for v in box)
            and box[0] < box[2] and box[1] < box[3])


def current_detection(item, frame_id):
    """Old raw detections lack source fields. Never overwrite an explicit rejection."""
    if (not isinstance(item, dict) or item.get("observed", True) is not True
            or item.get("recovered_from_mirror") or item.get("is_recovered")
            or item.get("coordinate_space", "original_source_pixels") != "original_source_pixels"):
        return False
    source = item.get("source_frame_id")
    if "source_frame_id" in item and (type(source) is not int or source < 0 or source != frame_id):
        return False
    score = finite_number(item.get("confidence", 0.))
    return score is not None and 0 <= score <= 1


def qualified_joints(pose, frame_id, names, threshold=.35):
    points = []
    for name, point in pose.items():
        if isinstance(name, str) and name.rsplit("_", 1)[-1] in names:
            value, _ = qualified_front_point(point, frame_id, threshold)
            if value is not None:
                points.append(value[:2])
    return points


def wrist_gap(box, wrists):
    """The grip can be at either end of a detector box, far from its centre."""
    x1, y1, x2, y2 = box
    return min((math.hypot(max(x1 - x, 0., x - x2), max(y1 - y, 0., y - y2))
                for x, y in wrists), default=math.inf)


def wrist_view(box, front, back, margin):
    """Resolve competing observed wrists. Do not break a near tie by detector score."""
    if not front or not back:
        return "front" if front else ("back" if back else None)
    delta = wrist_gap(box, back) - wrist_gap(box, front)
    if abs(delta) <= margin:
        return "ambiguous"
    return "front" if delta > 0 else "back"


@dataclass(frozen=True)
class FrontBox:
    center: Point
    bounds: Optional[tuple]
    source: str
    track_id: object
    verified_detection: bool


@dataclass(frozen=True)
class RacketMeasurement:
    point: Optional[Point]
    kind: str
    association: dict
    sweet_spot: Optional[Point] = None
    head_top: Optional[Point] = None
    track_id: object = None
    source: str = "legacy"
    box: Optional[FrontBox] = None

    @property
    def identity(self):
        # Candidate indices are local to one frame and can change with NMS order.
        return (self.kind, self.source, self.track_id) if self.point is not None else None


def _bodies(row):
    raw = row.get("pose_observations")
    if not isinstance(raw, dict) or row.get("pose_observation_coordinate_space") != "original_source_pixels":
        raw = {}
    bodies = {}
    for view in ("front", "back"):
        pose = raw.get(view)
        bodies[view] = {
            key: qualified_point(point, row.get("frame_id"))[0]
            for key, point in (pose.items() if isinstance(pose, dict) else ())
            if isinstance(key, str) and key.endswith(("_elbow", "_wrist", "_shoulder", "_hip"))
        }
    return bodies


def _wrists(body):
    return [p for name, p in body.items() if p is not None and name.endswith("_wrist")]


def _front_candidate(row, bodies, size):
    """Use the same grip assignment as joint review, never the highest score fallback."""
    obs = current_racket_pose(row)
    fid = row.get("frame_id")
    if (not obs
            or obs.get("coordinate_space", "original_source_pixels") != "original_source_pixels"
            or declared_racket_view(obs) not in (None, "front")):
        return None, {"reason": "no_current_racket_pose"}
    candidates = obs.get("candidates")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return None, {"reason": "no_racket_candidates"}

    live = row.get("joint_racket_2d_live")
    if (len(candidates) == 1 and "pose_observations" not in row and live is None
            and "schema_version" not in obs and "view_assignment" not in obs and "view" not in obs):
        # Older single-view feature exports predate both view and grip metadata.
        assignment = {"candidate_index": 0, "status": "legacy_single_candidate_unverified"}
    elif size is None and live is not None:
        # These journals kept the result of the original-size association. Do
        # not reinterpret missing/competing wrists as permission to re-rank.
        if (not isinstance(live, dict) or type(live.get("frame_id")) is not int
                or live.get("frame_id") != fid or live.get("view") != "front"
                or live.get("coordinate_space") != "original_source_pixels"
                or not isinstance(live.get("assignment"), dict)):
            return None, {"reason": "invalid_recorded_assignment"}
        assignment = live["assignment"]
        if assignment.get("status") != "proximity_candidate":
            return None, {"reason": assignment.get("reason") or "no_front_assignment"}
    else:
        assignment = associate_rackets(row, bodies, size)["front"]

    index = assignment.get("candidate_index")
    if type(index) is not int or not 0 <= index < len(candidates):
        return None, {"reason": assignment.get("reason") or "invalid_candidate_index"}
    item = candidates[index]
    if (not current_detection(item, fid) or item.get("observed") is not True
            or item.get("source_frame_id") != fid or item.get("confidence", 0.) < .25
            or item.get("measurement_eligible") is False or declared_racket_view(item) not in (None, "front")
            or item.get("coordinate_space", "original_source_pixels") != "original_source_pixels"
            or not isinstance(item.get("keypoints"), dict)):
        return None, {"reason": "unqualified_racket_candidate"}
    if assignment["status"] != "legacy_single_candidate_unverified":
        grip, _ = qualified_point(item["keypoints"].get("grip_center"), fid)
        if (not grip or item.get("source") != "racket_pose_model"
                or obs.get("coordinate_space") != "original_source_pixels"):
            return None, {"reason": "unqualified_grip"}
        gap = min((math.dist(w, grip) for w in _wrists(bodies["front"])), default=math.inf)
        recorded = finite_number(assignment.get("grip_wrist_distance_px"))
        if recorded is None or not math.isclose(gap, recorded, abs_tol=1e-4):
            return None, {"reason": "grip_wrist_mismatch"}
        if any(math.dist(w, grip) <= gap for w in _wrists(bodies["back"])):
            return None, {"reason": "competing_back_wrist"}
    return item, dict(assignment)


def _front_box(row, bodies, size, min_score):
    """Never re-rank a rejected primary using a duplicate or an unassigned second box."""
    detections = row.get("rackets")
    if detections is not None and not isinstance(detections, (list, tuple)):
        return None
    item = detections[0] if detections else {}
    fid = row.get("frame_id")
    if (not current_detection(item, fid) or item.get("measurement_eligible") is False
            or declared_racket_view(item) not in (None, "front")):
        return None
    score = item.get("confidence", 0.)
    if min_score is not None and score < min_score:
        return None
    box = item.get("box", row.get("racket"))
    verified = False
    if valid_box(box):
        # Older journals could assign the identical detection to both roles.
        diagnostics = row.get("racket_detection_diagnostics")
        back_box = diagnostics.get("back_racket_box") if isinstance(diagnostics, dict) else None
        if valid_box(back_box) and tuple(box) == tuple(back_box):
            return None
        front, back = _wrists(bodies["front"]), _wrists(bodies["back"])
        if front and back:
            margin = math.hypot(*size) * VIEW_AMBIGUITY_RATIO if size else 0.
            if wrist_view(box, front, back, margin) != "front":
                return None
        point = (box[0]/2 + box[2]/2, box[1]/2 + box[3]/2)
        verified = (item.get("observed") is True and type(item.get("source_frame_id")) is int
                    and score >= .5 and item.get("box") is not None)
        bounds = tuple(box)
    elif min_score is None and isinstance(box, (list, tuple)) and len(box) == 2:
        point, bounds = finite_point(box), None
    else:
        return None
    if point is None:
        return None
    return FrontBox(point, bounds, item.get("source", "legacy"), item.get("track_id"), verified)


def _separated_offhand_torso(grip, body, dominant_hand, margin=0.):
    """Return current torso corners only when the separated off hand is nearer."""
    main = body.get(f"{dominant_hand}_wrist")
    other = body.get("left_wrist" if dominant_hand == "right" else "right_wrist")
    corners = [body.get(name) for name in
               ("left_shoulder", "right_shoulder", "right_hip", "left_hip")]
    if dominant_hand not in ("right", "left") or main is None or other is None or None in corners:
        return None
    width = max(math.dist(*corners[:2]), math.dist(*corners[2:]))
    if (width < 12 or math.dist(main, other) <= SEPARATE_HANDS_RATIO * width
            or math.dist(grip, main) <= math.dist(grip, other) + margin):
        return None
    return corners


def _unsupported_torso_point(point, grip, body, dominant_hand):
    """A shirt pattern can produce a convincing grip at the free hand."""
    corners = _separated_offhand_torso(grip, body, dominant_hand)
    if not corners:
        return False
    # Strict interior of a convex torso. Abstain on collapsed or crossed edges.
    x, y = point
    sides = [(b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])
             for a, b in zip(corners, corners[1:] + corners[:1])]
    return min(sides) > 0 or max(sides) < 0


def _weak_box_conflict(row, point, grip):
    """A present but weak tracked detection may contradict a landmark, never supply it."""
    items = row.get("rackets")
    if not isinstance(items, (list, tuple)) or not items:
        return False
    item = items[0]
    fid = row.get("frame_id")
    if (not current_detection(item, fid) or item.get("source_frame_id") != fid
            or item.get("observed") is not True or item.get("measurement_eligible") is not False
            or not item.get("temporal_recovery") or declared_racket_view(item) not in (None, "front")
            or not valid_box(item.get("box"))):
        return False
    box = item["box"]
    return (wrist_gap(box, [grip]) == 0
            and wrist_gap(box, [point]) > BOX_PADDING_RATIO * math.dist(box[:2], box[2:]))


def front_racket_measurement(row, *, min_box_score=None, dominant_hand="right"):
    """Single front observation for segmentation and kinematics. Never mutate a journal."""
    fid = row.get("frame_id")
    size = finite_point(row.get("source_frame_size"))
    if size and min(size) <= 0:
        size = None
    bodies = _bodies(row)
    box = _front_box(row, bodies, size, min_box_score)
    candidate, evidence = _front_candidate(row, bodies, size)
    if candidate is not None:
        pts = candidate["keypoints"]
        sweet, _ = qualified_point(pts.get("sweet_spot"), fid)
        top, _ = qualified_point(pts.get("head_top"), fid)
        point = sweet or top
        reason = None
        supporting_box = None
        if not point:
            reason = "no_current_landmark"
        elif evidence["status"] == "proximity_candidate":
            if box is not None and box.verified_detection:
                diagonal = math.dist(box.bounds[:2], box.bounds[2:])
                if wrist_gap(box.bounds, [point]) <= BOX_PADDING_RATIO * diagonal:
                    supporting_box = box
                elif wrist_gap(box.bounds, _wrists(bodies["front"])) <= .5 * diagonal:
                    reason = "landmark_outside_front_box"
            grip, _ = qualified_point(pts["grip_center"], fid)
            if not reason and not supporting_box:
                if evidence["grip_wrist_distance_px"] > 2 * math.dist(point, grip):
                    reason = "unsupported_distant_grip"
                elif _weak_box_conflict(row, point, grip):
                    reason = "landmark_conflicts_with_tracked_box"
                elif _unsupported_torso_point(point, grip, bodies["front"], dominant_hand):
                    reason = "unsupported_torso_landmark"
        if reason is None:
            return RacketMeasurement(tuple(point), "sweet_spot_7pt" if sweet else "head_top_7pt",
                                     evidence, tuple(sweet) if sweet else None, tuple(top) if top else None,
                                     candidate.get("track_id"), "racket_pose_model", supporting_box)
        evidence = dict(evidence, status="rejected", reason=reason)
    if box is None:
        return RacketMeasurement(None, "unavailable", evidence)
    return RacketMeasurement(box.center, "box_center", evidence, track_id=box.track_id,
                             source=box.source, box=box)


def _region_measurement(row, primary, region, digest, dominant_hand, min_box_score):
    """Check both source identities before reassociating the extra observations."""
    def missing(reason):
        return RacketMeasurement(None, 'unavailable', {'reason': reason})

    full = current_racket_pose(row)
    extra = full.get('speed_observation')
    if not isinstance(extra, dict) or extra.get('status') != 'observed':
        return missing('missing_speed_observation')
    size = row.get('source_frame_size')
    clock = row.get('source_time')
    bounds = region.get('box')
    if (not isinstance(clock, dict) or clock.get('source_kind') != 'video_file'
            or clock != full.get('source_time') or clock != extra.get('source_time')
            or not digest or full.get('model_sha256') != digest or extra.get('model_sha256') != digest
            or extra.get('coordinate_space') != 'original_source_pixels'
            or extra.get('input_region') != region or row.get('racket_speed_region', region) != region
            or region.get('policy_version') != REGION_VERSION or region.get('name') != 'front'
            or region.get('horizontal_flip') is not False or region.get('source_size') != size
            or not finite_point(size) or not valid_box(bounds)
            or not (0 <= bounds[0] < bounds[2] <= size[0] and 0 <= bounds[1] < bounds[3] <= size[1])):
        return missing('speed_observation_mismatch')
    # A crop can contain both views. Re-run the same wrist and box checks in
    # source coordinates, never trust its region name or the full-frame index.
    measured = front_racket_measurement(dict(row, racket_pose=extra, joint_racket_2d_live=None),
                                        dominant_hand=dominant_hand, min_box_score=min_box_score)
    if not measured.sweet_spot:
        return missing(measured.association.get('reason') or 'missing_fixed_point')
    item = extra['candidates'][measured.association['candidate_index']]
    grip, _ = qualified_point(item['keypoints'].get('grip_center'), row['frame_id'])
    box = item.get('box')
    x1, y1, x2, y2 = bounds
    if (item.get('input_region') != region or not grip or not valid_box(box)
            or not all(x1 < x < x2 and y1 < y < y2 for x, y in (measured.sweet_spot, grip))):
        return missing('landmark_outside_speed_region')
    if (primary.sweet_spot and primary.track_id is not None
            and primary.track_id != measured.track_id):
        return missing('conflicting_speed_tracks')
    # A plausible sweet spot does not validate a grip assigned to the free
    # hand. Keep close/two-handed wrists and independently corroborated grips.
    # measured.box is only populated for a current box supporting the landmark.
    support = measured.box
    if (not support or wrist_gap(support.bounds, [grip]) >
            BOX_PADDING_RATIO * math.dist(support.bounds[:2], support.bounds[2:])):
        margin = math.hypot(*size) * VIEW_AMBIGUITY_RATIO
        if _separated_offhand_torso(grip, _bodies(row)['front'], dominant_hand, margin):
            return RacketMeasurement(None, 'unavailable', dict(
                measured.association, status='rejected', reason='unsupported_offhand_grip'))
    edge = box[0] <= x1 or box[1] <= y1 or box[2] >= x2 or box[3] >= y2
    evidence = dict(measured.association, box_touches_region_edge=edge)
    return RacketMeasurement(measured.point, measured.kind, evidence, measured.sweet_spot,
                             measured.head_top, measured.track_id, 'racket_pose_front_region', measured.box)


def speed_measurements(rows, primary, session=None, *, dominant_hand='right', min_box_score=None):
    """Lock a single input region for the whole sequence, including missing frames."""
    model = ((session or {}).get('models') or {}).get('racket_pose')
    model = model if isinstance(model, dict) else {}
    region, digest = model.get('speed_region'), model.get('sha256')
    declared = 'speed_region' in model
    for row in rows:
        if region and digest:
            break
        pose = row.get('racket_pose')
        pose = pose if isinstance(pose, dict) else {}
        if 'racket_speed_region' in row or 'speed_observation' in pose:
            declared = True
            extra = pose.get('speed_observation')
            if region is None:
                region = row.get('racket_speed_region')
                if region is None and isinstance(extra, dict):
                    region = extra.get('input_region')
            digest = digest or pose.get('model_sha256')
    if not declared:
        return None, primary
    region = region if isinstance(region, dict) else {}
    return region, [_region_measurement(row, base, region, digest, dominant_hand, min_box_score)
                    for row, base in zip(rows, primary)]


def speed_point_kind(rows, session=None):
    """Lock measurement to the model's landmark even through detection holes."""
    model = ((session or {}).get('models') or {}).get('racket_pose')
    if isinstance(model, dict) and model.get('mode') in ('active', 'shadow'):
        return 'sweet_spot_7pt'
    if any(row.get('racket_pose') is not None or row.get('joint_racket_2d_live') is not None
           or 'racket_speed_region' in row
           for row in rows):
        return 'sweet_spot_7pt'
    # Detection-only journals have no anatomical point. Keep this distinct
    # legacy image proxy, never a fallback in a seven-point session.
    return 'box_center'


def feature_identity(feature):
    """The kind, source and explicit track of a feature, including legacy exports."""
    return (feature.get("racket_measurement_point_type", "box_center"),
            feature.get("racket_observation_source", "legacy"), feature.get("racket_track_id"))
