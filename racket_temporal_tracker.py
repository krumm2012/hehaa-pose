"""Recover current low-score racket candidates using bounded front-view continuity.

Scores remain raw model scores. This does not synthesize missing observations or
validate contact timing/physical measurements.
"""
import math
from analysis_data_contracts import SOURCE_TIME_SCHEMA_VERSION
from observation_policy import finite_number
from joint_racket_2d_analysis import VIEW_AMBIGUITY_RATIO, declared_racket_view
from racket_identity import current_detection, qualified_joints, valid_box, wrist_gap


POLICY = "bounded_front_racket_continuity_v2"


def _arm_support(points, fid):
    fresh = {key: point for key, point in (points or {}).items()
             if isinstance(point, dict) and point.get("source_frame_id") == fid}
    for name, factor in (("wrist", 1.), ("elbow", 1.6), ("shoulder", 2.6)):
        arm = qualified_joints(fresh, fid, {name})
        if arm:
            return arm, name, factor
    return [], None, 1.


def _track(item):
    return item.get("source", "legacy"), item.get("track_id")


def _contains_center(box, other):
    return (box[0] <= other[0] / 2 + other[2] / 2 <= box[2] and
            box[1] <= other[1] / 2 + other[3] / 2 <= box[3])


def _disjoint(a, b):
    return a[0] > b[2] or b[0] > a[2] or a[1] > b[3] or b[1] > a[3]


def _current_front(item, fid):
    return (current_detection(item, fid) and valid_box(item.get("box"))
            and item.get("measurement_eligible") is not False
            and declared_racket_view(item) in (None, "front"))


class RacketTemporalTracker:
    def __init__(self, config):
        self.high = float(config.get('racket_confidence_threshold', .524))
        self.low = float(config.get('racket_temporal_recovery_min_confidence', .25))
        self.max_age = float(config.get('racket_temporal_recovery_max_seconds', .16))
        self.max_weak = int(config.get('racket_temporal_recovery_max_frames', 3))
        self.wrist_dist_ratio = float(config.get('racket_wrist_distance_ratio', .08))
        self.anchor = self.last = None
        self.weak_count = 0

    @staticmethod
    def _time(clock, fid):
        if (not isinstance(clock, dict) or type(clock.get('source_frame_id')) is not int
                or clock.get('source_frame_id') != fid or clock.get('source_kind') != 'video_file'
                or clock.get('schema_version', SOURCE_TIME_SCHEMA_VERSION) != SOURCE_TIME_SCHEMA_VERSION):
            return None
        if clock.get('basis') != 'media_pts' or clock.get('quality') != 'reported':
            return None
        value = finite_number(clock.get('timestamp_seconds'))
        return value if value is not None and value >= 0 else None

    def select(self, candidates, front_points, frame_id, source_time, frame_size, *, mirror_boxes=()):
        diag = {'policy': POLICY, 'recovered': False,
                'candidate_count': len(candidates), 'rejected': {}, 'accuracy_validated': False}
        diagonal = math.hypot(*frame_size)
        wrists, joint, factor = _arm_support(front_points, frame_id)
        t = self._time(source_time, frame_id)
        valid = []
        allowed_ratio = self.wrist_dist_ratio * factor
        for item in candidates:
            if not _current_front(item, frame_id) or 'confidence' not in item:
                continue
            box, score = item['box'], item['confidence']
            distance = wrist_gap(box, wrists)
            reason = None
            if distance > diagonal * allowed_ratio:
                if (score >= self.high and self.last is not None and t is not None and self.last['time'] is not None
                        and _track(item) == self.last['track'] and frame_id == self.last['fid'] + 1
                        and 0 < t - self.last['time'] <= .12):
                    old = self.last['box']
                    step = math.hypot((box[0]+box[2]-old[0]-old[2])/2, (box[1]+box[3]-old[1]-old[3])/2)
                    if step <= diagonal * .10:
                        distance = step
                    else:
                        reason = f"no_fresh_front_{joint or 'wrist'}"
                else:
                    reason = f"no_fresh_front_{joint or 'wrist'}"
            elif score < self.low: reason = 'below_recovery_floor'
            elif score < self.high:
                if self.anchor is None or self.last is None: reason = 'no_contiguous_anchor'
                elif _track(item) != self.last['track']: reason = 'track_changed'
                elif t is None or self.anchor['time'] is None or self.last['time'] is None: reason = 'missing_media_clock'
                elif frame_id != self.last['fid'] + 1: reason = 'frame_gap'
                elif not 0 < t-self.last['time'] <= .08: reason = 'invalid_time_step'
                elif t-self.anchor['time'] > self.max_age or self.weak_count >= self.max_weak: reason = 'anchor_expired'
                else:
                    old = self.last['box']
                    step = math.hypot((box[0]+box[2]-old[0]-old[2])/2,
                                      (box[1]+box[3]-old[1]-old[3])/2)
                    ratio = ((box[2]-box[0])*(box[3]-box[1])) / ((old[2]-old[0])*(old[3]-old[1]))
                    if step > diagonal*.06 or not 1/3 <= ratio <= 3: reason = 'geometry_discontinuity'
            if reason:
                diag['rejected'][reason] = diag['rejected'].get(reason, 0) + 1
            else: valid.append((score, -distance, item))
        if not valid:
            self.last = None
            return None, diag
        _, _, selected = max(valid, key=lambda entry: entry[:2])
        # A high-scoring third box can appear in the mirror between the two
        # real detections. Only prefer a continuous alternative when the new
        # box is disjoint from a fresh anchor and the alternative is on the hand.
        if (len(valid) > 1 and tuple(selected['box']) in mirror_boxes
                and self.last is not None and self.last is self.anchor
                and self.last['fid'] + 1 == frame_id and t is not None
                and self.last['time'] is not None and 0 < t - self.last['time'] <= .08
                and _track(selected) == self.last['track'] and _disjoint(selected['box'], self.last['box'])
                and joint == 'wrist'):
            old = self.last['box']
            matches = [(score, gap, item) for score, gap, item in valid
                       if tuple(item['box']) not in mirror_boxes and _track(item) == self.last['track']
                       and wrist_gap(item['box'], wrists) <= diagonal * VIEW_AMBIGUITY_RATIO
                       and _contains_center(old, item['box']) and _contains_center(item['box'], old)]
            if matches:
                _, _, selected = max(matches, key=lambda entry: entry[:2])
                diag['mirror_jump_avoided'] = True
        result = dict(selected, observed=True, source_frame_id=frame_id)
        state = {'box': list(selected['box']), 'fid': frame_id, 'time': t, 'track': _track(selected)}
        if selected['confidence'] >= self.high:
            self.anchor = state
            self.weak_count = 0
        else:
            self.weak_count += 1
            result['temporal_recovery'] = {'policy': diag['policy'],
                'anchor_source_frame_id': self.anchor['fid'],
                'anchor_age_seconds': t-self.anchor['time'], 'weak_frame_count': self.weak_count}
            result['measurement_eligible'] = False
            diag['recovered'] = True
        self.last = state
        diag['selected_box'] = result['box']
        return result, diag

    def recover_backward(self, frames_candidates, front_points_by_fid, clock_by_fid, frame_size, anchor_fid):
        """Recover weak candidates prior to a strong anchor using backward bounded continuity."""
        diag = {'policy': POLICY, 'direction': 'backward',
                'recovered_count': 0, 'rejected': {}, 'accuracy_validated': False}
        anchor_cand = frames_candidates.get(anchor_fid)
        if not _current_front(anchor_cand, anchor_fid) or anchor_cand.get('confidence', 0) < self.high:
            return {}, diag
        anchor_time = self._time(clock_by_fid.get(anchor_fid), anchor_fid)
        if anchor_time is None:
            return {}, diag
        diagonal = math.hypot(*frame_size)
        recovered = {}
        last_box = anchor_cand['box']
        last_time = anchor_time
        weak_count = 0
        for step in range(1, self.max_weak + 1):
            fid = anchor_fid - step
            if fid not in frames_candidates:
                break
            t = self._time(clock_by_fid.get(fid), fid)
            if t is None or not 0 < last_time - t <= .08 or anchor_time - t > self.max_age:
                break
            wrists, _, factor = _arm_support(front_points_by_fid.get(fid), fid)
            allowed_ratio = self.wrist_dist_ratio * factor
            cands = frames_candidates[fid]
            if isinstance(cands, dict):
                cands = [cands]
            valid = []
            for item in cands:
                if (not _current_front(item, fid) or _track(item) != _track(anchor_cand)
                        or item.get('confidence', 0) < self.low):
                    continue
                box, score = item['box'], item['confidence']
                distance = wrist_gap(box, wrists)
                if distance > diagonal * allowed_ratio:
                    continue
                step_dist = math.hypot((box[0]+box[2]-last_box[0]-last_box[2])/2,
                                       (box[1]+box[3]-last_box[1]-last_box[3])/2)
                ratio = ((box[2]-box[0])*(box[3]-box[1])) / ((last_box[2]-last_box[0])*(last_box[3]-last_box[1]))
                if step_dist > diagonal * .06 or not 1/3 <= ratio <= 3:
                    continue
                valid.append((score, -distance, item))
            if not valid:
                break
            _, _, selected = max(valid, key=lambda entry: entry[:2])
            weak_count += 1
            result = dict(selected, observed=True, source_frame_id=fid, measurement_eligible=False,
                          temporal_recovery={
                              'policy': diag['policy'],
                              'direction': 'backward',
                              'anchor_source_frame_id': anchor_fid,
                              'anchor_age_seconds': anchor_time - t,
                              'weak_frame_count': weak_count,
                          })
            recovered[fid] = result
            last_box = selected['box']
            last_time = t
        diag['recovered_count'] = len(recovered)
        return recovered, diag
