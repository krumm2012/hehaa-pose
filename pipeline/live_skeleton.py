"""Causal, display-only stereo. No images, model calls, inferred points or scores."""
from collections import deque
import math
from statistics import median

import cv2
import numpy as np

from analysis_data_contracts import SOURCE_TIME_SCHEMA_VERSION
from image_motion_measurements import MAX_INTERVAL_RATIO, MIN_INTERVAL_RATIO, MIN_NEIGHBORS
from joint_racket_2d_analysis import source_seconds
from reconstruction.body import ANCHORS, SCENE_LIMIT, _pairs
from reconstruction.camera import frozen_camera
from reconstruction.head import EARS, estimate
from reconstruction.observations import JOINTS, VIEWS, points

TORSO = ANCHORS[:4]
SIDES = ('left_', 'right_')
MAX_IDENTITY_HOLD = 6


def _polygon(vertices, size):
    if not vertices:
        return None
    pts = np.array(vertices, dtype=np.float32)
    if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all()
            or np.any(pts < 0) or np.any(pts > 1) or cv2.contourArea(pts) <= 0):
        raise ValueError('Invalid frozen mirror boundary')
    pts *= size
    return pts


def _torso_length(joints):
    lengths = [math.dist(joints[s+'shoulder'], joints[s+'hip']) for s in SIDES
               if s+'shoulder' in joints and s+'hip' in joints]
    return median(lengths) if lengths else 0.


def _mirror_agrees(body, previous):
    # Compare like-for-like anchors so an occluded hip cannot move the centroid.
    # Test the image-space switch even if the new rays happen to intersect.
    shifts, lateral = {}, {}
    for view in VIEWS:
        row, old = body[view], previous[view]
        scale = max(_torso_length(row), _torso_length(old))
        common = [k for k in TORSO if k in row and k in old]
        if len(common) < 2 or not scale:
            return False
        shifts[view] = median(math.dist(row[k], old[k]) for k in common) / scale
        lateral[view] = median(row[k][0]-old[k][0] for k in common) / scale
    # In original pixels the two torsos share the same lateral axis. Allow
    # jitter and genuine translation, including a fast move in both views.
    front, back = shifts['front'], shifts['back']
    opposed = abs(lateral['back']-lateral['front']) > max(.08, .67*(front+back))
    return back <= max(.08, 2*front) and not opposed


def _torso_consistent(joints, length):
    if sum(k in joints for k in TORSO) < 3 or not .18 < length < .95:
        return False
    for joint in ('shoulder', 'hip'):
        left, right = ('left_'+joint, 'right_'+joint)
        if left in joints and right in joints:
            if not .12 < math.dist(joints[left], joints[right])/length < 1.45:
                return False
    return all(.60 < math.dist(joints[s+'shoulder'], joints[s+'hip'])/length < 1.4
               for s in SIDES if s+'shoulder' in joints and s+'hip' in joints)


def _screen_limbs(joints, length, reasons, pose, previous):
    def reject(name, reason):
        if name in joints:
            del joints[name]
            reasons[name] = reason

    for s in SIDES:
        shoulder, elbow, wrist = (s+k for k in ('shoulder', 'elbow', 'wrist'))
        # Broad ratios handle scale changes without fitting a future clip.
        # Never allow a rejected proximal joint to leave a floating wrist.
        for start, end, low, high in (
            (shoulder, elbow, .24, .90), (elbow, wrist, .22, .80),
            (s+'hip', s+'knee', .32, 1.35), (s+'knee', s+'ankle', .32, 1.35),
        ):
            if start not in joints:
                reject(end, 'missing_parent')
            elif end in joints and not low < math.dist(joints[start], joints[end])/length < high:
                reject(end, 'bone_outlier')
        if not all(k in joints and k in previous for k in (shoulder, elbow, wrist)):
            continue
        # A fast wrist alone is normal. Only suppress a weak *joint* elbow and
        # wrist jump relative to the same shoulder on adjacent reported PTS.
        confidence = min(pose[v][k]['confidence'] for v in VIEWS for k in (elbow, wrist))
        if confidence >= .75:
            continue
        def jump(key):
            return math.dist(joints[key]-joints[shoulder], previous[key]-previous[shoulder])/length
        if jump(elbow) > .36 and jump(wrist) > .55:
            reject(elbow, 'arm_jump')
            reject(wrist, 'arm_jump')


class LiveSkeleton:
    """One binding per run. Each result contains only this exposure's direct pairs."""

    def __init__(self, session, size):
        self.session_id = session['session_id']
        self.size = list(size)
        self.camera = frozen_camera(session, size)
        geometry = session.get('camera_geometry') or {}
        mirror = (geometry.get('dual_view') or {}).get('mirror_view') or {}
        self.polygon = _polygon(mirror.get('polygon'), self.size)
        self.mask = _polygon(mirror.get('mask_polygon'), self.size)
        if self.polygon is None:
            self.camera = None
        self.intervals = deque(maxlen=12)
        self.reset()

    def reset(self):
        self.last_source = None
        self.identity = None
        self.previous_joints = None
        self.intervals.clear()

    def _adjacent(self, fid, pts, stream_rate):
        if self.last_source is None:
            return False
        old_id, old_pts, old_rate = self.last_source
        if fid != old_id+1:
            return False
        if pts is None or old_pts is None:
            return stream_rate is not None and stream_rate == old_rate
        dt = pts - old_pts
        if not 0 < dt <= .12:
            return False
        if len(self.intervals) >= MIN_NEIGHBORS:
            ratio = dt/median(self.intervals)
            if not MIN_INTERVAL_RATIO <= ratio <= MAX_INTERVAL_RATIO:
                return False
        self.intervals.append(dt)
        return True

    def update(self, row):
        fid, clock = row.get('frame_id'), row.get('source_time')
        result = dict(frame_id=fid, joints={}, reason=None, anchor_px=None, continuous=False,
                      rejections={}, source_time=None, accuracy_validated=False, coach_eligible=False)

        def fallback(reason):
            self.reset()
            result['reason'] = reason
            return result

        if (row.get('session_id') != self.session_id or type(fid) is not int or fid < 0
                or not isinstance(clock, dict) or clock.get('schema_version') != SOURCE_TIME_SCHEMA_VERSION
                or clock.get('source_kind') not in ('stream', 'video_file')
                or type(clock.get('source_frame_id')) is not int or clock['source_frame_id'] != fid):
            return fallback('source_mismatch')
        result['source_time'] = dict(clock)
        seconds = clock.get('timestamp_seconds')
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
            result['source_time']['timestamp_seconds'] = None
        if self.camera is None:
            return fallback('no_calibration')
        if row.get('source_frame_size') != self.size:
            return fallback('size_mismatch')
        pose = row.get('pose_observations')
        if not isinstance(pose, dict) or row.get('pose_observation_coordinate_space') != 'original_source_pixels':
            return fallback('no_views')

        # Stream frame order can veto an identity switch. It never authorizes
        # a motion window, supplies a 3D point, or turns nominal time into PTS.
        stream_rate = clock.get('nominal_fps')
        ordered_stream = (clock['source_kind'] == 'stream' and clock.get('basis') == 'nominal_fps'
                          and clock.get('quality') == 'estimated'
                          and type(stream_rate) in (float, int) and math.isfinite(stream_rate)
                          and stream_rate > 0 and result['source_time']['timestamp_seconds'] is not None)
        pts = source_seconds(row)
        if not ordered_stream:
            stream_rate = None
        if not self._adjacent(fid, pts, stream_rate):
            self.reset()
        self.last_source = fid, pts, stream_rate
        body = {v: points(pose.get(v), JOINTS, fid, self.size)[0] for v in VIEWS}
        if not all(body.values()):
            return fallback('no_views')
        outside = {k for k, p in body['back'].items()
                   if cv2.pointPolygonTest(self.polygon, tuple(p), False) < 0
                   or (self.mask is not None and cv2.pointPolygonTest(self.mask, tuple(p), False) >= 0)}
        if outside.intersection(TORSO):
            return fallback('outside_mirror')
        for key in outside:
            del body['back'][key]
        if self.identity and not _mirror_agrees(body, self.identity[1]):
            # Do not "learn" the replacement person on the second suspect
            # frame. Keep just the last accepted 2D torso as a bounded veto.
            self.previous_joints = None
            if fid-self.identity[0] >= MAX_IDENTITY_HOLD:
                self.reset()
            result['reason'] = 'mirror_jump'
            return result

        frame = dict(body=body)
        joints = _pairs(self.camera, frame, batch=True)
        anchor = frame['anchor_px']
        result['anchor_px'] = round(anchor, 3) if anchor is not None else None
        result['rejections'] = frame['joint_rejections']
        result['rejections'].update({k: 'outside_mirror' for k in outside})
        if anchor is None or anchor > SCENE_LIMIT*self.camera.scale:
            return fallback('anchor_conflict')
        length = _torso_length(joints)
        if not _torso_consistent(joints, length):
            return fallback('torso_conflict')
        _screen_limbs(joints, length, result['rejections'], pose, self.previous_joints or {})
        # Only draw the midpoint of two *paired* ears. The one-ear and prior
        # branches of the offline estimator are deliberately unreachable.
        if all(k in joints for k in EARS):
            head = estimate(self.camera, dict(body=body, joints=joints), None)
            if head:
                result['head_marker'] = dict(head, center_m=head['center_m'].tolist())
        result['continuous'] = self.previous_joints is not None
        result['joints'] = {k: x.tolist() for k, x in joints.items()}
        if pts is not None or ordered_stream:
            torso = {v: {k: body[v][k] for k in TORSO if k in body[v]} for v in VIEWS}
            self.identity = fid, torso
        if pts is not None:
            self.previous_joints = joints
        return result
