"""Court 1 floor-depth proxy from two raw shoe edges, never a contact or scoring signal."""
from collections import Counter
import math
from statistics import median

import cv2
import numpy as np

from ground_reference import map_point
from observation_policy import finite_number, qualified_front_point
from swing_camera import ideal_point, session_projection, supports

POLICY = 'front_dark_shoe_edges_v1'


def wall_depth(config, stream_id):
    if stream_id != 'court01-main':
        return None
    value = finite_number((config.get('mirror_wall_depth_m') or {}).get(stream_id))
    return value if value is not None and value > 0 else None


def _edge(image, ankle):
    # Only the crop boundaries are integral. Retain subpixel contour statistics.
    x, y = ankle[:2]
    if not (80 <= x < image.shape[1]-81 and 12 <= y < image.shape[0]-91):
        return None
    x0, y0 = round(x)-80, round(y)-12
    roi = cv2.cvtColor(image[y0:y0+103, x0:x0+161], cv2.COLOR_BGR2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((roi < 65).astype(np.uint8))
    label = labels[12, 80]
    if not label:
        return None
    u, _, w, h, area = stats[label]
    if u == 0 or u+w == roi.shape[1] or min(w, h) < 18 or h > 99 or w > 128 or area < 250:
        return None
    yy, xx = np.where(labels == label)
    bottom = yy >= yy.max()-2
    if bottom.sum() < 8:
        return None
    return [float(x0+np.median(xx[bottom])), float(y0+np.median(yy[bottom]))]


class PlayerDepth:
    """Prepared once per session, reads only two small ROIs while the slot is owned."""
    def __init__(self, session):
        camera = session.get('camera_geometry') or {}
        self.audit = session_projection(session, [])
        self.wall = camera.get('mirror_wall_depth_m')
        self.digest = camera.get('sha256')
        self.profile = camera.get('swing_camera')
        if self.audit and self.audit['eligible']:
            theta = self.profile['fit']['mirror_azimuth_rad']
            self.normal = (math.sin(theta), math.cos(theta))

    @classmethod
    def for_session(cls, session):
        camera = (session or {}).get('camera_geometry') or {}
        if (camera.get('stream_id') == 'court01-main' and camera.get('swing_camera')
                and (finite_number(camera.get('mirror_wall_depth_m')) or 0) > 0):
            return cls(session)
        return None

    def observe(self, frame, image, slot_frame_id):
        fid = frame['frame_id']
        result = dict(policy=POLICY, source_frame_id=fid, geometry_sha256=self.digest,
                      player_y_m=None, distance_to_mirror_m=None, virtual_y_m=None,
                      shoe_edges_px={}, ground_contact_verified=False, accuracy_validated=False,
                      coach_eligible=False, reason=None)
        if not self.audit['eligible']:
            return dict(result, reason=self.audit['reason'])
        source_id = (frame.get('source_time') or {}).get('source_frame_id')
        if (type(fid) is not int or fid < 0 or slot_frame_id != fid or type(source_id) is not int or source_id != fid
                or frame.get('pose_observation_coordinate_space') != 'original_source_pixels'
                or frame.get('source_frame_size') != self.profile['image_size']
                or list(image.shape[1::-1]) != self.profile['image_size']):
            return dict(result, reason='unverified_source')
        front = (frame.get('pose_observations') or {}).get('front') or {}
        points = result['shoe_edges_px']
        for side in ('left', 'right'):
            ankle = front.get(side+'_ankle')
            point, reason = qualified_front_point(ankle, fid, minimum_score=.5)
            if reason or ankle.get('source_frame_id') != fid:
                return dict(result, reason='unverified_ankle', rejected_side=side, detail=reason or 'missing_frame_id')
            edge = _edge(image, point)
            if edge is None:
                return dict(result, reason='shoe_not_resolved', rejected_side=side)
            points[side] = edge
        if math.dist(points['left'], points['right']) < 18:
            return dict(result, reason='shoes_overlap')
        left, right = [ideal_point(self.profile, points[side]) for side in ('left', 'right')]
        if not supports(self.audit, left, right, 0.):
            return dict(result, reason='outside_footprint')
        matrix = self.audit['fitted_image_to_ground']
        center = [(x+y)/2 for x,y in zip(map_point(matrix, left), map_point(matrix, right))]
        depth = sum((c-q)*n for c,q,n in zip(self.audit['camera_xy_m'], center, self.normal))
        if not 0 < depth < self.wall:
            return dict(result, reason='invalid_depth')
        return dict(result, midpoint_xy_m=center, player_y_m=depth,
                    distance_to_mirror_m=self.wall-depth, virtual_y_m=2*self.wall-depth)


def attach_event_depth(event, frames, session):
    """Persist a compact track for the exact event window, including missing values."""
    event.pop('player_depth', None)
    camera = (session or {}).get('camera_geometry') or {}
    wall = finite_number(camera.get('mirror_wall_depth_m'))
    if wall is None or wall <= 0 or camera.get('stream_id') != 'court01-main':
        return
    audit = session_projection(session, [])
    if not audit or not audit['eligible']:
        return
    start, end, contact = (event[k] for k in ('start_frame', 'end_frame', 'contact_frame'))
    by_id = {}
    for frame in frames:
        fid = frame['frame_id']
        if not start <= fid <= end:
            continue
        row = frame.get('player_depth') or {}
        y = finite_number(row.get('player_y_m'))
        reason = row.get('reason')
        if (row.get('policy') != POLICY or row.get('geometry_sha256') != camera['sha256']
                or row.get('source_frame_id') != fid or (frame.get('source_time') or {}).get('source_frame_id') != fid
                or frame.get('source_frame_size') != camera['frame_size'] or fid in by_id):
            reason = 'unverified_source'
        elif y is None or not 0 < y < wall:
            reason = reason or 'invalid_depth'
        by_id[fid] = (None if reason else y, reason)
    track = [[fid, *by_id[fid]] for fid in sorted(by_id)]
    depths = [y for y,reason in by_id.values() if y is not None]
    y, reason = by_id.get(contact, (None, 'missing_frame'))
    event['player_depth'] = dict(
        policy=POLICY, geometry_sha256=camera['sha256'], wall_y_m=wall,
        contact_frame=contact, player_y_m=y, distance_to_mirror_m=wall-y if y is not None else None,
        virtual_y_m=2*wall-y if y is not None else None, reason=reason,
        median_player_y_m=median(depths) if depths else None,
        valid_frames=len(depths), observed_frames=len(by_id), missing_frames=end-start+1-len(by_id),
        exclusions=dict(Counter(r for _,r in by_id.values() if r)), track=track,
        accuracy_validated=False, ground_contact_verified=False, coach_eligible=False)
