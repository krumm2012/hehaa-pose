"""Adapt only qualified current, unmerged observations from existing journals."""
import math

from joint_racket_2d_analysis import (
    BODY_POINTS, RACKET_POINTS, associate_rackets, current_racket_pose,
    qualified_point, source_seconds,
)
from racket_identity import front_racket_measurement, speed_measurements, valid_box
from racket_pose_regions import POLICY_VERSION

JOINTS = BODY_POINTS + ('nose', 'left_ear', 'right_ear')
VIEWS = ('front', 'back')


def adjacent(a, b):
    """Only neighbouring source frames with a qualified media interval."""
    return (b['continuous'] and b['frame_id'] == a['frame_id']+1
            and a['pts'] is not None and b['pts'] is not None and b['pts'] > a['pts'])


def points(raw, names, fid, size):
    result = {}
    rejected = {}
    for name in names:
        point = raw.get(name) if isinstance(raw, dict) else None
        xy, reason = qualified_point(point, fid)
        if xy and not all(0 <= x < limit for x, limit in zip(xy, size)):
            xy, reason = None, 'outside_source'
        if xy and point.get('source') in ('interpolated', 'predicted', 'projected', 'cached'):
            xy, reason = None, 'not_direct'
        if xy:
            result[name] = xy
        else:
            rejected[name] = reason
    return result, rejected


def add_region(options, row, bodies, obs, region, digest, hand, *, crop=None, angle=None, stage=0):
    """Reassociate one crop in source pixels. The ROI name is not a view label.

    A recorded speed pass must match the *frozen* region. Newly decoded
    passes are supplied with the region actually sliced from this frame.
    Neither pass modifies the speed or real-time association.
    """
    size, clock, fid = row.get('source_frame_size'), row.get('source_time'), row['frame_id']
    if (not digest or not isinstance(region, dict) or not isinstance(clock, dict)
            or clock.get('source_kind') != 'video_file' or clock.get('source_frame_id') != fid
            or not current_racket_pose(dict(row, racket_pose=obs))
            or obs.get('model_sha256') != digest or obs.get('source_time') != clock
            or obs.get('input_region') != region or region.get('source_size') != size
            or region.get('policy_version') != POLICY_VERSION or region.get('horizontal_flip') is not False
            or not valid_box(region.get('box'))):
        return
    x, y, x2, y2 = region['box']
    if not (0 <= x < x2 <= size[0] and 0 <= y < y2 <= size[1]):
        return
    if angle is None:
        full = current_racket_pose(row)
        if (region.get('name') != 'front' or row.get('racket_speed_region', region) != region
                or full.get('model_sha256') != digest or full.get('source_time') != clock
                or full.get('speed_observation') is not obs):
            return
    local = dict(row, racket_pose=obs, joint_racket_2d_live=None)
    if angle is not None:
        crop = front_racket_measurement(local, dominant_hand=hand)
    assoc = associate_rackets(local, bodies, size)
    for view in VIEWS:
        idx = assoc[view]['candidate_index']
        if idx is None or (view == 'front' and (not crop or not crop.sweet_spot
                                                or crop.association.get('candidate_index') != idx)):
            continue
        candidate = obs['candidates'][idx]
        if candidate.get('input_region') != region or not valid_box(candidate.get('box')):
            continue
        pts, missing = points(candidate['keypoints'], RACKET_POINTS, fid, size)
        if (len(pts) < 6 or not {'head_top', 'grip_center', 'sweet_spot'}.issubset(pts)
                or any(not (x+1 <= a < x2-1 and y+1 <= b < y2-1) for a, b in pts.values())):
            continue
        source = dict(source='front_crop' if angle is None else 'offline_crop',
                      candidate=idx, track_id=candidate.get('track_id'), missing=missing,
                      confidence=candidate['confidence'], box=candidate['box'], region=region,
                      rotation_ccw_deg=angle or 0, stage=stage)
        if not any(p == pts for p, _ in options[view]):
            options[view].append((pts, source))


def observations(rows, size, session, hand, *, collect=False):
    primary = [front_racket_measurement(row, dominant_hand=hand) for row in rows]
    region, crops = speed_measurements(rows, primary, session, dominant_hand=hand)
    model = (session.get('models') or {}).get('racket_pose') or {}
    expected = model.get('sha256') if isinstance(model, dict) else None
    frames = []
    for row, main, crop in zip(rows, primary, crops):
        fid = row['frame_id']
        pose = row.get('pose_observations') or {}
        if row.get('pose_observation_coordinate_space') != 'original_source_pixels':
            pose = {}
        bodies, rejected = {}, {}
        for view in VIEWS:
            bodies[view], rejected[view] = points(pose.get(view), JOINTS, fid, size)
        obs = current_racket_pose(row)
        if (not obs or obs.get('source_time') != row['source_time']
                or (expected and obs.get('model_sha256') != expected)):
            obs = {}
        assoc = associate_rackets(dict(row, racket_pose=obs), bodies, size)
        rackets, origins = {}, {}
        for view in VIEWS:
            index = assoc[view]['candidate_index']
            source = obs
            label = 'full'
            if view == 'front':
                # No box centres. A separate verified crop can supply a pose
                # for display; this never changes the locked speed source.
                if main.source != 'racket_pose_model' or main.association.get('candidate_index') != index:
                    index = None
                if index is None and obs and region and crop.sweet_spot:
                    source = obs['speed_observation']
                    index = crop.association['candidate_index']
                    label = 'front_crop'
            pts = {}
            if index is not None:
                candidate = source['candidates'][index]
                pts, missing = points(candidate['keypoints'], RACKET_POINTS, fid, size)
                if 'grip_center' not in pts:
                    pts = {}
                else:
                    origins[view] = dict(source=label, candidate=index, missing=missing,
                                         track_id=candidate.get('track_id'))
            rackets[view] = pts
        if all(rackets.values()) and math.dist(*(rackets[v]['grip_center'] for v in VIEWS)) < 1:
            rackets = {v: {} for v in VIEWS}
            origins = {}
        depth = row.get('player_depth') or {}
        shoes = {}
        if (isinstance(depth, dict) and depth.get('policy') == 'front_dark_shoe_edges_v1'
                and depth.get('geometry_sha256') == (session.get('camera_geometry') or {}).get('sha256')
                and type(depth.get('source_frame_id')) is int and depth['source_frame_id'] == fid
                and not depth.get('reason') and isinstance(depth.get('shoe_edges_px'), dict)):
            for side, pixel in depth['shoe_edges_px'].items():
                if (side in ('left', 'right') and isinstance(pixel, list) and len(pixel) == 2
                        and all(type(x) in (float, int) and 0 <= x < limit for x, limit in zip(pixel, size))):
                    shoes[side] = pixel
        frame = dict(frame_id=fid, pts=source_seconds(row), body=bodies, rejected=rejected, shoes=shoes,
                     observations=rackets, racket_sources=origins)
        if collect:
            options = {v: [] for v in VIEWS}
            for v, origin in origins.items():
                if origin['source'] == 'full':
                    item = obs['candidates'][origin['candidate']]
                    options[v].append((rackets[v], dict(origin, confidence=item['confidence'], box=item.get('box'))))
            if region and isinstance(model, dict) and region == model.get('speed_region'):
                add_region(options, row, bodies, obs.get('speed_observation'), region, expected, hand, crop=crop)
            frame['_options'] = options
        frames.append(frame)
    return frames
