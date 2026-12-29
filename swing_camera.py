"""Frozen, distortion-aware camera for a horizontal racket chord, independent of ankle H."""
import json
import math
from pathlib import Path

import numpy as np

from camera_geometry import geometry_sha256
from ground_reference import map_point_at_height
from observation_policy import finite_number

MODEL = 'fixed_pitch_seven_point_v1'


def configured_profile(config, stream_id, size):
    name = (config.get('swing_camera_profiles') or {}).get(stream_id)
    if not name or (config.get('roi_settings') or {}).get('history_key'):
        return None
    if Path(name).name != name or not name.endswith('.json'):
        raise ValueError('Invalid swing camera profile name')
    profile = json.loads((Path(__file__).parent / 'validation' / name).read_text(encoding='utf-8'))
    if profile['stream_id'] != stream_id:
        raise ValueError('Swing camera profile stream mismatch')
    return profile if profile['image_size'] == list(size) else None


def projection(profile):
    """Reproject ABC and reflected ABCD. World +Z is down, direct D is not observed."""
    if (profile['schema'] != 'tennis.camera-geometry-reference.v1'
            or profile['usage'] != 'swing_horizontal_estimate'
            or profile['ground_model'] != 'isosceles_trapezoid'
            or profile['pitch_reference'] != 'optical_axis_down_from_horizontal'):
        raise ValueError('unsupported camera model')
    d, fit, lens = profile['ground_distances_m'], profile['fit'], profile['intrinsics']
    h, pitch = profile['camera_height_m'], math.radians(profile['camera_pitch_deg'])
    width, near = d['AB'], d['CD']
    offset = (width - near) / 2
    length = math.sqrt(d['AD']**2 - offset**2)
    points = np.array([[0.,0.,0.], [width,0.,0.], [width-offset,length,0.], [offset,length,0.]])
    for pair in ('AB','CD','AD','BC','AC','BD'):
        a, b = ['ABCD'.index(c) for c in pair]
        if not math.isclose(math.dist(points[a], points[b]), d[pair]):
            raise ValueError('inconsistent trapezoid')
    yaw, roll = fit['yaw_rad'], fit['roll_rad']
    right = np.array([math.cos(yaw), math.sin(yaw), 0.])
    forward = np.array([math.cos(pitch)*math.sin(yaw), -math.cos(pitch)*math.cos(yaw), math.sin(pitch)])
    axis = math.cos(roll)*right + math.sin(roll)*np.cross(forward, right)
    rotation = np.stack([axis, np.cross(forward, axis), forward])
    center = np.array([fit['camera_x_m'], fit['camera_y_m'], -h])
    theta, phi = fit['mirror_azimuth_rad'], fit['mirror_tilt_rad']
    normal = np.array([math.sin(theta)*math.cos(phi), math.cos(theta)*math.cos(phi), math.sin(phi)])
    reflected = points - 2*np.outer(points@normal - fit['mirror_offset_m'], normal)
    rays = (np.vstack((points[:3], reflected)) - center) @ rotation.T
    f, k = lens['f_px'], lens['k1']
    cx, cy = lens['principal_point_px']
    if (min(width, near, length, h, f) <= 0 or not 0 < pitch < math.pi/2
            or np.any(rays[:,2] <= 0) or not 0 < profile['tolerance_px'] <= 10):
        raise ValueError('invalid swing camera parameters')
    xy = rays[:,:2] / rays[:,2:]
    pred = [cx, cy] + f*xy*(1+k*np.sum(xy**2, axis=1, keepdims=True))
    obs = profile['observations']
    observed = np.array([obs['front_px'][n] for n in 'ABC'] + [obs['mirror_px'][n] for n in 'ABCD'])
    if observed.shape != (7,2) or not np.all((observed >= 0) & (observed < profile['image_size'])):
        raise ValueError('invalid seven-point observation')
    errors = np.linalg.norm(pred-observed, axis=1)
    if not np.isfinite(errors).all():
        raise ValueError('nonfinite reprojection')
    audit = dict(model=MODEL, profile_sha256=geometry_sha256(profile), stream_id=profile['stream_id'],
                 camera_height_m=h, camera_pitch_deg=profile['camera_pitch_deg'], accuracy_validated=False,
                 tolerance_px=profile['tolerance_px'], max_reprojection_px=float(errors.max()),
                 rms_reprojection_px=float(np.sqrt(np.mean(errors**2))))
    if audit['max_reprojection_px'] > audit['tolerance_px']:
        return dict(audit, eligible=False, reason='projection_model_inconsistent')
    # Inverse pinhole projection is valid only after undoing radial distortion.
    K = np.array([[f,0,cx], [0,f,cy], [0,0,1.]])
    inverse = np.linalg.inv(K @ np.column_stack((rotation[:,:2], -rotation@center)))
    return dict(audit, eligible=True, reason=None, camera_xy_m=center[:2].tolist(),
                fitted_image_to_ground=inverse.tolist(), footprint_m=points[:,:2].tolist())


def session_projection(session, frames):
    camera = session.get('camera_geometry')
    if not isinstance(camera, dict) or 'swing_camera' not in camera:
        return None
    rejected = dict(model=MODEL, eligible=False, accuracy_validated=False)
    try:
        if camera['sha256'] != geometry_sha256({k:v for k,v in camera.items() if k != 'sha256'}):
            return dict(rejected, reason='camera_geometry_hash_mismatch')
        profile = camera['swing_camera']
        if (camera['status'] != 'resolved' or camera['stream_id'] != profile['stream_id']
                or session.get('stream_id') != camera['stream_id']):
            return dict(rejected, reason='source_binding_mismatch')
        size = profile['image_size']
        if camera['frame_size'] != size or any(list(row.get('source_frame_size', size)) != size for row in frames):
            return dict(rejected, reason='source_image_size_mismatch')
        return projection(profile)
    except (KeyError, TypeError, ValueError, ArithmeticError, IndexError, np.linalg.LinAlgError):
        return dict(rejected, reason='invalid_calibration_snapshot')


def ideal_point(profile, point):
    """Invert r_d = r(1+k1*r²) on the central monotone branch only."""
    if point is None or not all(0 <= v < bound for v, bound in zip(point, profile['image_size'])):
        return None
    lens = profile['intrinsics']
    cx, cy = lens['principal_point_px']
    f, k = lens['f_px'], lens['k1']
    x, y = point[0]-cx, point[1]-cy
    rd = math.hypot(x, y)/f
    if not rd or not k:
        return point
    lo, hi = 0., math.sqrt(-1/(3*k)) if k < 0 else rd
    if hi*(1+k*hi*hi) < rd:
        return None
    for _ in range(44):
        mid = (lo+hi)/2
        if mid*(1+k*mid*mid) < rd:
            lo = mid
        else:
            hi = mid
    return cx+x*mid/rd, cy+y*mid/rd


def supports(audit, p0, p1, height):
    h = finite_number(height)
    if h is None or not 0 <= h < audit['camera_height_m']:
        return None
    matrix = audit['fitted_image_to_ground']
    corners = audit['footprint_m']
    offset, length = corners[3]
    for point in (p0, p1):
        if point is None or sum(a*b for a,b in zip(matrix[2], (*point, 1.))) <= 0:
            return False
        try:
            x, y = map_point_at_height(matrix, point, h, audit['camera_height_m'], audit['camera_xy_m'])
        except ValueError:
            return False
        margin = offset*y/length
        if not (-1e-8 <= y <= length+1e-8 and margin-1e-8 <= x <= corners[1][0]-margin+1e-8):
            return False
    return True
