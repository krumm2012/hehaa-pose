"""Check a frozen, original-pixel calibration before estimating an elevated chord."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from camera_geometry import geometry_sha256
from ground_reference import map_point_at_height, normalize_calibration, validate_homography_matrix
from image_motion_measurements import DEFAULT_SPEED_CAMERA_HEIGHT_M
from observation_policy import finite_number

POLICY_VERSION = 'front_chord_v3_height_plane_rigid_fit'


@lru_cache(maxsize=64)
def _camera_closure(matrix, points, image_size, width, length, height):
    """Fit a conditional pinhole model without replacing the recorded H.

    G maps metres to centered pixels. After scaling its third row by f the
    first two columns must be equal-length orthogonal vectors. A ground
    direction perpendicular to the depth gradient gives their common length L.
    Their triple product with the origin must have magnitude L³ * camera height.
    This fixes f even for frontal/affine views, without dividing by a vanishing
    point at infinity. With noisy corners use it only to initialize the fit.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    center = np.array(image_size, float) / 2
    g = np.linalg.inv(matrix)
    if g[2, 2] < 0:
        g = -g
    g[:2] -= np.outer(center, g[2])
    depth = g[2, :2]
    u, v = g[:2, :2].T
    z1, z2 = depth
    z_norm = np.linalg.norm(depth)
    if z_norm > 1e-12 * np.linalg.norm(g[:2, :2]):
        scale = np.linalg.norm(g[:2, :2] @ np.array([-z2, z1])) / z_norm
    else:
        scale = np.linalg.norm(g[:2, :2]) / math.sqrt(2)
    focal = height * scale**3 / abs(np.linalg.det(g))
    world = np.array([[0., 0., 0.], [width, 0., 0.], [width, length, 0.], [0., length, 0.]])
    observed = np.asarray(points)
    # Either winding is legal. Choose the side of the plane that keeps all
    # four points in front of the camera. Height is fixed, never estimated.
    camera_z = -math.copysign(height, np.linalg.det(g))

    def sensor_points(x):
        return Rotation.from_rotvec(x[:3]).apply(world - [x[3], x[4], camera_z])

    def residuals(x):
        p = sensor_points(x)
        return (center + x[5] * p[:, :2] / np.maximum(p[:, 2:], 1e-9) - observed).ravel()

    best = None
    for seed in (focal, max(image_size), max(image_size) / 2):
        metric = g.copy() / scale
        metric[2] *= seed
        left, _, right = np.linalg.svd(metric[:, :2], full_matrices=False)
        axes = left @ right
        rotation = Rotation.from_matrix(np.column_stack((axes, np.cross(*axes.T))))
        camera_xy = -axes.T @ metric[:, 2]
        start = np.r_[rotation.as_rotvec(), camera_xy, seed]
        fit = least_squares(residuals, start, x_scale='jac', max_nfev=200,
                            bounds=([-np.inf]*5 + [0.], np.inf))
        if (fit.success and np.isfinite(fit.cost) and np.all(sensor_points(fit.x)[:, 2] > 0)
                and (best is None or fit.cost < best.cost)):
            best = fit
            if fit.cost < 1e-16:
                break
    if best is None:
        raise ValueError('no finite forward camera fit')
    errors = np.linalg.norm(best.fun.reshape(4, 2), axis=1)
    # This is the inverse of the fitted camera's floor projection, not
    # the four-corner interpolant. Keep the sign of inverse depth: a ray
    # pointing above the horizon must not map to a point behind the camera.
    rotation = Rotation.from_rotvec(best.x[:3]).as_matrix()
    camera = np.r_[best.x[3:5], camera_z]
    intrinsic = np.array([[best.x[5], 0., center[0]], [0., best.x[5], center[1]], [0., 0., 1.]])
    ground_to_image = intrinsic @ np.column_stack((rotation[:, :2], -rotation @ camera))
    image_to_ground = np.linalg.inv(ground_to_image) * ground_to_image[2, 2]
    if not validate_homography_matrix(image_to_ground)[0]:
        raise ValueError('unstable fitted camera projection')

    # A separate check independent of the height assumption. Either constraint
    # may leave focal length undetermined (e.g. a fronto-parallel rectangle).
    def focal_squared(numerator, denominator):
        return float(numerator / denominator) if abs(denominator) > 1e-12 * (scale/focal)**2 else None

    orthogonal = focal_squared(-(u @ v), z1*z2)
    equal = focal_squared(v @ v - u @ u, z1*z1 - z2*z2)
    angle = None
    if equal is not None and equal > 0:
        a, b = np.vstack((g[:2, :2], depth * math.sqrt(equal))).T
        angle = math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.)))
    return dict(focal_px_at_height=float(best.x[5]), focal_squared_orthogonal=orthogonal,
                camera_xy_m=tuple(camera[:2].tolist()),
                fitted_image_to_ground=tuple(map(tuple, image_to_ground.tolist())),
                focal_squared_equal_scale=equal, angle_deg_at_equal_scale=angle,
                rms_reprojection_px=float(np.sqrt(np.mean(errors**2))),
                max_reprojection_px=float(max(errors)))


def projection_audit(calibration, camera_height_m=DEFAULT_SPEED_CAMERA_HEIGHT_M):
    """One source pixel of model compatibility. Never certifies camera accuracy."""
    if not calibration:
        return None
    result = dict(policy=POLICY_VERSION, model='centered_square_pixels_no_distortion',
                  camera_height_m=finite_number(camera_height_m), tolerance_px=1.,
                  accuracy_validated=False, eligible=False)
    if result['camera_height_m'] is None or result['camera_height_m'] <= 0:
        return dict(result, reason='invalid_projection_height')
    try:
        view = calibration['views']['front']
        result.update(_camera_closure(tuple(map(tuple, view['H'])), tuple(map(tuple, view['points'])),
                                      tuple(calibration['image_size']), calibration['width_m'],
                                      calibration['length_m'], result['camera_height_m']))
    except (ImportError, ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError):
        return dict(result, reason='projection_model_unavailable')
    if result['max_reprojection_px'] > result['tolerance_px']:
        # Never expose a usable projection for a failed model.
        result.pop('camera_xy_m')
        result.pop('fitted_image_to_ground')
        return dict(result, reason='projection_model_inconsistent')
    result['camera_xy_m'] = list(result['camera_xy_m'])
    result['fitted_image_to_ground'] = [list(r) for r in result['fitted_image_to_ground']]
    return dict(result, eligible=True, reason=None)


def snapshot_mismatch(calibration, session, application):
    """Verify redundant geometry and provenance, without reading today's profile."""
    if 'schema' not in calibration:
        if (application or session.get('camera_geometry')
                or set(calibration) - {'views', 'calibration_id'}):
            return 'invalid_calibration_snapshot'
        return None  # legacy in-memory matrix only
    try:
        canonical = normalize_calibration(calibration)
        if canonical['calibration_id'] != calibration.get('calibration_id'):
            return 'calibration_id_mismatch'
        if calibration.get('coordinate_space') != canonical['coordinate_space']:
            return 'calibration_coordinate_space_mismatch'
        for name, view in canonical['views'].items():
            saved = calibration['views'][name].get('H')
            if (not validate_homography_matrix(saved)[0] or
                    not np.allclose(saved, view['H'], rtol=1e-10, atol=1e-12)):
                return 'calibration_matrix_mismatch'
        binding = calibration['binding']
        stream_id = binding['stream_id']
        camera = session.get('camera_geometry') or {}
        if any(x and x != stream_id for x in (session.get('stream_id'), camera.get('stream_id'))):
            return 'source_binding_mismatch'
        if camera.get('frame_size') and list(camera['frame_size']) != calibration['image_size']:
            return 'source_image_size_mismatch'
        if 'sha256' in camera:
            if camera['sha256'] != geometry_sha256({k:v for k,v in camera.items() if k != 'sha256'}):
                return 'camera_geometry_hash_mismatch'
            if not camera.get('ground_reference'):
                return 'camera_geometry_mismatch'
        ground = camera.get('ground_reference') or {}
        for key in ('schema', 'policy_version', 'image_size', 'width_m', 'length_m', 'dimensions_measured',
                    'camera_geometry_confirmed', 'correspondence_confirmed'):
            if key in ground and ground[key] != canonical[key]:
                return 'camera_geometry_mismatch'
        if 'views' in ground and ground['views'] != {
                name: dict(corner_ids=v['corner_ids'], points_px=v['points'])
                for name, v in canonical['views'].items()}:
            return 'camera_geometry_mismatch'
        if application and application.get('profile_id') and application.get('scope') != 'camera_profile':
            return 'application_binding_mismatch'
        if application and application.get('scope') == 'camera_profile':
            from ground_camera_profiles import camera_profile
            camera_binding = application['camera_binding']
            original = normalize_calibration(dict(canonical, binding=application['source_calibration_binding']))
            if (camera_binding.get('stream_id') != stream_id
                    or camera_binding.get('kind') != 'camera_source'
                    or binding['kind'] == 'camera_source' and binding != camera_binding
                    or original['binding']['stream_id'] != stream_id
                    or original['calibration_id'] != application['source_calibration_id']
                    or camera_profile(original, camera_binding)['profile_id'] != application['profile_id']):
                return 'application_binding_mismatch'
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, np.linalg.LinAlgError):
        return 'invalid_calibration_snapshot'
    return None


def supported_pair(calibration, p0, p1):
    """Original floor polygon, for ground points and image-domain diagnostics."""
    if not calibration or 'schema' not in calibration or p0 is None or p1 is None:
        return None
    polygon = calibration['views']['front']['points']
    for x, y in (p0, p1):
        turns = [(b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])
                 for a, b in zip(polygon, polygon[1:]+polygon[:1])]
        if not (min(turns) >= -1e-8 or max(turns) <= 1e-8):
            return False
    return True


def elevated_support(calibration, audit, p0, p1, height_m):
    """Locate both rays on the horizontal slice of the measured rectangle.

    An elevated point above the rectangle need not lie inside its floor
    outline in the image. Use the same fitted camera for position and chord.
    A rejected model or an unknown height provides no physical support test.
    """
    h = finite_number(height_m)
    if (not audit or not audit['eligible'] or p0 is None or p1 is None
            or h is None or not 0 < h < audit['camera_height_m']):
        return None
    matrix = audit['fitted_image_to_ground']
    width, height = calibration['image_size']
    a, b, c = matrix[2]
    for point in (p0, p1):
        x, y = point
        if not (0 <= x < width and 0 <= y < height and a*x + b*y + c >= 1e-4):
            return False
        try:
            u, v = map_point_at_height(matrix, point, h, audit['camera_height_m'], audit['camera_xy_m'])
        except ValueError:
            return False
        if not (-1e-8 <= u <= calibration['width_m'] + 1e-8
                and -1e-8 <= v <= calibration['length_m'] + 1e-8):
            return False
    return True
