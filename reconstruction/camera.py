"""Two rays from one exposure and a frozen planar mirror.

World frame is the one in swing_camera: A is the origin, +X follows AB, +Y
points toward the camera, +Z points down. Both images are *original pixels*.
The mirror is a reflection in world space, not a second horizontal pixel flip.
"""
import math

import cv2
import numpy as np

from camera_geometry import SCHEMA, geometry_sha256, geometry_stream_id
from swing_camera import ideal_point, session_projection


def frozen_camera(session, size):
    """No lookup in current configs. A missing profile permits 2D playback only."""
    snapshot = session.get('camera_geometry')
    if not snapshot:
        return None
    if not isinstance(snapshot, dict) or snapshot.get('sha256') != geometry_sha256(
            {k: v for k, v in snapshot.items() if k != 'sha256'}):
        raise ValueError('本场机位快照摘要不匹配')
    if snapshot.get('status') != 'resolved' or not snapshot.get('swing_camera'):
        return None
    if (snapshot.get('schema') != SCHEMA or not geometry_stream_id(session.get('stream_id'))
            or snapshot.get('frame_size') != list(size)):
        raise ValueError('本场机位或画幅与快照不一致')
    audit = session_projection(session, [])
    if not audit or audit.get('eligible') is not True:
        raise ValueError('七点机位快照未通过投影自检')
    return MirrorCamera(snapshot['swing_camera'], audit)


class MirrorCamera:
    def __init__(self, profile, audit):
        self.profile = profile
        self.audit = audit
        self.width, self.height = profile['image_size']
        self.scale = self.width / 2560.
        fit = profile['fit']
        lens = profile['intrinsics']
        self.f, self.k = lens['f_px'], lens['k1']
        self.center = np.array(lens['principal_point_px'], dtype=float)
        cx, cy = self.center
        self.K = np.array([[self.f, 0., cx], [0., self.f, cy], [0., 0., 1.]])
        self.distortion = np.array([self.k, 0., 0., 0., 0.])

        # Same convention as swing_camera.projection for replay and live preview.
        yaw, roll = fit['yaw_rad'], fit['roll_rad']
        pitch = math.radians(profile['camera_pitch_deg'])
        right = np.array([math.cos(yaw), math.sin(yaw), 0.])
        forward = np.array([math.cos(pitch)*math.sin(yaw), -math.cos(pitch)*math.cos(yaw),
                            math.sin(pitch)])
        axis = math.cos(roll)*right + math.sin(roll)*np.cross(forward, right)
        rotation = np.stack([axis, np.cross(forward, axis), forward])
        camera = np.array([fit['camera_x_m'], fit['camera_y_m'], -profile['camera_height_m']])
        theta, phi = fit['mirror_azimuth_rad'], fit['mirror_tilt_rad']
        self.n = np.array([math.sin(theta)*math.cos(phi), math.cos(theta)*math.cos(phi), math.sin(phi)])
        self.offset = fit['mirror_offset_m']
        reflection = np.eye(3) - 2*np.outer(self.n, self.n)
        self.R = np.stack([rotation, rotation @ reflection])
        self.C = np.stack([camera, reflection @ camera + 2*self.offset*self.n])
        self.P = [self.K @ r @ np.column_stack([np.eye(3), -c]) for r, c in zip(self.R, self.C)]
        if camera @ self.n <= self.offset or not np.all(np.isfinite(self.P)):
            raise ValueError('相机与镜面位置不相容')

    def project(self, xyz, view=0):
        """Return original distorted pixels, retaining subpixel precision."""
        rays = np.einsum("...j,ij->...i", np.asarray(xyz) - self.C[view], self.R[view])
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            xy = rays[..., :2] / rays[..., 2:]
            return self.center + self.f*xy*(1 + self.k*np.sum(xy*xy, axis=-1, keepdims=True))

    def visible(self, xyz):
        xyz = np.asarray(xyz)
        # Keep the real subject on the camera side of the mirror. Both rays
        # must be in front of their image planes, on the monotone lens branch.
        ok = np.isfinite(xyz).all(axis=-1) & (np.einsum("...j,j->...", xyz, self.n) > self.offset)
        for r, c in zip(self.R, self.C):
            a = np.einsum("...j,ij->...i", xyz-c, r)
            ok &= (a[..., 2] > 0) & (a[..., 2]**2 + 3*self.k*np.sum(a[..., :2]**2, axis=-1) > 0)
        return ok

    def ray(self, pixel, view=0):
        point = ideal_point(self.profile, pixel)
        if point is None:
            return None
        ray = np.r_[(np.asarray(point)-self.center)/self.f, 1.] @ self.R[view]
        return ray / np.linalg.norm(ray)

    def triangulate(self, front, back):
        """Unconstrained DLT and worst of both raw-image reprojection errors.

        No residual cutoff here: the caller needs *all* residuals to test the
        geometry, including pairs that would be rejected by the point filter.
        """
        a, b = ideal_point(self.profile, front), ideal_point(self.profile, back)
        if a is None or b is None:
            return None
        h = cv2.triangulatePoints(*self.P, np.asarray(a, float), np.asarray(b, float))[:, 0]
        if abs(h[-1]) < 1e-10:
            return None
        x = h[:3]/h[-1]
        if not self.visible(x):
            return None
        u, v = x - self.C
        cosine = abs(u @ v)/(np.linalg.norm(u)*np.linalg.norm(v))
        if cosine > math.cos(math.radians(3)):
            return None
        error = max(float(np.linalg.norm(self.project(x, j) - px)) for j, px in enumerate((front, back)))
        return x, error

    def triangulate_many(self, front, back):
        """Apply the same DLT and physical checks in one OpenCV call per frame."""
        pairs = []
        for key in front:
            if key in back:
                a, b = ideal_point(self.profile, front[key]), ideal_point(self.profile, back[key])
                if a is not None and b is not None:
                    pairs.append((key, a, b))
        if not pairs:
            return {}
        keys, a, b = zip(*pairs)
        h = cv2.triangulatePoints(*self.P, np.asarray(a, float).T, np.asarray(b, float).T).T
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            xyz = h[:, :3]/h[:, 3:]
            u, v = xyz-self.C[0], xyz-self.C[1]
            cosine = abs(np.sum(u*v, axis=1))/(np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1))
            valid = (abs(h[:, 3]) >= 1e-10) & self.visible(xyz) & (cosine <= math.cos(math.radians(3)))
            errors = np.maximum(*[np.linalg.norm(self.project(xyz, j)-[p[k] for k in keys], axis=1)
                                  for j, p in enumerate((front, back))])
        return {key: (xyz[i], float(errors[i])) for i, key in enumerate(keys)
                if valid[i] and np.isfinite(errors[i])}
