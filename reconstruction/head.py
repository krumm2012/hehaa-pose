"""A display-only head marker. Never create a joint or pair opposite ears."""
from statistics import median

import numpy as np

from .observations import VIEWS

EARS = ('left_ear', 'right_ear')
SHOULDERS = ('left_shoulder', 'right_shoulder')


def _mid(joints, names):
    if all(k in joints for k in names):
        return (joints[names[0]]+joints[names[1]])*.5
    return None


def _opposite(camera, pixels, shoulder, prior):
    """Two distinct ear points on two distinct rays, with a soft width prior.

    This is not DLT. The two observations are of *different* landmarks.
    The shoulder midpoint bounds the position of the segment, not its yaw.
    """
    from scipy.optimize import least_squares

    rays = [camera.ray(pixel, i) for i, pixel in enumerate(pixels)]
    if any(r is None for r in rays):
        return None
    rays = np.stack(rays)
    height, width = prior['height_above_shoulders_m'], prior['ear_spacing_m']

    def segment(depth):
        a, b = camera.C+depth[:, None]*rays
        return (a+b)*.5, a-b

    def residual(depth):
        center, span = segment(depth)
        return np.r_[(np.linalg.norm(span)-width)/.015, span[2]/.025,
                     (center[2]-shoulder[2]+height)/.035, (center[:2]-shoulder[:2])/.09]

    start = np.linalg.norm(camera.C-(shoulder-[0., 0., height]), axis=1)
    solution = least_squares(residual, start, max_nfev=24)
    if (not solution.success or np.any(solution.x <= 0) or np.max(np.abs(solution.fun)) > 2.5
            or not camera.visible(camera.C+solution.x[:, None]*rays).all()):
        return None
    return segment(solution.x)[0]


def estimate(camera, frame, prior):
    joints, obs = frame['joints'], frame['body']
    shoulders = _mid(joints, SHOULDERS)
    if shoulders is None:
        return None
    paired = [k for k in EARS if k in joints]
    center = None
    if len(paired) == 2:
        if not .10 < np.linalg.norm(joints[EARS[0]]-joints[EARS[1]]) < .26:
            return None
        center, method = _mid(joints, EARS), 'paired_ears'
    elif len(paired) == 1:
        # One 3D ear provides depth for the ray through the ear midpoint in
        # the view with both ears. Do not reinterpret a rejected second pair.
        absent = next(k for k in EARS if k not in paired)
        views = [i for i, v in enumerate(VIEWS) if absent in obs[v]]
        if len(views) != 1:
            return None
        v = views[0]
        xy = np.mean([obs[VIEWS[v]][k] for k in EARS], axis=0)
        ray = camera.ray(xy, v)
        if ray is not None:
            ear = joints[paired[0]]
            center = camera.C[v]+ray*((ear-camera.C[v]) @ ray)
            if not .04 < np.linalg.norm(ear-center) < .135:
                return None
        method = 'ear_depth'
    elif prior:
        names = [[k for k in EARS if k in obs[v]] for v in VIEWS]
        if len(names[0]) == len(names[1]) == 1 and names[0] != names[1]:
            pixels = [obs[v][keys[0]] for v, keys in zip(VIEWS, names)]
            center = _opposite(camera, pixels, shoulders, prior)
        method = 'opposite_ear_rays'
    if (center is None or not camera.visible(center) or not .07 < shoulders[2]-center[2] < .30
            or np.linalg.norm(center-shoulders) > .34):
        return None
    return dict(center_m=center, estimated=method != 'paired_ears', method=method)


def head_markers(camera, frames):
    samples = []
    for frame in frames:
        joints = frame['joints']
        midpoint, shoulders = _mid(joints, EARS), _mid(joints, SHOULDERS)
        if midpoint is None or shoulders is None:
            continue
        width = float(np.linalg.norm(joints[EARS[0]]-joints[EARS[1]]))
        height = float(shoulders[2]-midpoint[2])
        if .10 < width < .26 and .07 < height < .30:
            samples.append((height, width))
    prior = None
    if len(samples) >= 8:
        heights, widths = zip(*samples)
        prior = dict(ear_spacing_m=median(widths), height_above_shoulders_m=median(heights), n=len(samples))
    for frame in frames:
        frame['head_marker'] = estimate(camera, frame, prior) if frame['geometry_ok'] else None
    return prior
