"""Fit a physical-size, unoriented racket plane; do not infer spin or impact."""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from joint_racket_2d_analysis import RACKET_POINTS
from .observations import VIEWS

DEFAULT_LENGTH_M = .6858
# Rows follow the trained seven-keypoint schema. Origin at grip, Y along shaft.
# Grip location, head width and throat are shape assumptions, not measurements.
TEMPLATE = np.array([[0., -.11, 0.], [0., 0., 0.], [0., .35, 0.], [0., .62, 0.],
                     [0., .89, 0.], [-.195, .62, 0.], [.195, .62, 0.]])
SWEET = RACKET_POINTS.index('sweet_spot')
FIT = [i for i in range(len(RACKET_POINTS)) if i != SWEET]
RIM = (5, 6)


def _hand(frame, views, limit):
    """A single physical hand must explain the grip in every used view."""
    distance = {}
    for key in ('right_wrist', 'left_wrist'):
        gaps = []
        for view in views:
            wrist = frame['body'][view].get(key)
            if wrist is None:
                break
            gaps.append(math.dist(wrist, frame['observations'][view]['grip_center']))
        else:
            if max(gaps) <= limit:
                distance[key] = max(gaps)
    if not distance:
        return None
    return min(distance, key=distance.get)


def _initial_poses(camera, template, observed, wrist, view):
    indices = [i for i in FIT if RACKET_POINTS[i] in observed]
    if len(indices) < 4 or not set(indices).intersection(RIM) or not {1, 4}.issubset(indices):
        return []
    pixels = np.array([observed[RACKET_POINTS[i]] for i in indices], dtype=float)
    if np.linalg.norm(pixels[indices.index(4)]-pixels[indices.index(1)]) < 24*camera.scale:
        return []
    try:
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            template[indices], pixels, camera.K, camera.distortion, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    ray = camera.ray(observed['grip_center'], view)
    if ray is None:
        return []
    poses = []
    for r, t in zip(rotations, translations):
        if not np.isfinite([r, t]).all() or t[2, 0] <= 0:
            continue
        rotation = camera.R[view].T @ cv2.Rodrigues(r)[0]
        if view == 1:
            # A reflection changes handedness. Reverse the unobserved plane
            # normal only, preserving both in-plane axes and every pixel.
            rotation[:, 2] *= -1
        origin = camera.C[view] + camera.R[view].T @ t.ravel()
        if wrist is not None:
            origin = camera.C[view] + ray * ((wrist-camera.C[view]) @ ray)
        poses.append(np.r_[cv2.Rodrigues(rotation)[0].ravel(), origin])
    return poses


def _targets(frame, views, swap):
    observations = {}
    for view in views:
        raw = frame['observations'][view]
        order = list(range(len(RACKET_POINTS)))
        if view == 'back' and swap:
            order[5], order[6] = order[6], order[5]
        names = [RACKET_POINTS[j] for j in order]
        indices = [i for i in FIT if names[i] in raw]
        observations[VIEWS.index(view)] = indices, np.array([raw[names[i]] for i in indices]), raw.get('sweet_spot')
    return observations


def _fit(camera, template, start, observations, wrist):
    # The sweet spot never enters these residuals. It provides an internal
    # withheld check (same detection model, not independent ground truth).
    def points(x):
        return np.einsum('ij,kj->ki', cv2.Rodrigues(x[:3])[0], template) + x[3:]

    def residual(x):
        xyz = points(x)
        parts = [(camera.project(xyz[idx], view)-px).ravel()/(6*camera.scale)
                 for view, (idx, px, _) in observations.items()]
        if wrist is not None:
            parts.append((x[3:]-wrist)/.065)
        return np.concatenate(parts)

    try:
        sol = least_squares(residual, start, loss='soft_l1', f_scale=1.5, max_nfev=55,
                            ftol=1e-5, xtol=1e-6)
    except (ValueError, np.linalg.LinAlgError):
        return None
    xyz = points(sol.x)
    if (not sol.success or not camera.visible(xyz).all() or xyz[:, 2].max() > .12
            or xyz[:, 2].min() < -3.6):
        return None
    gap = float(np.linalg.norm(xyz[1]-wrist)) if wrist is not None else None
    if gap is not None and gap > .20:
        return None
    errors, withheld = {}, {}
    for view, (indices, pixels, sweet) in observations.items():
        projected = camera.project(xyz, view)
        error = np.linalg.norm(projected[indices]-pixels, axis=1)
        rms = float(np.sqrt(np.mean(error**2)))
        if rms > 15*camera.scale or max(error) > 32*camera.scale:
            return None
        shaft = [error[indices.index(k)] for k in (0, 1, 2) if k in indices]
        errors[VIEWS[view]] = dict(rms_px=rms, head_px=float(error[indices.index(4)]),
                                  grip_px=float(error[indices.index(1)]),
                                  shaft_rms_px=float(np.sqrt(np.mean(np.square(shaft)))))
        if sweet is not None:
            withheld[VIEWS[view]] = float(np.linalg.norm(projected[SWEET]-sweet))
    return dict(points=xyz, cost=float(sol.cost), grip_gap_m=gap, fit=errors, withheld_px=withheld)


def _candidates(camera, frame, template):
    if not frame['geometry_ok']:
        return [], 'geometry'
    front, back = (frame['observations'][v] for v in VIEWS)
    if not front and not back:
        return [], 'no_observation'
    paired = bool(front and back and 'head_top' in back and len(set(back)-{'sweet_spot'}) >= 4)
    views = VIEWS if paired else ('front',) if front else ('back',)
    hand = _hand(frame, views, .05*math.hypot(camera.width, camera.height))
    if not hand:
        return [], 'hand_conflict'
    wrist = frame['joints'].get(hand)
    if not paired and (wrist is None or hand in frame['estimated']):
        return [], 'no_wrist_depth'
    if front and back:
        # Even a partial second observation can contradict the primary view.
        for name in ('head_top', 'grip_center'):
            if name not in front or name not in back:
                continue
            pair = camera.triangulate(front.get(name), back.get(name))
            if pair is None or pair[1] > 26*camera.scale:
                return [], 'view_conflict'
    starts = _initial_poses(camera, template, frame['observations'][views[0]], wrist, VIEWS.index(views[0]))
    if not starts:
        return [], 'insufficient_shape'
    candidates = []
    for swap in ([False, True] if paired and set(back).intersection(('frame_left', 'frame_right')) else [False]):
        targets = _targets(frame, views, swap)
        for start in starts:
            result = _fit(camera, template, start, targets, wrist)
            if result is not None:
                result.update(mode='stereo' if paired else 'anchored', wrist=hand, views=views,
                              rim_swap=swap if paired else None)
                candidates.append(result)
    return candidates, None if candidates else 'fit_rejected'


def _axis(p, a, b):
    v = p[b] - p[a]
    return v / np.linalg.norm(v)


def _transition(a, b):
    """Short SO(3) steps modulo the symmetric rim. Cap cost for fast swings."""
    p, q = a['points'], b['points']
    shaft = _axis(p, 0, 4) @ _axis(q, 0, 4)
    rim = abs(_axis(p, 5, 6) @ _axis(q, 5, 6))
    return min(5., 9.*(1.-shaft) + 3.*(1.-rim))


def _connected(a, b):
    if not b['continuous']:
        return False
    for v in VIEWS:
        left, right = [f['racket_sources'].get(v, {}) for f in (a, b)]
        if (left.get('source'), left.get('track_id')) != (right.get('source'), right.get('track_id')):
            return False
        if left.get('source') == 'offline_crop' and (
                left['rotation_ccw_deg'] != right['rotation_ccw_deg'] or left['region'] != right['region']):
            return False
    return True


def reconstruct_rackets(camera, frames, length=DEFAULT_LENGTH_M, *, keep_candidates=False):
    if not .40 <= length <= .80:
        raise ValueError('拍长应在 0.40 至 0.80 米之间')
    template = length*TEMPLATE
    for frame in frames:
        candidates, reason = _candidates(camera, frame, template)
        frame.update(_poses=candidates, racket_reason=reason)
        if keep_candidates:
            frame['_primary'] = candidates
    select_paths(frames)


def select_paths(frames, *, connected=_connected, transition=_transition, same_mode=True):
    # Viterbi picks between the two planar orientations and rim permutations.
    # No pose is propagated into a missing frame or across a source break.
    paths = []

    def finish():
        if not paths:
            return
        choice = int(np.argmin(paths[-1][-1]))
        for frame, candidates, parents, _ in reversed(paths):
            frame['racket'] = candidates[choice]
            choice = parents[choice]
        paths.clear()

    for frame in frames:
        candidates = frame.pop('_poses')
        frame['racket'] = None
        if not candidates or (paths and (
                not connected(paths[-1][0], frame)
                or (same_mode and paths[-1][1][0]['mode'] != candidates[0]['mode'])
                or paths[-1][1][0]['wrist'] != candidates[0]['wrist'])):
            finish()
        if not candidates:
            continue
        costs = [candidate['cost'] for candidate in candidates]
        parents = [0]*len(costs)
        if paths:
            _, prior, _, previous = paths[-1]
            for i, current in enumerate(candidates):
                options = [cost + transition(p, current) for p, cost in zip(prior, previous)]
                parents[i] = int(np.argmin(options))
                costs[i] += options[parents[i]]
        paths.append((frame, candidates, parents, costs))
    finish()
