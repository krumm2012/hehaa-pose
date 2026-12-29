"""Offline wrist refinement on uninterrupted, fully paired arm runs."""
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from .body import PAIR_LIMIT
from .observations import adjacent, VIEWS


def _runs(frames, arm):
    run = []
    for f in frames:
        direct = f['joints'].keys() - set(f['estimated'])
        valid = (f['pts'] is not None and f['pose_review']['after']['arm']
                 and arm <= direct and arm <= f['raw'].keys())
        if run and (not valid or not adjacent(run[-1], f)):
            if len(run) >= 3:
                yield run
            run = []
        if valid:
            run.append(f)
    if len(run) >= 3:
        yield run


def _target(start, dt):
    """Fit in source time. Constant-velocity motion has zero penalty.

    A second term penalizes changes in acceleration. Scale adjacent chord
    residuals by the opposite pair of time intervals so this term also
    vanishes for a quadratic path at irregular cadence.
    """
    n = len(start)
    u = dt[:-1] / (dt[:-1]+dt[1:])
    speed = np.linalg.norm(np.diff(start, axis=0), axis=1)/dt
    fastest = np.maximum(np.r_[speed[0], speed], np.r_[speed, speed[-1]])
    chord = diags([u-1, np.ones(n-2), -u], [0, 1, 2], shape=(n-2, n), format='csr')
    weight = .6/np.sqrt(1.+(fastest[1:-1]/3.5)**4)
    penalty = chord.T @ diags(weight) @ chord
    if n >= 4:
        product = dt[:-1]*dt[1:]
        ratio = 2.*product[1:]/(product[:-1]+product[1:])
        jerk = diags([ratio, ratio-2.], [0, 1], shape=(n-3, n-2), format='csr') @ chord
        weight = .5/(1.+(np.maximum(fastest[1:-2], fastest[2:-1])/3.5)**2)
        penalty += jerk.T @ diags(weight) @ jerk
    # Freeze both ends of a fast local maximum. The smoother must not
    # flatten a strike or slip the peak forward/back by one exposure.
    peaks = ((speed > 4.) & (speed >= np.r_[speed[0], speed[:-1]])
             & (speed >= np.r_[speed[1:], speed[-1]]))
    locked = np.r_[peaks, False] | np.r_[False, peaks]
    limit = np.where(locked, 0., np.where(fastest >= 3.5, .014, .025))
    # Solve for *displacements* with fixed boundary conditions. Merely
    # undoing a peak's motion after fitting can amplify its neighbours.
    free = diags((~locked).astype(float))
    delta = spsolve(eye(n, format='csr') + free @ penalty @ free, -free @ (penalty @ start))
    return start+delta, limit, locked


def _pull_back(camera, desired, measured, limit):
    """Correct the out-of-tolerance component, retaining useful depth motion.

    Two local projections suffice for an initial direction. Use the camera's
    own distorted pixel map for the derivative and recheck exactly in _bound.
    """
    x = desired.copy()
    step = 1e-6
    slack = np.maximum(0., limit-.05*camera.scale)
    for _ in range(2):
        for j, pixel in enumerate(measured):
            residual = camera.project(x, j)-pixel
            error = np.linalg.norm(residual, axis=1)
            active = error > slack
            if not active.any():
                continue
            probes = x[active, None, :] + step*np.eye(3)
            offset = camera.project(probes, j)-pixel[active, None, :]
            grad = (np.linalg.norm(offset, axis=2)-error[active, None])/step
            norm2 = np.maximum(np.sum(grad*grad, axis=1), 1e-12)
            x[active] -= grad*((error[active]-slack[active])/norm2)[:, None]
    return x


def _bound(camera, run, key, elbow, length, start, desired, cap):
    """Backtrack each measured displacement within the original stereo limits."""
    raw = np.asarray([f['raw'][key] for f in run])
    parent = np.asarray([f['joints'][elbow] for f in run])
    prior = np.abs(np.linalg.norm(start-parent, axis=1)-length)
    bone_limit = np.minimum(.48*length, np.maximum(prior+.003, .05*length))
    limit = np.minimum(PAIR_LIMIT*camera.scale,
                       np.array([f['pair_errors_px'][key] for f in run]) + 2.5*camera.scale)
    measured = [np.asarray([f['body'][v][key] for f in run]) for v in VIEWS]

    def error(x):
        return np.maximum.reduce([np.linalg.norm(camera.project(x, j)-p, axis=1)
                                  for j, p in enumerate(measured)])

    # Do not spend any extra reprojection error on an already weak pair.
    current = error(start)
    extra = np.where(current > .5*PAIR_LIMIT*camera.scale, 0., .5*camera.scale)
    limit = np.minimum(limit, current+extra)
    desired = _pull_back(camera, desired, measured, limit)

    def valid(x):
        return (camera.visible(x) & (error(x) <= limit)
                & (np.linalg.norm(x-raw, axis=1) <= .035)
                & (np.linalg.norm(x-start, axis=1) <= cap)
                & (np.abs(np.linalg.norm(x-parent, axis=1)-length) < bone_limit))

    step = desired-start
    low, high = valid(desired).astype(float), np.ones(len(run))
    for _ in range(10):
        mid = (low+high)/2
        ok = valid(start+mid[:, None]*step)
        low, high = np.where(ok, mid, low), np.where(ok, high, mid)
    return start + low[:, None]*step


def stabilize(camera, frames, lengths, hand):
    prefix = hand+'_'
    wrist, elbow = prefix+'wrist', prefix+'elbow'
    length = lengths.get('elbow_wrist')
    summary = dict(runs=0, adjusted=0, locked=0, max_change_mm=0.)
    if not length or not np.isfinite(length) or length <= 0:
        return summary
    for run in _runs(frames, {prefix+'shoulder', elbow, wrist}):
        start = np.asarray([f['joints'][wrist] for f in run])
        target, cap, locked = _target(start, np.diff([f['pts'] for f in run]))
        fitted = _bound(camera, run, wrist, elbow, length, start, target, cap)
        summary['runs'] += 1
        summary['locked'] += int(locked.sum())
        for frame, x, y, fixed in zip(run, start, fitted, locked):
            delta = float(np.linalg.norm(x-y)*1000)
            if fixed:
                frame['pose_review']['wrist_locked'] = True
            elif delta > 1e-5:
                frame['pose_review']['wrist_adjustment'] = dict(before_m=x, change_mm=delta)
                frame['joints'][wrist] = y
                summary['adjusted'] += 1
                summary['max_change_mm'] = max(summary['max_change_mm'], delta)
    return summary
