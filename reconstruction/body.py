"""Stereo joints, withheld-camera consistency checks and bounded limb estimates."""
from collections import defaultdict
from statistics import median

import numpy as np

from .observations import JOINTS, VIEWS

# Conservative diagnostics in 2560-wide pixels. Not speed/score thresholds.
PAIR_LIMIT = 14.
SCENE_LIMIT = 10.
ANCHORS = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'left_knee', 'right_knee')
LIMBS = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('hip', 'knee'), ('knee', 'ankle')]
BONES = [(side + a, side + b, a + '_' + b)
         for side in ('left_', 'right_') for a, b in LIMBS + [('shoulder', 'hip')]]
BONES += [('left_shoulder', 'right_shoulder', 'shoulders'), ('left_hip', 'right_hip', 'hips')]


def _pairs(camera, frame, *, batch=False):
    raw, errors, reasons = {}, {}, {}
    front, back = (frame['body'][v] for v in VIEWS)
    pairs = camera.triangulate_many(front, back) if batch else None
    for name in JOINTS:
        pair = pairs.get(name) if batch else camera.triangulate(front.get(name), back.get(name))
        if pair is None:
            reasons[name] = 'invalid_geometry' if name in front and name in back else 'missing_pair'
            continue
        xyz, error = pair
        errors[name] = error
        if error > PAIR_LIMIT*camera.scale:
            reasons[name] = 'reprojection'
        elif not -3.2 < xyz[2] < .10:
            reasons[name] = 'height'
        else:
            raw[name] = xyz
    residuals = [errors[k] for k in ANCHORS if k in errors]
    frame['anchor_px'] = median(residuals) if len(residuals) >= 3 else None
    frame['pair_errors_px'] = errors
    frame['joint_rejections'] = reasons
    return raw


def _lengths(joints):
    # A symmetric length prior is learned only from observed pairs in this clip.
    samples = defaultdict(list)
    for row in joints:
        for a, b, key in BONES:
            if a in row and b in row:
                d = float(np.linalg.norm(row[a]-row[b]))
                if .09 < d < .80:
                    samples[key].append(d)
    return {k: median(v) for k, v in samples.items() if len(v) >= 8}


def _screen(joints, frames, lengths):
    for row, frame in zip(joints, frames):
        for a, b, key in BONES:
            if a not in row or b not in row:
                continue
            d = np.linalg.norm(row[a]-row[b])
            ref = lengths.get(key)
            if .07 < d < .9 and (not ref or abs(d-ref) < .48*ref):
                continue
            # Distal joints cannot displace their proximal anchors.
            bad = b if key in ('shoulder_elbow', 'elbow_wrist', 'hip_knee', 'knee_ankle') else max(
                (a, b), key=frame['pair_errors_px'].get)
            del row[bad]
            frame['joint_rejections'][bad] = 'bone_outlier'


def _refine(camera, frames, joints, lengths):
    """Sparse Gauss-Newton on observed points only. No latent gap variables.

    Penalize bone stretch and deviation from constant velocity over consecutive,
    qualified triples. Limit the displacement and recheck both image residuals.
    """
    # The live preview only uses the current-frame stereo checks above.
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    ids = {(i, k): j for j, (i, k) in enumerate((i, k) for i, r in enumerate(joints) for k in r)}
    if not ids:
        return
    initial = np.stack([joints[i][k] for i, k in ids])
    lengths_idx, targets, triples, ratios = [], [], [], []
    for i, row in enumerate(joints):
        for a, b, key in BONES:
            if a in row and b in row and key in lengths:
                lengths_idx.append((ids[i, a], ids[i, b]))
                targets.append(lengths[key])
        if 0 < i < len(frames)-1 and frames[i]['continuous'] and frames[i+1]['continuous']:
            t0, t1, t2 = (frames[j]['pts'] for j in (i-1, i, i+1))
            for k in row:
                if (i-1, k) in ids and (i+1, k) in ids:
                    triples.append((ids[i-1, k], ids[i, k], ids[i+1, k]))
                    ratios.append((t1-t0)/(t2-t0))
    n = len(initial)*3
    base = np.arange(n)
    xyz = initial.copy()
    for _ in range(3):
        # Sparse residual Jacobian, with metre-scale soft priors. Preserve
        # genuine acceleration by downweighting large second differences.
        rr, cc, vv, residuals = [base], [base], [np.ones(n)], [(xyz-initial).ravel()]
        offset = n
        if lengths_idx:
            left, right = np.array(lengths_idx).T
            diff = xyz[left]-xyz[right]
            norm = np.maximum(np.linalg.norm(diff, axis=1), 1e-8)
            grad = diff / norm[:, None] * .85
            for sign, indices in ((1, left), (-1, right)):
                rr.append(np.repeat(np.arange(len(left))+offset, 3))
                cc.append((3*indices[:, None]+np.arange(3)).ravel())
                vv.append(sign * grad.ravel())
            residuals.append(.85*(norm-targets))
            offset += len(left)
        if triples:
            a, b, c = np.asarray(triples).T
            u = np.asarray(ratios)
            accel = xyz[b] - (1-u[:, None])*xyz[a] - u[:, None]*xyz[c]
            weight = .85/np.sqrt(1 + (np.linalg.norm(accel, axis=1)/.045)**2)
            for indices, coefficient in ((a, u-1), (b, np.ones_like(u)), (c, -u)):
                rr.append(np.arange(accel.size)+offset)
                cc.append((3*indices[:, None]+np.arange(3)).ravel())
                vv.append(np.repeat(weight*coefficient, 3))
            residuals.append((accel*weight[:, None]).ravel())
            offset += accel.size
        jac = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                         shape=(offset, n)).tocsr()
        xyz -= spsolve(jac.T @ jac, jac.T @ np.concatenate(residuals)).reshape(-1, 3)
    limits = np.minimum(camera.scale*PAIR_LIMIT,
                        np.array([frames[i]['pair_errors_px'][k] for i, k in ids]) + 2.5*camera.scale)
    targets_px = [np.array([frames[i]['body'][view][k] for i, k in ids]) for view in VIEWS]
    def valid(positions, indices):
        errors = np.maximum.reduce([np.linalg.norm(camera.project(positions, v)-target[indices], axis=1)
                                    for v, target in enumerate(targets_px)])
        return (camera.visible(positions) & (errors <= limits[indices])
                & (np.linalg.norm(positions-initial[indices], axis=1) <= .035))
    accept = valid(xyz, slice(None))
    # A fast, newly paired arm can overshoot the existing reprojection or
    # displacement bound. Backtrack along its own constrained solve direction.
    # This never inserts a missing joint or changes the recorded-only solver.
    pending = np.array([j for (i, k), j in ids.items() if not accept[j]
                        and frames[i].get('pose_review', {}).get('source') in ('m', 'x')], dtype=np.intp)
    if len(pending):
        start = initial[pending]
        step = xyz[pending]-start
        lo, hi = np.zeros(len(pending)), np.ones(len(pending))
        for _ in range(8):
            mid = .5*(lo+hi)
            good = valid(start+mid[:, None]*step, pending)
            lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
        xyz[pending] = start+lo[:, None]*step
        accept[pending] = lo > 0
    for (i, k), j in ids.items():
        if accept[j]:
            joints[i][k] = xyz[j]


def _ray_joint(camera, front, parent, length, hint, shoe=None):
    """Intersect a direct-view ray and a bone sphere. Refuse unresolved depth."""
    ray = camera.ray(front)
    if ray is None:
        return None
    v = parent-camera.C[0]
    d = v @ ray
    radial = np.linalg.norm(v - d*ray)
    if radial > length + .035:
        return None
    span = np.sqrt(max(0., length**2 - radial**2))
    choices = [camera.C[0] + (d+s)*ray for s in (-span, span)]
    choices = [x for x in choices if -3.2 < x[2] < .05 and camera.visible(x)]
    if not choices:
        return None
    if shoe is not None and hint is None:
        # An observed shoe edge only disambiguates two possible depths. Never
        # project the ankle itself to z=0 or infer that the foot is planted.
        toe = camera.ray(shoe)
        if toe is not None and toe[2] > 0:
            floor = camera.C[0] - toe * camera.C[0, 2] / toe[2]
            supported = [x for x in choices if -.23 < x[2] <= 0 and np.linalg.norm(x[:2]-floor[:2]) < .30]
            if len(supported) == 1:
                return supported[0]
    if hint is None:
        return choices[0] if len(choices) == 1 or span < .045 else None
    best = min(choices, key=lambda x: np.linalg.norm(x-hint))
    return best if np.linalg.norm(best-hint) < .15 else None


def _complete(camera, frames, joints, lengths):
    # A nearby paired observation can disambiguate the two sphere roots.
    # Never chain estimated points or replace a conflicting second view.
    for i, (frame, row) in enumerate(zip(frames, joints)):
        inferred = {}
        for a, b, key in BONES:
            if (key in ('shoulder_hip', 'shoulders', 'hips') or a not in row or b in row
                    or b in frame.get('pose_veto', {})
                    or key not in lengths or b not in frame['body']['front'] or b in frame['body']['back']):
                continue
            hints = []
            for step in (-1, 1):
                j = i + step
                while (0 <= j < len(frames) and frames[max(j, j-step)]['continuous']
                       and abs(frames[j]['pts']-frame['pts']) <= .12):
                    if a in joints[j] and b in joints[j]:
                        hints.append(row[a] + joints[j][b]-joints[j][a])
                        break
                    j += step
            shoe = frame['shoes'].get(b.split('_')[0]) if key == 'knee_ankle' else None
            point = _ray_joint(camera, frame['body']['front'][b], row[a], lengths[key],
                               np.mean(hints, axis=0) if hints else None, shoe)
            if point is not None:
                inferred[b] = point
        frame['estimated'] = list(inferred)
        frame['joints'] = dict(row, **inferred)


def reconstruct_body(camera, frames, *, bone_priors=None):
    """The shoulder/hip/knee pairs were not used to fit the seven court marks."""
    for frame in frames:
        frame.update(joints={}, estimated=[], raw={}, anchor_px=None, pair_errors_px={},
                     joint_rejections={}, geometry_ok=False)
    if camera is None:
        return dict(reason='no_snapshot', anchor_median_px=None)
    joints = [_pairs(camera, frame) for frame in frames]
    tests = [f['anchor_px'] for f in frames if f['anchor_px'] is not None]
    limit = SCENE_LIMIT*camera.scale
    audit = dict(anchor_median_px=median(tests) if tests else None, anchor_frames=len(tests),
                 scene_limit_px=limit, point_limit_px=PAIR_LIMIT*camera.scale, reason=None)
    if len(tests) < min(3, len(frames)) or not tests:
        return dict(audit, reason='insufficient_pairs')
    if median(tests) > limit:
        return dict(audit, reason='geometry_conflict')
    for frame, row in zip(frames, joints):
        if frame['anchor_px'] is None or frame['anchor_px'] > limit:
            row.clear()
        else:
            frame['geometry_ok'] = True
            for name, reason in frame.get('pose_veto', {}).items():
                row.pop(name, None)
                frame['joint_rejections'][name] = reason
            frame['raw'] = row.copy()
    # A reviewed hypothesis must pass the same clip priors as its original.
    lengths = _lengths(joints) if bone_priors is None else bone_priors
    _screen(joints, frames, lengths)
    _refine(camera, frames, joints, lengths)
    _complete(camera, frames, joints, lengths)
    audit['bone_priors_m'] = lengths
    return audit
