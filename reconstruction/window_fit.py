"""A body-only fallback for verified *file* sessions with a frozen mirror.

All variables are estimates. Direct stereo observations remain immutable. Do not
fuse absolute XYZ from another camera solve, or infer depths from a score.
"""
from collections import Counter
import math

import numpy as np
from scipy.optimize import minimize

from .body import BONES, PAIR_LIMIT
from .observations import adjacent

NAMES = tuple(s+'_'+j for j in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')
              for s in ('left', 'right'))
TORSO = (0, 1, 6, 7)
PARENT = {2: 0, 3: 1, 4: 2, 5: 3, 8: 6, 9: 7, 10: 8, 11: 9}
POLICY = 'file_stereo_body_window_v1'


def _same_player(f, prior, direct, scale):
    pairs = [j for j in TORSO if direct[j] and prior['front'][j] is not None]
    if len(pairs) < 3:
        return False
    deltas = [math.dist(f['body']['front'][NAMES[j]], prior['front'][j]) for j in pairs]
    return np.median(deltas) <= 26*scale and max(deltas) <= 60*scale


def _grips(f, prior, indices, seed, hand):
    # Never feed a wrist-anchored racket back as independent evidence.
    r = f.get('racket')
    if not r or r['mode'] != 'stereo' or r.get('wrist') not in ('left_wrist', 'right_wrist'):
        return []
    side = NAMES.index(r['wrist'])
    p = np.array(r['points'], dtype=float)
    axis = p[4]-p[0]
    length = np.linalg.norm(axis)
    if not .35 < length < .9 or not indices[side]:
        return []
    dual = prior['dual'] and r['wrist'] == hand+'_wrist'
    targets = []
    for j, offset in [(side, .055), (9-side, .14)]:
        target = p[0]+axis*(offset/length)
        if indices[j] and np.linalg.norm(seed[j]-target) <= .15:
            targets.append((j, target))
        if not dual or not targets:
            break
    return targets


def _inputs(camera, frames, rows, hand):
    shape = len(frames), len(NAMES)
    seed = np.zeros((*shape, 3))
    prior = np.zeros_like(seed)
    front = np.zeros((*shape, 2))
    back = np.zeros_like(front)
    valid = np.zeros(shape, bool)
    paired, monocular, grip = valid.copy(), valid.copy(), valid.copy()
    handle = np.zeros_like(seed)
    for i, (f, row) in enumerate(zip(frames, rows)):
        if not f['geometry_ok'] or f['pts'] is None or row['pts'] is None:
            continue
        if f['frame_id'] != row['frame_id'] or abs(f['pts']-row['pts']) > .001:
            raise ValueError('全窗姿态与会话源帧或时间不一致')
        for j, name in enumerate(NAMES):
            if (name in f['estimated'] or name not in f['joints'] or name in f.get('pose_veto', {})
                    or name in row.get('blocked', ())):
                continue
            seed[i, j] = f['joints'][name]
            front[i, j] = f['body']['front'][name]
            back[i, j] = f['body']['back'][name]
            paired[i, j] = True
        if np.count_nonzero(paired[i, list(TORSO)]) < 3:
            paired[i] = False
            continue
        if not _same_player(f, row, paired[i], camera.scale):
            paired[i] = False
            continue
        valid[i] = paired[i]
        common = [j for j in TORSO if paired[i, j] and row['relative'][j] is not None]
        if len(common) < 3:
            continue
        # Translate only the hip-relative *shape* to the camera frame. A
        # common observed torso fixes the root, never a nominal subject height.
        relative = row['relative']
        offset = np.mean(seed[i, common]-np.array([relative[j] for j in common]) @ camera.R[0], axis=0)
        for j, name in enumerate(NAMES):
            uv = row['front'][j]
            if (uv is None or relative[j] is None or name in f.get('pose_veto', {})
                    or name in row.get('blocked', ())):
                continue
            if j in PARENT and not valid[i, PARENT[j]]:
                continue
            if paired[i, j] and math.dist(uv, front[i, j]) > 40*camera.scale:
                continue
            xyz = offset+np.array(relative[j]) @ camera.R[0]
            if not paired[i, j]:
                # Missing second view only. Never bypass a failed pair,
                # vetoed observation or the reference engine's arm guard.
                if (name in f['body']['back'] or f['joint_rejections'].get(name) != 'missing_pair'
                        or row['score'][j] < .55 or name not in f['body']['front']
                        or math.dist(uv, f['body']['front'][name]) > 25*camera.scale):
                    continue
                ray = camera.ray(uv)
                if ray is None:
                    continue
                candidate = camera.C[0] + ray*((xyz-camera.C[0]) @ ray)
                if np.linalg.norm(candidate-xyz) > .16 or not camera.visible(candidate):
                    continue
                front[i, j] = uv
                seed[i, j] = candidate
                valid[i, j] = True
            prior[i, j] = xyz
            monocular[i, j] = True
        for j, target in _grips(f, row, valid[i], seed[i], hand):
            if monocular[i, j]:
                grip[i, j] = True
                handle[i, j] = target
    return seed, valid, paired, front, back, prior, monocular, grip, handle


def _fit(camera, frames, rows, lengths, inputs):
    seed, valid, paired, front, back, prior, mono, grip, handle = inputs
    links = [(NAMES.index(a), NAMES.index(b), lengths[k]) for a, b, k in BONES if k in lengths]
    if not links or not np.any(mono):
        return None
    u, v, size = map(np.array, zip(*links))
    times = np.array([f['pts'] if f['pts'] is not None else np.nan for f in frames])
    dt = np.diff(times)
    link = np.array([adjacent(a, b) and q['continuous'] and not q['cut']
                     for a, b, q in zip(frames, frames[1:], rows[1:])])
    # Use actual source intervals. Invalid endpoints have no derivative row.
    ok = (link[:-1] & link[1:])[:, None] & valid[:-2] & valid[1:-1] & valid[2:]
    ratio = np.zeros((len(ok), 1, 1))
    k = np.flatnonzero(ok.any(1))
    ratio[k, 0, 0] = dt[k]/(dt[k]+dt[k+1])
    # Midpoint errors in metres at 25 Hz. Give the wrists more freedom
    # than the pelvis, and use the robust loss below for high acceleration.
    smooth = np.array([.009]*2+[.013]*2+[.0165]*2+[.006]*2+[.0095]*4)[None, :, None]
    cadence = np.ones_like(ratio)
    cadence[k, 0, 0] = np.clip((dt[k]*dt[k+1]/.04**2)**.75, .35, 2.)
    # Two linear constraints for each view in the undistorted ray plane.
    # The final acceptance test uses the exact distorted pixel projection.
    views = []
    for n, (use, pixels) in enumerate(((valid, front), (paired, back))):
        vectors = [camera.ray(p, n) for p in pixels[use]]
        if not vectors or any(p is None for p in vectors):
            return None
        rays = np.array(vectors)
        if not np.isfinite(rays).all():
            return None
        views.append((use, rays, camera.C[n]))
    bone_rows = [(a, b, d, valid[:, a] & valid[:, b]) for a, b, d in zip(u, v, size)]

    def objective(flat):
        xyz = flat.reshape(seed.shape)
        value = 0.

        def grad(e, sigma):
            nonlocal value
            r = e/sigma
            h = np.sqrt(1+(r/2)**2)
            value += 4*np.sum(h-1)
            return r/(sigma*h)

        g = np.zeros_like(xyz)
        g[paired] = grad(xyz[paired]-seed[paired], .028)
        g[mono] += grad(xyz[mono]-prior[mono], np.where(paired[mono, None], .18, .12))
        g[grip] += grad(xyz[grip]-handle[grip], .046)
        for mask, ray, center in views:
            vec = xyz[mask]-center
            e = vec-ray*np.sum(vec*ray, axis=1, keepdims=True)
            derivative = grad(e, .024)
            g[mask] += derivative-ray*np.sum(derivative*ray, axis=1, keepdims=True)
        for a, b, target, use in bone_rows:
            vec = xyz[:, a]-xyz[:, b]
            length = np.linalg.norm(vec, axis=1)
            d = (grad((length-target)*use, .018)/np.maximum(length, 1e-8))[:, None]*vec
            g[:, a] += d
            g[:, b] -= d
        delta = xyz[1:-1]-(1-ratio)*xyz[:-2]-ratio*xyz[2:]
        d = grad(delta*ok[..., None], smooth*cadence)
        g[:-2] -= (1-ratio)*d
        g[1:-1] += d
        g[2:] -= ratio*d
        return value, g.ravel()

    opt = minimize(objective, seed.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': 900, 'ftol': 1e-8})
    return opt.x.reshape(seed.shape) if opt.success and np.isfinite(opt.x).all() else None


def fit_session(camera, frames, rows, lengths, hand):
    """Return a separate display layer. Missing entries are never observations."""
    if len(frames) != len(rows):
        raise ValueError('全窗复盘的数据长度不一致')
    if len(frames) < 3 or not camera:
        return None
    inputs = _inputs(camera, frames, rows, hand)
    start, valid, paired, front, back, prior, mono, grip, _ = inputs
    solved = _fit(camera, frames, rows, lengths, inputs)
    if solved is None:
        return None
    limited = np.ones_like(paired, bool)
    accepted = np.zeros_like(paired)
    result = start.copy()
    targets = [front, back]
    masks = [valid, paired]
    # Restore any stereo joint which the estimate cannot improve within the
    # per-frame bounds. No clipping or replacing the original measurement.
    for alpha in (1., .5, .25, .125):
        use = valid & ~accepted
        if not np.any(use):
            break
        proposal = start+alpha*(solved-start)
        keep = camera.visible(proposal) & (proposal[..., 2] > -3.2) & (proposal[..., 2] < .10)
        keep &= np.where(paired, np.linalg.norm(proposal-start, axis=2) <= .035,
                         np.linalg.norm(proposal-prior, axis=2) <= .18)
        for v in (0, 1):
            mask = masks[v] & use
            if not np.any(mask):
                continue
            xy = targets[v][mask]
            prev = np.linalg.norm(camera.project(start[mask], v)-xy, axis=1)
            err = np.linalg.norm(camera.project(proposal[mask], v)-xy, axis=1)
            bound = np.where(paired[mask], np.minimum(PAIR_LIMIT*camera.scale, prev+2*camera.scale),
                             10*camera.scale)
            keep[mask] &= err <= bound
        accepted |= keep & use
        result[keep & use] = proposal[keep & use]
        if alpha == 1.:
            limited = ~accepted
    layers, counts = [], Counter()
    for i in range(len(frames)):
        joints, inferred, supported = {}, [], []
        for j, name in enumerate(NAMES):
            if not valid[i, j]:
                continue
            pt = result[i, j]
            if not paired[i, j]:
                if not accepted[i, j]:
                    continue
                parent = PARENT.get(j)
                if parent is not None:
                    link = NAMES[parent]
                    length = lengths.get(link.split('_')[1]+'_'+name.split('_')[1])
                    if not length or link not in joints or abs(math.dist(joints[link], pt)-length) > .25*length:
                        continue
                elif not any(paired[i, k] for k in TORSO):
                    continue
                inferred.append(name)
            joints[name] = pt
            if grip[i, j]:
                supported.append(name)
        counts['grip_terms'] += len(supported)
        counts['front_estimates'] += len(inferred)
        counts['limited'] += int(np.count_nonzero(limited[i] & paired[i]))
        counts['stereo_anchors'] += int(paired[i].sum())
        counts['frames'] += bool(joints)
        layers.append(dict(joints=joints, inferred=inferred, grip=supported))
    return dict(policy=POLICY, frames=layers, counts=dict(counts))
