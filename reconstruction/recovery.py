"""Offline racket recovery. Keep the recorded selection and its fit auditable."""
from collections import Counter
from itertools import product
import math

import numpy as np

from .observations import VIEWS, adjacent
from .racket import TEMPLATE, _axis, _candidates, select_paths
from .supplement import ARM_STAGE, _missing_original_depth, supplement


def mode(pose):
    return pose['mode'] if pose else 'hidden'


def _support(poses, obs, sources):
    return [dict(pose, _obs=obs, _sources=sources) for pose in poses]


def _overlap(p, q, scale):
    # Different detections of the same physical contour must not form a pair.
    if math.dist(p['grip_center'], q['grip_center']) < 30*scale:
        return True
    common = (set(p) & set(q)) - {'frame_left', 'frame_right', 'sweet_spot'}
    return bool(common) and max(math.dist(p[k], q[k]) for k in common) < 45*scale


def _rank(camera, f, wrist, a, b, length):
    p, left = a
    q, right = b
    if _overlap(p, q, camera.scale):
        return None
    pairs = [camera.triangulate(p[k], q[k]) for k in ('grip_center', 'head_top')]
    if any(t is None or t[1] > 26*camera.scale for t in pairs):
        return None
    (grip, eg), (top, et) = pairs
    depth = f['joints'].get(wrist)
    gap = max(0., math.dist(depth, grip)-.13) if depth is not None else 0.
    span = abs(math.dist(grip, top) - length*TEMPLATE[4, 1])
    return ((eg+et)/(12*camera.scale) + span/.1 + gap/.05
            - .7*(left['confidence']+right['confidence']))


def _eligible(f, wrist, view, limit):
    hand = f['body'][view].get(wrist)
    if hand is None:
        return []
    original = f['racket_sources'].get(view, {}).get('track_id')
    return [(p, src) for p, src in f['_options'][view]
            if (original is None or original == src.get('track_id'))
            and len(p) >= 6 and {'grip_center', 'head_top', 'sweet_spot'}.issubset(p)
            and math.dist(hand, p['grip_center']) <= limit]


def _try_stereo(camera, f, length, wrist, stage):
    """Use only complete independent passes. Never stitch individual landmarks."""
    limit = .05*math.hypot(camera.width, camera.height)
    front, back = (_eligible(f, wrist, v, limit) for v in VIEWS)
    pairs = []
    for a, b in product(front, back):
        if stage != max(s.get('stage', 0) for _, s in (a, b)):
            continue
        rank = _rank(camera, f, wrist, a, b, length)
        if rank is not None:
            pairs.append((rank, a, b))
    results = []
    reversed_arm = False
    limit = 12 if stage >= 3 else 8
    for rank, (_, a, b) in enumerate(sorted(pairs, key=lambda pair: pair[0])[:limit]):
        if stage < 3 and rank >= 4 and results:
            break
        obs = dict(front=a[0], back=b[0])
        poses, _ = _candidates(camera, dict(f, observations=obs), length*TEMPLATE)
        if poses and poses[0]['wrist'] == wrist:
            if all(_along_arm(f, v, wrist, obs[v], camera.scale) for v in VIEWS):
                reversed_arm = True
                continue
            results.extend(_support(poses, obs, dict(front=a[1], back=b[1])))
    reason = ('fitted' if results else 'arm_overlap' if reversed_arm else 'fit_rejected' if pairs else
              'view_conflict' if front and back else 'missing_view')
    f['racket_review']['supplement_'+str(stage) if stage else 'recorded'] = dict(
        front=len(front), back=len(back), compatible_pairs=len(pairs), status=reason)
    return results


def _along_arm(f, v, wrist, p, scale):
    """Flag a shaft running back up the forearm and ending on the arm."""
    body = f['body'][v]
    elbow = body.get(wrist.replace('wrist', 'elbow'))
    if elbow is None:
        return False
    w, h = body[wrist], p['head_top']
    arm = np.subtract(w, elbow)
    shaft = np.subtract(h, p['grip_center'])
    if arm @ shaft >= -.75*np.linalg.norm(arm)*np.linalg.norm(shaft):
        return False
    shoulder = body.get(wrist.replace('wrist', 'shoulder'))
    return any(a is not None and math.dist(h, a) < 100*scale for a in (w, elbow, shoulder))


def _try_anchored(camera, f, length, wrist, *, extra, window=False):
    # Missing direct wrist depth or a contradictory second observation is a
    # hard stop. A bad mirror crop never discards a previously accepted fit.
    if (wrist not in f['joints'] or wrist in f['estimated'] or all(f['observations'].values())):
        return []
    limit = .025*math.hypot(camera.width, camera.height)
    eligible = {v: [(p, src) for p, src in _eligible(f, wrist, v, limit)
                    if not _along_arm(f, v, wrist, p, camera.scale)] for v in VIEWS}
    results = []
    for v in VIEWS:
        other = VIEWS[1-VIEWS.index(v)]
        if f['observations'][other]:
            continue
        options = [(p, src) for p, src in eligible[v] if extra == (src['source'] == 'offline_crop')]
        if window:
            if eligible[other]:
                continue
            options = [(p, src) for p, src in options if src.get('stage') == 3]
        for p, src in sorted(options, key=lambda item: -item[1]['confidence'])[:12 if window else 8]:
            if p == f['observations'][v]:
                continue
            # If another crop suggests a second view but fails stereo, do
            # not create a new mono track. Only consider hypotheses for
            # the same already accepted 2D contour.
            if eligible[other] and (not f.get('_poses') or
                                    any(k not in f['observations'][v] or
                                        math.dist(f['observations'][v][k], p[k]) > 45*camera.scale
                                        for k in ('grip_center', 'head_top'))):
                continue
            obs = {v: p, other: {}}
            poses, _ = _candidates(camera, dict(f, observations=obs), length*TEMPLATE)
            if poses and poses[0]['wrist'] == wrist:
                results.extend(_support(poses, obs, {v: src}))
    return results


def _tracks(a, b):
    # Never carry a known identity across an anonymous crop or a track switch.
    return all(a.get(v, {}).get('track_id') == b.get(v, {}).get('track_id') for v in VIEWS)


def _angle(p, q):
    return math.acos(np.clip(_axis(p, 0, 4) @ _axis(q, 0, 4), -1., 1.))


def _motion_cost(p, q, turn, travel):
    rim = abs(_axis(p, 5, 6) @ _axis(q, 5, 6))
    jump = math.dist(p[1], q[1])
    return (_angle(p, q)/turn)**2 + 1.5*(1.-rim) + .5*(jump/travel)**2


def _change(a, b):
    if not _tracks(a['_sources'], b['_sources']):
        return 18.
    # Cap the prior so genuine fast swings can win. The output is always
    # one of the successful raw fits, never an average of two rackets.
    return min(18., _motion_cost(a['points'], b['points'], .25, .12))


def _near_contour(p, q, limit):
    return all(k in p and k in q and math.dist(p[k], q[k]) <= limit
               for k in ('grip_center', 'throat', 'head_top'))


def _confirm_single_view(frames, scale):
    """Extra mono detections can follow an arm or background logo.

    Require a second pass on the same contour, or a continuous neighbour
    with independent support. An isolated hit cannot validate another one.
    """
    confirmed = []
    pending = []
    for i, f in enumerate(frames):
        confirmed.append([])
        for pose in f['_poses']:
            v = pose['views'][0]
            src = pose['_sources'][v]
            if pose['mode'] == 'stereo' or src['source'] != 'offline_crop':
                confirmed[i].append(pose)
                continue
            p = pose['_obs'][v]
            if any(other is not src and other.get('track_id') == src.get('track_id')
                   and _near_contour(p, q, 35*scale) for q, other in f['_options'][v]):
                confirmed[i].append(pose)
            else:
                pending.append((i, v, pose))
    for f, good in zip(frames, confirmed):
        f['_poses'] = list(good)
    for i, v, pose in pending:
        f, wrist = frames[i], pose['wrist']
        p = pose['_obs'][v]
        if math.dist(p['grip_center'], f['body'][v][wrist]) > 45*scale:
            continue
        for j in (i-1, i+1):
            if not 0 <= j < len(frames) or not adjacent(frames[min(i, j)], frames[max(i, j)]):
                continue
            if any(wrist == q['wrist'] and v in q['views'] and _tracks(pose['_sources'], q['_sources'])
                   and _near_contour(p, q['_obs'][v], 110*scale) for q in confirmed[j]):
                f['_poses'].append(pose)
                break
    for i, _, _ in pending:
        if not frames[i]['_poses']:
            frames[i]['racket_reason'] = 'single_unconfirmed'


def _corroborated(f, wrist, view, scale):
    """The denser search must reproduce the contour in a second crop.

    Multiple crops are correlated. They can veto a stray detection but do
    not constitute another camera or multiple terms in the fitting loss.
    """
    options = [(p, s) for p, s in _eligible(f, wrist, view, 60*scale)
               if math.dist(p['grip_center'], p['head_top']) >= 45*scale
               and not _along_arm(f, view, wrist, p, scale)]
    return [(p, s) for p, s in options if any(
        (s.get('region'), s.get('rotation_ccw_deg')) != (t.get('region'), t.get('rotation_ccw_deg'))
        and s.get('track_id') == t.get('track_id') and _near_contour(p, q, 30*scale)
        for q, t in options)]


def _alternative(old, pose):
    if old is None:
        return True
    if (old['wrist'] != pose['wrist'] or not _tracks(old['_sources'], pose['_sources'])
            or not set(old['views']).issubset(pose['views'])):
        return False
    # An orientation prior alone must not buy a worse image fit. Check each
    # shared view, and keep wrist consistency within the positional uncertainty.
    if any(pose['fit'][v]['rms_px'] > old['fit'][v]['rms_px'] for v in old['views']):
        return False
    gap = old['grip_gap_m']
    return gap is None or (pose['grip_gap_m'] is not None and pose['grip_gap_m'] <= gap+.015)


def _independent_stereo(camera, raw, length, wrist, anchor, candidates):
    """Require the same corroborated stereo fit with and without the new wrist.

    A single-view hypothesis enabled only by a newly recovered wrist can have
    a smaller one-image residual than *any* paired fit. Check for independent
    stereo support before considering this new single-view fallback.
    """
    if (mode(anchor) != 'anchored' or not candidates or mode(candidates[0]) != 'stereo'
            or anchor['wrist'] != wrist or not _missing_original_depth(raw, wrist)):
        return []
    prior = dict(raw, body=raw['pose_review']['original']['body'], racket_review={},
                 joints={k: v for k, v in raw['joints'].items() if k != wrist})
    prior['_options'] = {v: _corroborated(prior, wrist, v, camera.scale) for v in VIEWS}
    independent = _try_stereo(camera, prior, length, wrist, stage=3)
    side, = anchor['views']
    return [p for p in candidates if p['wrist'] == wrist and _tracks(anchor['_sources'], p['_sources'])
            and _near_contour(anchor['_obs'][side], p['_obs'][side], 30*camera.scale)
            and p['grip_gap_m'] is not None and p['grip_gap_m'] <= anchor['grip_gap_m']+.015
            and any(p['_sources'] == q['_sources'] and p['_obs'] == q['_obs']
                    and p['rim_swap'] == q['rim_swap'] for q in independent)]


def _window_change(a, b):
    """Bound the influence of speed without tying every fast depth branch."""
    if not _tracks(a['_sources'], b['_sources']):
        return 18.
    dt = b['_pts']-a['_pts']
    # Match the original 0.25 rad / 0.12 m scales at a 40 ms interval.
    step = _motion_cost(a['points'], b['points'], 6.25*dt, 3.*dt)
    return step/(1.+step/18.)


def _review_step(a, b):
    if not adjacent(a, b) or not a['racket'] or not b['racket']:
        return None, None
    u, v = a['racket'], b['racket']
    if u['wrist'] != v['wrist'] or not _tracks(u['_sources'], v['_sources']):
        return None, None
    p, q = u['points'], v['points']
    return math.degrees(_angle(p, q)), math.dist(p[1], q[1])


def _refine_window(camera, frames, length, wrist):
    """Compare complete rigid hypotheses with fixed neighbours on either side."""
    if not any('_window_options' in f for f in frames):
        return
    sequence = []
    for i, f in enumerate(frames):
        old = f['racket']
        choices = [old] if old else []
        options = f.pop('_window_options', None)
        if options is not None:
            raw = dict(f, _options=options)
            checked = {v: _corroborated(raw, wrist, v, camera.scale) for v in VIEWS}
            trial = dict(f, _options=checked)
            extra = _try_stereo(camera, trial, length, wrist, stage=3)
            if not extra and mode(old) != 'stereo':
                extra = _try_anchored(camera, trial, length, wrist, extra=True, window=True)
            stereo = _independent_stereo(camera, raw, length, wrist, old, extra)
            extra = stereo or [p for p in extra if _alternative(old, p)]
            if extra and mode(old) == 'anchored' and mode(extra[0]) == 'stereo':
                choices = []
            choices.extend(extra)
            angle, travel = _review_step(frames[i-1], f) if i else (None, None)
            f['racket_review']['window'] = dict(previous=mode(old), alternatives=len(extra),
                                                previous_step_deg=angle, previous_grip_step_m=travel)
            if stereo:
                f['racket_review']['window']['verified_without_new_wrist'] = True
        # Keep the original fit cost in the exported pose. The extra term
        # scores tip stability; the withheld sweet spot never votes.
        poses = [dict(p, _original=p, _pts=f['pts'], cost=p['cost']+sum(
            (e['head_px']/(6*camera.scale))**2 for e in p['fit'].values())) for p in choices]
        sequence.append(dict(frame_id=f['frame_id'], pts=f['pts'], continuous=f['continuous'], _poses=poses))
    # A single view cannot determine the depth branch in isolation. At least
    # one endpoint must already have a pose, or have new stereo support.
    for i, (f, step) in enumerate(zip(frames, sequence)):
        if 'window' not in f['racket_review'] or not step['_poses'] or step['_poses'][0]['mode'] != 'anchored':
            continue
        neighbours = [q for j in (i-1, i+1) if 0 <= j < len(frames)
                      and adjacent(frames[min(i, j)], frames[max(i, j)]) for q in sequence[j]['_poses']
                      if q['wrist'] == wrist and (f['racket'] or frames[j]['racket'] or q['mode'] == 'stereo')]
        step['_poses'] = [p for p in step['_poses'] if p['_original'] is f['racket']
                          or any(_tracks(p['_sources'], q['_sources']) for q in neighbours)]
        f['racket_review']['window']['alternatives'] = len(step['_poses'])-int(f['racket'] is not None)
    select_paths(sequence, connected=adjacent, transition=_window_change, same_mode=False)
    for i, (f, step) in enumerate(zip(frames, sequence)):
        if 'window' in f['racket_review']:
            selected = step['racket'] and step['racket']['_original']
            window = f['racket_review']['window']
            window['changed'] = selected is not f['racket']
            f['racket'] = selected
            window['step_deg'], window['grip_step_m'] = _review_step(frames[i-1], f) if i else (None, None)


def recover(camera, frames, length, rows, video, meta, session, refine):
    wrist = meta['hand']+'_wrist'
    for f in frames:
        initial = f['racket']
        f['before'] = dict(mode=mode(initial), reason=f['racket_reason'], trail_link=f['trail_link'],
                           views=[v for v in VIEWS if f['observations'][v]],
                           points=initial['points'] if initial else None)
        f['racket_review'] = {}
        primary = f.pop('_primary')
        if initial and initial['mode'] == 'stereo':
            # Reference poses are frozen. Never replace an accepted stereo fit.
            fits = _support([initial], f['observations'], f['racket_sources'])
        elif f['geometry_ok']:
            fits = _try_stereo(camera, f, length, wrist, stage=0)
            if not fits:
                if initial and initial['wrist'] == wrist:
                    v = initial['views'][0]
                    if _along_arm(f, v, wrist, f['observations'][v], camera.scale):
                        f['racket_reason'] = 'arm_overlap'
                    else:
                        fits = _support(primary, f['observations'], f['racket_sources'])
                fits.extend(_try_anchored(camera, f, length, wrist, extra=False))
        else:
            fits = []
        f['_poses'] = fits
        f['reuse_mode'] = mode(fits[0] if fits else None)
    if refine:
        def resolve(f, stage, *, options=None):
            trial = f
            if stage == ARM_STAGE:
                raw = dict(f, _options=options)
                trial = dict(f, _options={v: _corroborated(raw, wrist, v, camera.scale) for v in VIEWS})
            poses = _try_stereo(camera, trial, length, wrist, stage)
            if poses:
                f['_poses'] = poses
            return bool(poses)

        meta['racket_supplement'] = supplement(video, rows, frames, meta, session, resolve)
        for f in frames:
            if 'supplement_1' in f['racket_review'] and (not f['_poses'] or f['_poses'][0]['mode'] == 'anchored'):
                f['_poses'].extend(_try_anchored(camera, f, length, wrist, extra=True))
        _confirm_single_view(frames, camera.scale)
    select_paths(frames, connected=adjacent, transition=_change, same_mode=False)
    if refine:
        _refine_window(camera, frames, length, wrist)
    for f in frames:
        f.pop('_options')
        if f['racket']:
            f['observations'] = f['racket'].pop('_obs')
            f['racket_sources'] = f['racket'].pop('_sources')
            f['racket_reason'] = None
        elif not f['racket_reason']:
            f['racket_reason'] = 'hand_conflict'
        elif f['racket_reason'] == 'no_observation':
            attempts = [a for a in f['racket_review'].values() if 'status' in a]
            statuses = {a['status'] for a in attempts}
            if 'arm_overlap' in statuses:
                f['racket_reason'] = 'arm_overlap'
            elif 'fit_rejected' in statuses:
                f['racket_reason'] = 'fit_rejected'
            elif 'view_conflict' in statuses:
                f['racket_reason'] = 'view_conflict'
            elif any(a['front'] or a['back'] for a in attempts):
                f['racket_reason'] = ('no_wrist_depth' if wrist not in f['joints'] or wrist in f['estimated']
                                      else 'fit_rejected')


def trail_break(a, b):
    """Review-only transitions. Never relax the original motion evidence."""
    u, v = a['racket'], b['racket']
    if not u or not v:
        return 'missing'
    if not adjacent(a, b):
        return 'source_time'
    if u['wrist'] != v['wrist'] or not _tracks(a['racket_sources'], b['racket_sources']):
        return 'identity'
    p, q = u['points'], v['points']
    x, y = p[4]-p[0], q[4]-q[0]
    if x @ y < .5*np.linalg.norm(x)*np.linalg.norm(y):
        return 'angle'
    if math.dist(p[1], q[1]) > .30 or math.dist(p[3], q[3]) > .72:
        return 'displacement'
    h, k = a['joints'].get(u['wrist']), b['joints'].get(u['wrist'])
    if h is not None and k is not None and math.dist(p[1]-h, q[1]-k) > .16:
        return 'grip'
    return None


def review_trails(frames):
    for i, f in enumerate(frames):
        f['display_break'] = trail_break(frames[i-1], f) if i else 'start'
        f['display_link'] = f['display_break'] is None
    return dict(before=dict(Counter(f['before']['mode'] for f in frames)),
                reuse=dict(Counter(f['reuse_mode'] for f in frames)),
                links_before=sum(f['before']['trail_link'] for f in frames),
                links=sum(f['display_link'] for f in frames),
                stereo_links_before=sum(f['before']['trail_link'] and f['before']['mode'] == 'stereo'
                                        for f in frames),
                stereo_links=sum(f['display_link'] and mode(f['racket']) == 'stereo'
                                 and mode(frames[i-1]['racket']) == 'stereo' for i, f in enumerate(frames)),
                breaks=dict(Counter(f['display_break'] for f in frames[1:] if f['display_break'])))
