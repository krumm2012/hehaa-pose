"""Selective, whole-exposure stereo review. The frozen journal is never edited."""
from collections import Counter
from copy import copy
import math
from pathlib import Path
from statistics import median
import time

from pipeline.live_skeleton import LiveSkeleton, TORSO
from . import POSE_MODES
from .body import SCENE_LIMIT, _pairs, _screen, reconstruct_body
from .observations import JOINTS, VIEWS, adjacent, points
from .pose_models import ARM_CROPS, InsufficientROI, RTMPoseX, Unavailable, YoloM, valid_crops
from .preview import decoded

MODELS = {'yolo26n-pose.mlpackage': 'n', 'yolo26m-pose.mlpackage': 'm'}
IDENTITY_LIMIT = .10
ARM_CONFIRM_M = .045


def quality(direct, hand):
    torso = sum(k in direct for k in TORSO)
    arm = torso >= 3 and all(hand+'_'+part in direct for part in ('shoulder', 'elbow', 'wrist'))
    return dict(torso=torso, arm=arm, paired=len(direct))


def _direct(frame, hand):
    return quality(frame['joints'].keys() - set(frame['estimated']), hand)


def _needs_review(q):
    return q['torso'] < 4 or not q['arm']


def _gain(old, new):
    if old['torso'] > new['torso'] or (old['arm'] and not new['arm']):
        return 'would_lose_support'
    if new['torso'] == old['torso'] and new['arm'] == old['arm']:
        return 'no_gain'
    return None


def coverage(frames, states):
    """No inferred endpoints, gap interpolation, cross-page links or nominal clocks."""
    connected = [i > 0 and adjacent(frames[i-1], frame) for i, frame in enumerate(frames)]

    def count(flags):
        length = missing = longest = gap = gaps = links = runs = 0
        for linked, ok in zip(connected, flags):
            if not linked:
                length = missing = 0
            if ok:
                links += length > 0
                runs += length == 0
                length += 1
                longest = max(longest, length)
                missing = 0
            else:
                gaps += missing == 0
                missing += 1
                gap = max(gap, missing)
                length = 0
        return dict(frames=sum(flags), links=links, runs=runs, longest=longest, gaps=gaps, longest_gap=gap)

    return dict(frames=len(states), intervals=sum(connected), torso4=sum(q['torso'] == 4 for q in states),
                paired_joints=sum(q['paired'] for q in states),
                skeleton=count([q['torso'] >= 3 for q in states]), arm=count([q['arm'] for q in states]))


def _same_player(original, candidate):
    # Match both images to this exposure. Confidence scales differ by engine.
    for view in VIEWS:
        a, b = original[view], candidate[view]
        common = [k for k in TORSO if k in a and k in b]
        lengths = [math.dist(p[s+'shoulder'], p[s+'hip']) for p in (a, b) for s in ('left_', 'right_')
                   if s+'shoulder' in p and s+'hip' in p]
        if (len(common) < 3 or not lengths or median(lengths) <= 0
                or median(math.dist(a[k], b[k]) for k in common) > IDENTITY_LIMIT*median(lengths)):
            return False
    return True


def _hypothesis(row, views, original, guard, camera, lengths, hand):
    body, rejected = {}, {}
    for v in VIEWS:
        body[v], rejected[v] = points(views.get(v), JOINTS, row['frame_id'], row['source_frame_size'])
    if not _same_player(original, body):
        return None, 'identity_mismatch'
    # Try a candidate without advancing the accepted history on failure.
    probe = copy(guard)
    probe.intervals = guard.intervals.copy()
    checked = probe.update(dict(row, pose_observations=views))
    if checked['reason']:
        return None, checked['reason']
    veto = {k: reason for k, reason in checked['rejections'].items()
            if reason in ('arm_jump', 'outside_mirror', 'missing_parent', 'bone_outlier')}
    proposed = dict(body=body, rejected=rejected, pose_veto=veto)
    direct = _pairs(camera, proposed)
    if proposed['anchor_px'] is None or proposed['anchor_px'] > SCENE_LIMIT*camera.scale:
        return None, 'anchor_conflict'
    for key, reason in veto.items():
        direct.pop(key, None)
        proposed['joint_rejections'][key] = reason
    _screen([direct], [proposed], lengths)
    result = quality(direct, hand)
    if result['torso'] < 3:
        return None, 'torso_conflict'
    proposed['quality'] = result
    proposed['direct'] = direct
    return proposed, None


class _Stage:
    """Lazy, page-local engine. Do not retry a broken installation for every frame."""
    def __init__(self, factory, session, meta):
        self.factory, self.session, self.meta = factory, session, meta
        self.engine = self.last = None
        self.stats = dict(requested=0, calls=0, retries=0, accepted=0, selected=0, load_ms=0., infer_ms=0.,
                          unavailable=None, reasons=Counter())

    def run(self, image, row, frame, *, wider=False, recipe=None):
        stats = self.stats
        if not recipe:
            stats['retries' if wider else 'requested'] += 1
        if stats['unavailable']:
            return None, stats['unavailable']
        if self.engine is None:
            start = time.perf_counter()
            try:
                self.engine = self.factory(self.session, self.meta)
                stats['engine'] = self.engine.info
            except Unavailable as error:
                stats['unavailable'] = str(error)
            except Exception as error:
                stats['unavailable'] = 'load_failed'
                stats['error_type'] = type(error).__name__
            finally:
                stats['load_ms'] = (time.perf_counter()-start)*1000
            if stats['unavailable']:
                return None, stats['unavailable']
        continuous = self.last is not None and adjacent(self.last, frame)
        self.last = None
        start = time.perf_counter()
        try:
            stats['calls'] += 1
            if recipe:
                views = self.engine.infer(image, row, continuous, recipe=recipe)
            elif wider:
                views = self.engine.infer(image, row, continuous, wider=True)
            else:
                views = self.engine.infer(image, row, continuous)
            self.last = frame
            return views, None
        except InsufficientROI:
            stats['calls'] -= 1
            return None, 'insufficient_roi'
        except Unavailable as error:
            stats['unavailable'] = str(error)
        except Exception as error:
            stats['unavailable'] = 'inference_failed'
            stats['error_type'] = type(error).__name__
        finally:
            stats['infer_ms'] += (time.perf_counter()-start)*1000
        return None, stats['unavailable']

    def close(self):
        if self.engine is not None:
            self.engine.close()


def _replace(frame, proposal, step):
    record = frame['pose_review']
    if 'original' not in record:
        record['original'] = {key: frame[key] for key in ('body', 'rejected', 'geometry_ok', 'joint_rejections')}
    record['selected_step'] = step
    frame.update({k: proposal[k] for k in ('body', 'rejected', 'pose_veto')})


def _review_frame(stages, order, frame, row, image, guard, camera, lengths, hand, neighbor):
    record = frame['pose_review']
    best, source, chosen = record['before'], 'recorded', row
    original = frame['body']
    localized, retry = row, False
    for step in order:
        if not _needs_review(best):
            break
        wider = step == 'x_context'
        if wider and not retry:
            break
        name = 'x' if wider else step
        stage = stages[name]
        views, reason = stage.run(image, localized, frame, wider=wider)
        attempt = record[step] = {}
        if name == 'x':
            attempt['localized_by'] = 'm' if localized is not row else 'recorded'
        if not reason:
            proposal, reason = _hypothesis(row, views, original, guard, camera, lengths, hand)
            if proposal:
                attempt['quality'] = proposal['quality']
                attempt['wrist_px'] = proposal['pair_errors_px'].get(hand+'_wrist')
                attempt['wrist_rejection'] = proposal['joint_rejections'].get(hand+'_wrist')
                if name == 'm':
                    # Use a verified M torso as a locator even if its wrist
                    # failed. X still supplies *all* the new measurements.
                    localized = dict(row, pose_observations=views)
                elif (not wider and neighbor is not None and not best['arm'] and not proposal['quality']['arm']
                      and not {'arm_jump', 'outside_mirror'}.intersection(proposal['pose_veto'].values())):
                    # One wider crop at a directly supported gap edge. Never
                    # count a previous correction as support for another one.
                    retry = True
                    attempt['neighbor_frame'] = neighbor
                reason = _gain(best, proposal['quality'])
        attempt['result'] = reason or 'accepted'
        stage.stats['reasons'][attempt['result']] += 1
        if not reason:
            if source != name:
                stage.stats['accepted'] += 1
            chosen = dict(row, pose_observations=views)
            best, source = proposal['quality'], name
            _replace(frame, proposal, step)
        elif stage.stats['unavailable']:
            # X is a refinement of an actual M review. Never silently skip M.
            break
    if source != 'recorded':
        stages[source].stats['selected'] += 1
    record.update(source=source, after=best)
    return chosen


def _recipes(frame, wrist, anchored):
    """Bound extra crops by the failed checks, never by clip or frame number."""
    p = frame['pose_review']
    bad_length = frame['joint_rejections'].get(wrist) == 'bone_outlier'
    weak_torso = p['before']['torso'] < 3
    yield 'torso'
    if bad_length:
        yield 'upper'
        yield 'tilt_right'
    else:
        yield 'flip'
    if weak_torso or bad_length or p['x']['result'] in ('identity_mismatch', 'mirror_jump'):
        yield 'tilt_left'
    if wrist not in frame['body']['back']:
        yield 'across'
    if (weak_torso or wrist not in frame['body']['front']
            or p.get('m', {}).get('result') in ('anchor_conflict', 'torso_conflict')):
        yield 'turn'
        yield 'reach'
    # Stronger appearance changes only at a supported gap edge. An elbow
    # or wrist in shadow often blends into clothing in the mirror.
    if anchored and (bad_length or wrist not in frame['body']['back']):
        yield 'contrast_turn'
        if bad_length:
            yield 'contrast_upper'
            yield 'contrast_torso'
        else:
            yield 'contrast_flip'


def _arm_candidate(stage, guard, row, image, frame, camera, lengths, hand, anchored):
    p = frame['pose_review']
    prior = p.get('original', frame)['body']
    wrist, elbow = hand+'_wrist', hand+'_elbow'
    checks = p['arm_review'] = dict(previous=p.get('selected_step', 'recorded'), anchored=anchored,
                                    wrist_reason=frame['joint_rejections'].get(wrist), attempts={})

    def evaluate(recipe):
        attempt = checks['attempts'][recipe] = {}
        views, reason = stage.run(image, row, frame, recipe=recipe)
        if not reason:
            proposal, reason = _hypothesis(row, views, prior, guard, camera, lengths, hand)
            if proposal:
                attempt['wrist_px'] = proposal['pair_errors_px'].get(wrist)
                attempt['wrist_reason'] = proposal['joint_rejections'].get(wrist)
                if not _same_player(frame['body'], proposal['body']):
                    reason = 'identity_mismatch'
                elif not proposal['quality']['arm']:
                    reason = 'arm_incomplete'
                else:
                    reason = _gain(p['after'], proposal['quality'])
        if reason:
            attempt['result'] = reason
            return None
        attempt['result'] = 'qualified'
        return views, proposal

    confirmations = {}
    for recipe in _recipes(frame, wrist, anchored):
        if stage.stats['unavailable']:
            break
        result = evaluate(recipe)
        if not result:
            continue
        views, proposal = result
        if not anchored:
            # A new run with neither a previous paired arm nor a paired
            # next frame must pass a second, distinct two-view crop. It
            # can veto a solution, never supply a missing coordinate.
            variants = ('check_box', 'check_torso', 'check_tilt') if recipe == 'torso' else ('check_wide',)
            xyz = proposal['direct']
            for check in variants:
                if stage.stats['unavailable']:
                    break
                if check not in confirmations:
                    confirmations[check] = evaluate(check)
                corroboration = confirmations[check]
                if corroboration:
                    other = corroboration[1]['direct']
                    delta = max(math.dist(xyz[k], other[k]) for k in (elbow, wrist))
                    checks['attempts'][recipe].setdefault('differences_m', {})[check] = delta
                    if delta <= ARM_CONFIRM_M:
                        checks['confirmed_by'] = check
                        break
            if 'confirmed_by' not in checks:
                checks['attempts'][recipe]['result'] = 'unconfirmed'
                continue
        checks['attempts'][recipe]['result'] = 'accepted'
        checks['selected'] = recipe
        return recipe, views, proposal
    return None


def _review_arms(stages, meta, session, rows, camera, video, frames, audit, info):
    """Keep the first pass frozen. Only retry its still-incomplete X frames."""
    hand = meta['hand']
    stage = stages['x']
    need = []
    for i, f in enumerate(frames):
        p = f['pose_review']
        p['cascade'] = p['after']
        if (not p['after']['arm'] and 'x' in p and p['x']['result'] != 'insufficient_roi'
                and not stage.stats['unavailable']):
            need.append(i)
    detail = info['arm_review'] = dict(
        baseline=coverage(frames, [f['pose_review']['cascade'] for f in frames]),
        frames=0, calls=0, accepted=0, recipes=Counter(), crops=ARM_CROPS, confirm_m=ARM_CONFIRM_M)
    if not need:
        return
    calls = stage.stats['calls']
    guard = LiveSkeleton(session, meta['size'])
    last = -1
    for j, image, _ in decoded(video, meta, [frames[i] for i in need]):
        if stage.stats['unavailable']:
            continue  # Complete decoding and the final evidence-hash check.
        i = need[j]
        frame, row = frames[i], rows[i]
        p = frame['pose_review']
        for k in range(last+1, i+1):
            if not frames[k]['continuous']:
                guard.reset()
            if k < i:
                guard.update(rows[k])
        anchored = any(0 <= k < len(frames) and frames[k]['pose_review']['after']['arm']
                       and adjacent(frames[min(k, i)], frames[max(k, i)]) for k in (i-1, i+1))
        detail['frames'] += 1
        before_calls = stage.stats['calls']
        choice = _arm_candidate(stage, guard, row, image, frame, camera, audit['bone_priors_m'], hand, anchored)
        p['arm_review']['calls'] = stage.stats['calls']-before_calls
        if choice:
            recipe, views, proposal = choice
            if p['source'] != 'x':
                if p['source'] == 'm':
                    stages['m'].stats['selected'] -= 1
                stage.stats['selected'] += 1
                stage.stats['accepted'] += 1
            _replace(frame, proposal, 'x_'+recipe)
            p.update(source='x', after=proposal['quality'])
            row = dict(row, pose_observations=views)
            detail['accepted'] += 1
            detail['recipes'][recipe] += 1
        guard.update(row)
        last = i
    detail['calls'] = stage.stats['calls']-calls


def _eligibility(meta, audit, mirror, recorded):
    if meta['source_kind'] != 'video_file' or meta['hashes']['video_role'] != 'source_video':
        return 'no_original'
    if audit.get('reason'):
        return audit['reason']
    if not recorded or meta['hand'] not in ('left', 'right'):
        return 'unknown_recording'
    if (not mirror.get('polygon') or mirror.get('horizontal_flip') is not True
            or mirror.get('mask_polygon') or mirror.get('enabled') is False):
        return 'unsupported_mirror'
    return None


def review_poses(meta, session, rows, camera, video, frames, audit, mode):
    if mode not in POSE_MODES:
        raise ValueError('无效的姿态复核方式')
    start = time.perf_counter()
    model = (session.get('models') or {}).get('pose')
    recorded = MODELS.get(Path(model).name) if isinstance(model, str) else None
    dual = (session.get('camera_geometry') or {}).get('dual_view') or {}
    hand = meta['hand']
    before = [_direct(f, hand) for f in frames]
    reason = _eligibility(meta, audit, dual.get('mirror_view') or {}, recorded)
    stages = dict(m=_Stage(YoloM, session, meta), x=_Stage(RTMPoseX, session, meta))
    order = (['m'] if recorded != 'm' else []) + (['x', 'x_context'] if mode in ('cascade', 'arm') else [])
    info = meta['pose_review'] = dict(
        policy='paired_arm_review_v2' if mode == 'arm' else 'paired_pose_review_v1',
        mode=mode, recorded_model=recorded, reason=reason,
        identity_limit=IDENTITY_LIMIT, before=coverage(frames, before), skipped=Counter(),
        triggered=0, reused_m=0, changed=0, **{name: stage.stats for name, stage in stages.items()})
    needed = []
    for i, (frame, row, state) in enumerate(zip(frames, rows, before)):
        record = frame['pose_review'] = dict(before=state, after=state, source='recorded',
                                             original_wrist_px=frame['pair_errors_px'].get(hand+'_wrist'))
        if mode == 'recorded' or reason or not _needs_review(state):
            continue
        info['triggered'] += 1
        if recorded == 'm':
            info['reused_m'] += 1
        if not order:
            continue
        if frame['pts'] is None:
            record['skip'] = 'no_pts'
        elif not valid_crops(row, dual, meta['size']):
            record['skip'] = 'invalid_crops'
        elif any(sum(k in frame['body'][v] for k in TORSO) < 3 for v in VIEWS):
            record['skip'] = 'insufficient_identity'
        else:
            needed.append(i)
            continue
        info['skipped'][record['skip']] += 1
    selected = list(rows)
    if needed or mode == 'arm':
        guard = LiveSkeleton(session, meta['size']) if needed else None
        last = -1
        try:
            # Decoder failures, mismatched PTS and changed source hashes are
            # evidence errors. They must never be caught as a missing model.
            images = decoded(video, meta, [frames[i] for i in needed]) if needed else ()
            for j, image, _ in images:
                i = needed[j]
                for k in range(last+1, i):
                    if not frames[k]['continuous']:
                        guard.reset()
                    guard.update(rows[k])
                if not frames[i]['continuous']:
                    guard.reset()
                neighbor = next((frames[k]['frame_id'] for k in (i-1, i+1)
                                 if 0 <= k < len(frames) and before[k]['arm']
                                 and adjacent(frames[min(i, k)], frames[max(i, k)])), None)
                chosen = _review_frame(stages, order, frames[i], rows[i], image, guard, camera,
                                       audit['bone_priors_m'], hand, neighbor)
                selected[i] = chosen
                guard.update(chosen)
                last = i
            if mode == 'arm':
                if any(stage.stats['selected'] for stage in stages.values()):
                    audit = reconstruct_body(camera, frames, bone_priors=audit['bone_priors_m'])
                _review_arms(stages, meta, session, selected, camera, video, frames, audit, info)
        finally:
            for stage in stages.values():
                stage.close()
    info['changed'] = sum(stage.stats['selected'] for stage in stages.values())
    if info['changed'] and (mode != 'arm' or info['arm_review']['accepted']):
        audit = reconstruct_body(camera, frames, bone_priors=audit['bone_priors_m'])
    if mode == 'arm' and not reason and not any(stage.stats['unavailable'] for stage in stages.values()):
        from .wrist import stabilize
        info['stabilization'] = stabilize(camera, frames, audit.get('bone_priors_m', {}), hand)
    after = [_direct(f, hand) for f in frames]
    if any(f['pose_review']['after'] != current for f, current in zip(frames, after)):
        raise ValueError('复核结果与全窗三维骨架检查不一致')
    info['after'] = coverage(frames, after)
    info['elapsed_ms'] = (time.perf_counter()-start)*1000
    return audit
