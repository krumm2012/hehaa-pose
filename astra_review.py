"""Offline review, separate AI/human decisions, immutable publication and effective event projection."""
import fcntl
import re
import time
import uuid
from copy import deepcopy
from pathlib import Path

from analysis_metric_delivery import normalize_swing_event_for_delivery
from astra_evidence import cases_for, digest, frame_fact, geometry_key, manifest_path, read_session, visual_evidence
from astra_protocol import ask, qualified_metrics
from control_panel.recording_time import training_time
from manual_annotation_contract import require_manual_frame_id
from manual_review_workflow import (_atomic_json, _load_json, _sha256_json, _REVIEW_LOCK,
                                    _review_source_revision, derive_manual_coach_events,
                                    discover_session_paths, VALID_STROKE_TYPES)

MARKER = 'astra_current.json'
BATCH_SIZE = 3
STAGES = ('calibration', 'coaching', 'audit')


def snapshot(directory, original=None):
    marker = directory / MARKER
    if not marker.is_file():
        return None
    index = _load_json(marker)
    rid = index['revision_id']
    if not re.fullmatch('[0-9a-f]{32}', rid):
        raise ValueError('Astra 版本无效')
    path = directory / 'astra_revisions' / (rid + '.json')
    if index['sha256'] != digest(path):
        raise ValueError('Astra 版本校验失败')
    state = _load_json(path)
    paths = discover_session_paths(directory)
    manifest = manifest_path(directory)
    if (state['revision_id'] != rid or state['session_id'] != directory.name
            or state.get('manifest_sha256') and state['manifest_sha256'] != digest(manifest)
            or not state.get('geometry') or state['geometry'] != geometry_key(_load_json(manifest))
            or state['source_event_sha256'] != _sha256_json(original if original is not None else _load_json(paths['events']))
            or state['frame_sha256'] != digest(paths['frames'])):
        raise ValueError('原始会话已变化，Astra 结果已过期')
    return state


def load_effective_ai(session_dir: Path, original_document: dict):
    state = snapshot(session_dir, original_document)
    if state is None:
        return None
    return dict(original_document, events=state['events'], revision_id=event_version(state),
                publication_id=state['revision_id'], revision_source='astra')


def event_version(state):
    return state.get('event_revision_id', state['revision_id'])


def _version(paths):
    directory = paths['session_dir']
    marker = directory / MARKER
    return _review_source_revision(paths), digest(marker) if marker.exists() else None, digest(manifest_path(directory))


def _publish(paths, state, expected, *, events_changed=True):
    directory = paths['session_dir']
    with _REVIEW_LOCK, (directory / '.manual_review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if expected != _version(paths):
            raise ValueError('会话或审核已更新，请刷新后重试')
        rid = uuid.uuid4().hex
        state['event_revision_id'] = rid if events_changed else event_version(state)
        state['manifest_sha256'] = expected[2]
        state.update(previous_revision_id=state.get('revision_id'), revision_id=rid, updated_at=time.time())
        path = directory / 'astra_revisions' / (rid + '.json')
        _atomic_json(path, state)
        _atomic_json(directory / MARKER, {'revision_id': rid, 'sha256': digest(path),
                                          'source_event_sha256': state['source_event_sha256'],
                                          'frame_sha256': state['frame_sha256']})
    return state


def _annotation(case, decision, valid=True):
    a, c, b = case['original']
    contact = decision['contact']
    return {'annotation_id': 'astra-' + str(case['case']), 'annotation_origin': 'astra',
            'source_event_id': case['source_event_id'], 'actual_stroke_type': decision['stroke'],
            'valid_hit': valid, 'needs_review': True,
            'frames': {'start': decision['start'], 'contact': c if contact is None else contact, 'end': decision['end']}}


def recompute(doc, records, annotations):
    if not annotations:
        return {}
    draft = {'schema_version': 'swing_manual_annotations_v2', 'timeline_review_complete': False,
             'source': {'reference_method': 'model_assisted_review', 'model_predictions_visible': True},
             'events': annotations}
    # Reuse the same source-time windows as the manual editor, without approving its human checklist.
    edits = {a['source_event_id']: a for a in annotations}
    originals = []
    for original in doc['events']:
        e = dict(original)
        edit = edits.get(e['event_id'])
        if edit:
            e['is_shadow_swing'] = False
            if e.get('contact_frame') != edit['frames']['contact'] or e.get('contact_status') == 'shadow_swing':
                e['contact_status'] = 'candidate'
                e['evidence'] = {}
                for key in ('impact_freeze_path', 'impact_freeze_url', 'impact_freeze_source_frame_id', 'snapshots'):
                    e.pop(key, None)
            for key in ('analysis_metrics', 'extended_biomechanics', 'practice_score', 'scoring_blockers'):
                e.pop(key, None)
        originals.append(e)
    derived = derive_manual_coach_events(dict(doc, events=originals), draft, records)
    events = {}
    for e in derived['events']:
        provenance = e['review_provenance']
        key = int(provenance['annotation_id'].split('-')[-1])
        provenance['mode'] = 'astra_recomputed'
        for field in ('practice_review', 'human_coach_review', 'human_practice_score', 'human_contact_review'):
            e.pop(field, None)
        e['manual_anchor_evidence']['reference_semantics'] = 'review_candidate_not_human_confirmation'
        e['timing'] = {'latency_scope': 'offline_recomputation'}
        e['extended_biomechanics'] = e['biomechanics'].get('extended_biomechanics') or {}
        e['session_id'] = doc['session']['session_id']
        events[key] = normalize_swing_event_for_delivery(e)
    return events


def _classify(case, decision, coach, audit):
    original = case['original']
    correction = (decision['verdict'] == 'invalid' or case['missing_candidate'] or decision['stroke'] != case['stroke']
                  or decision['contact'] != original[1] or [decision['start'], decision['end']] != original[::2])
    uncertain = (decision['view_conflict'] or decision['verdict'] == 'uncertain'
                 or audit['calibration'] != 'support' or (decision['verdict'] == 'valid' and
                 (not case['motion'] or decision['contact'] is None or decision['stroke'] in ('Unknown', 'Unclear'))))
    status = 'uncertain' if uncertain else ('ai_corrected' if correction else 'ai_reviewed')
    advice_ok = not uncertain and decision['verdict'] == 'valid' and audit['coaching'] == 'support'
    if uncertain or audit['coaching'] == 'conflict':
        priority = 'required'
    elif correction or audit['coaching'] == 'uncertain' or coach['focus'] == 'none':
        priority = 'recommended'
    else:
        priority = 'automatic'
    return {'case': case, 'calibration': decision, 'coaching': coach, 'audit': audit, 'priority': priority,
            'status': status, 'advice_active': advice_ok}


def _project(state, doc, records):
    originals = {e['event_id']: e for e in doc['events']}
    next_id = max(originals, default=0) + 1
    untouched, annotations, rows = [], [], {}
    for item in state['items']:
        case = item['case']
        source = case['source_event_id']
        human = item.get('human') or {}
        decision = human.get('decision', item['calibration'])
        key = case['case']
        item['event_id'] = source if source is not None else next_id + key
        if item['status'] == 'uncertain' or human.get('action') == 'reject':
            if source is not None:
                raw = dict(originals[source], source_event_id=source, astra_status=item['status'], astra_case=key)
                if human:
                    raw['post_review'] = human
                untouched.append(raw)
            continue
        if decision['verdict'] != 'valid':
            continue
        annotation = _annotation(case, decision)
        annotations.append(annotation)
        rows[key] = item
    derived = recompute(doc, records, annotations)
    for key, event in derived.items():
        item = rows[key]
        human = item.get('human') or {}
        event['event_id'] = item['event_id']
        event['astra_status'] = item['status']
        event['astra_case'] = key
        event['review_provenance']['mode'] = 'human_post_review' if human else 'astra_recomputed'
        if item['advice_active']:
            event['astra_coaching'] = current_coach(item)
        if human:
            event['post_review'] = human
        if event['source_event_id'] is None:
            event['contact_status'] = 'candidate'
    events = sorted(untouched + list(derived.values()), key=lambda e: e['start_frame'])
    for left, right in zip(events, events[1:]):
        if left['end_frame'] >= right['start_frame'] and (left.get('astra_status') == 'human_corrected'
                                                         or right.get('astra_status') == 'human_corrected'):
            raise ValueError('人工修正的动作区间与相邻事件重叠')
    state['events'] = events


def camera_view(doc):
    # This description applies to the main image, not the reflected crop.
    if (doc.get('session') or {}).get('stream_id') == 'court01-main':
        return '相机俯视、正对学员。学员正面朝向镜头时，画面左侧对应学员右侧。'
    return None


def _batch(cases, doc, records, times, tiles, progress, transport):
    frames = sorted({fid for c in cases for fid in c['frames']})
    images = [tiles[i] for i in frames]
    by_frame = {r['frame_id']: r for r in records}
    calls = []

    def request(stage, facts):
        progress(stage)
        options = {'transport': transport} if transport is not None else {}
        rows, meta = ask(stage, facts, images, **options)
        calls.append(meta)
        return rows

    facts = [dict({k: v for k, v in c.items() if k != 'source_event_id'},
                  timeline=[frame_fact(by_frame[i], times[i]) for i in c['frames']]) for c in cases]
    decisions = request('calibration', facts)
    progress('recompute')
    annotations = [_annotation(c, decisions[c['case']]) for c in cases if decisions[c['case']]['verdict'] == 'valid']
    derived = recompute(doc, records, annotations)
    summaries = []
    for case in cases:
        k = case['case']
        action = decisions[k]
        event = derived.get(k, {})
        metrics = qualified_metrics(event) if action['contact'] is not None else {}
        summaries.append(dict(action, frames=case['frames'], camera_view=camera_view(doc), qualified_2d_metrics=metrics,
                              phase_counts=event.get('phase_counts', {})))
    coaches = request('coaching', summaries)
    audits = request('audit', [dict(s, original=c['original'], candidates=c['candidates'],
                                    assessment=coaches[c['case']]) for c, s in zip(cases, summaries)])
    return [_classify(c, decisions[c['case']], coaches[c['case']], audits[c['case']]) for c in cases], calls


def run_review(directory, progress=lambda stage: None, transport=None):
    paths = discover_session_paths(directory)
    expected = _version(paths)
    if paths['state'].exists() or paths['annotations'].exists():
        raise ValueError('此会话已有人工复核或草稿，请在原审核页继续，避免覆盖')
    previous = snapshot(directory)
    if previous:
        return previous
    paths, doc, records, manifest, times, video = read_session(directory)
    cases = cases_for(doc, records, times)
    if not cases:
        raise ValueError('未找到有逐帧运动证据的挥拍候选，请检查机位或人工补拍')
    state = {'schema': 'tennis.astra-review.v1', 'session_id': directory.name,
             'source_event_sha256': _sha256_json(doc), 'frame_sha256': digest(paths['frames']),
             'video_sha256': digest(video), 'geometry': geometry_key(manifest),
             'items': [], 'calls': [], 'accuracy_validated': False}
    tiles = visual_evidence(video, records, times, manifest, {i for c in cases for i in c['frames']})
    for index in range(0, len(cases), BATCH_SIZE):
        batch = cases[index:index + BATCH_SIZE]
        def stage(name):
            if _version(paths) != expected:
                raise ValueError('会话或审核已更新，已停止分析')
            progress(f'{index // BATCH_SIZE + 1}/{(len(cases) - 1) // BATCH_SIZE + 1} {name}')
        items, calls = _batch(batch, doc, records, times, tiles, stage, transport)
        state['items'].extend(items)
        state['calls'].extend(calls)
    automatic = [i for i in state['items'] if i['priority'] == 'automatic']
    if automatic:
        # Stable per recording; repeating an identical analysis must not reroll the audit sample.
        automatic[int(state['video_sha256'][:8], 16) % len(automatic)]['priority'] = 'sample'
    _project(state, doc, records)
    if digest(video) != state['video_sha256']:
        raise ValueError('录像在复核期间发生变化')
    return _publish(paths, state, expected)


def _edit_context(directory, payload):
    paths = discover_session_paths(directory)
    expected = _version(paths)
    if paths['state'].exists() or paths['annotations'].exists():
        raise ValueError('已有整段人工复核，需在原审核页维护')
    state = snapshot(directory)
    if not state or state['revision_id'] != payload.get('revision_id'):
        raise ValueError('审核版本已变化，请刷新')
    number = require_manual_frame_id(payload.get('case'))
    item = next((item for item in state['items'] if item['case']['case'] == number), None)
    if item is None:
        raise ValueError('找不到此拍')
    return paths, expected, state, item


def _text(payload, field):
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise ValueError('请填写审核人、可见事实或训练记录，单项最多 500 字')
    return value.strip()


def feedback(directory, payload):
    paths, expected, state, item = _edit_context(directory, payload)
    _, doc, records, manifest, times, video = read_session(directory)
    action = payload.get('action')
    if action not in ('confirm', 'correct', 'reject', 'insufficient'):
        raise ValueError('未知复核操作')
    human = {'action': action, 'reviewer': _text(payload, 'reviewer'), 'note': _text(payload, 'note'),
             'at': time.time(), 'evidence_frame': require_manual_frame_id(payload.get('evidence_frame'))}
    first, _, last = item['case']['original']
    if human['evidence_frame'] not in times or not first <= human['evidence_frame'] <= last:
        raise ValueError('请填写本拍真实证据帧')
    if action == 'correct':
        stroke = payload.get('stroke')
        if stroke not in VALID_STROKE_TYPES or type(payload.get('valid')) is not bool:
            raise ValueError('动作类型或有效性有误')
        start, contact, end = [require_manual_frame_id(payload.get(k)) for k in ('start', 'contact', 'end')]
        if not start <= contact <= end or not all(i in times for i in (start, contact, end)):
            raise ValueError('请使用存在的源帧，并保持开始、触球、结束的顺序')
        human['decision'] = {'verdict': 'valid' if payload['valid'] else 'invalid', 'stroke': stroke,
                             'start': start, 'contact': contact, 'end': end}
        human['suggestion'] = str(payload.get('suggestion') or '').strip()[:500]
        item['status'] = 'human_corrected'
    elif action == 'confirm':
        decision = item['calibration']
        if decision['verdict'] == 'uncertain' or (decision['verdict'] == 'valid' and decision['contact'] is None):
            raise ValueError('校订缺少有效判断或触球帧，请修改或选证据不足')
        item['status'] = 'human_confirmed'
    elif action == 'reject':
        item['status'] = 'human_corrected'
    else:
        item['status'] = 'uncertain'
    previous = item.get('human')
    if previous and dict(previous, at=human['at']) == human:
        # A repeated save must not discard the assessment or its retest plan.
        return state
    item.update(human=human, priority='reviewed',
                advice_active=action == 'confirm' and item['calibration']['verdict'] == 'valid'
                and item['audit']['coaching'] == 'support')
    item.pop('training', None)
    item.pop('reassessment', None)
    _project(state, doc, records)
    return _publish(paths, state, expected)


def current_coach(item):
    return (item.get('reassessment') or {}).get('coaching') or item['coaching']


def current_decision(item):
    return (item.get('human') or {}).get('decision') or item['calibration']


def pending_reassessment(item):
    human = item.get('human') or {}
    return (human.get('action') == 'correct' and current_decision(item)['verdict'] == 'valid'
            and not item.get('reassessment'))


def _locked_facts(item, event, records, times, view):
    decision = current_decision(item)
    a, c, b = (decision[k] for k in ('start', 'contact', 'end'))
    ids = [i for i in times if a <= i <= b]
    if not all(i in ids for i in (a, c, b)):
        raise ValueError('人工锚点缺少源帧')
    chosen = {ids[round((len(ids)-1)*j/8)] for j in range(9)}
    chosen.update(i for i in ids if abs(i-c) <= 3)
    proof = item['human']['evidence_frame']
    if proof in ids:
        chosen.add(proof)
    frames = sorted(chosen)
    return dict(decision, case=item['case']['case'], human_locked=True, frames=frames,
                timeline=[frame_fact(records[i], times[i]) for i in frames],
                qualified_2d_metrics=qualified_metrics(event), phase_counts=event.get('phase_counts', {}),
                camera_view=view)


def reassess(directory, revision_id, progress=lambda stage: None, transport=None):
    """Only re-evaluate edited hits. No calibration request and no writable model anchors."""
    paths = discover_session_paths(directory)
    expected = _version(paths)
    if paths['state'].exists() or paths['annotations'].exists():
        raise ValueError('请在整段核查中维护已有人工版本')
    state = snapshot(directory)
    if not state or state['revision_id'] != revision_id:
        raise ValueError('审核版本已变化，请刷新')
    edits = [r for r in state['items'] if pending_reassessment(r)]
    if not edits:
        raise ValueError('没有待重评的人工修订')
    _, doc, records, manifest, times, video = read_session(directory)
    if digest(video) != state['video_sha256'] or geometry_key(manifest) != state['geometry']:
        raise ValueError('录像或标定版本已变化')
    progress('recompute')
    _project(state, doc, records)
    events = {e['event_id']: e for e in state['events']}
    by_frame = {r['frame_id']: r for r in records}
    facts = [_locked_facts(r, events[r['event_id']], by_frame, times, camera_view(doc)) for r in edits]
    tiles = visual_evidence(video, records, times, manifest, {i for f in facts for i in f['frames']})
    for start in range(0, len(edits), BATCH_SIZE):
        batch = facts[start:start+BATCH_SIZE]
        images = [tiles[n] for n in sorted({i for f in batch for i in f['frames']})]

        def request(stage, rows):
            progress(f'{start//BATCH_SIZE+1}/{(len(edits)-1)//BATCH_SIZE+1} {stage}')
            if expected != _version(paths):
                raise ValueError('审核已变化，停止重评')
            options = {'transport': transport} if transport is not None else {}
            result, meta = ask(stage, rows, images, **options)
            state['calls'].append(dict(meta, revision=revision_id, cases=[f['case'] for f in rows]))
            return result

        coaches = request('coaching', batch)
        audits = request('audit', [dict(f, assessment=coaches[f['case']]) for f in batch])
        for item, fact in zip(edits[start:start+BATCH_SIZE], batch):
            key = fact['case']
            audit, coach = audits[key], coaches[key]
            item['reassessment'] = dict(source_revision=revision_id, at=time.time(), coaching=coach,
                                        audit=audit, frames=fact['frames'], anchors=current_decision(item))
            item['advice_active'] = (audit['calibration'] == audit['coaching'] == 'support'
                                     and fact['stroke'] not in ('Unknown', 'Unclear'))
            if item['advice_active']:
                events[item['event_id']]['astra_coaching'] = coach
    if digest(video) != state['video_sha256']:
        raise ValueError('录像在重评期间发生变化')
    return _publish(paths, state, expected)


def _ratings(state, stroke, focus):
    """One descriptive series per dimension. Never mix unreviewed drafts or assign a human score."""
    return [{'event_id': row['event_id'], 'rating': current_coach(row)['dimensions'][focus]['rating']}
            for row in state['items'] if row['advice_active'] and current_decision(row)['stroke'] == stroke
            and current_coach(row)['dimensions'][focus]['rating'] is not None]


def replay_baselines(directory, state):
    """An explicit new baseline must carry its own scores and geometry together."""
    options = {}
    if not state['geometry'].startswith('legacy-'):
        return options
    for marker in directory.parent.parent.glob('reprocess/*/comparison.json'):
        try:
            link = _load_json(marker)
            if (link['session_id'] != directory.name or link['revision_id'] != event_version(state)
                    or marker.parent.name != link['replay_id'] or marker.parent.is_symlink()):
                continue
            replay = snapshot(marker.parent)
            if (replay and replay['revision_id'] == link['replay_revision_id']
                    and replay['video_sha256'] == state['video_sha256']
                    and replay.get('inherited_from') == dict(session_id=directory.name, revision_id=event_version(state))
                    and re.fullmatch('[a-f0-9]{64}',replay['geometry'])
                    and [r.get('human') for r in replay['items']] == [r.get('human') for r in state['items']]):
                options[replay['revision_id']] = replay
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return options


def matching_drill(replay, item):
    row = next((r for r in replay['items'] if r['case']['case'] == item['case']['case']), None)
    return (row and row['advice_active'] and current_decision(row) == current_decision(item)
            and current_coach(row)['focus'] == current_coach(item)['focus'])


def train(directory, payload, session, target=None):
    import statistics
    if not session.get('player_id') or session['player_id'] == 'default':
        raise ValueError('请先绑定学员，再建立复测任务')
    paths, expected, state, item = _edit_context(directory, payload)
    coach = current_coach(item)
    if not item['advice_active'] or coach['focus'] == 'none':
        raise ValueError('本拍无可用于复测的建议')
    stroke, focus = current_decision(item)['stroke'], coach['focus']
    replay_id = ((item.get('training') or {}) if target else payload).get('baseline_replay')
    baseline = state
    if replay_id is not None:
        if not isinstance(replay_id,str):
            raise ValueError('无效的重跑版本')
        baseline = replay_baselines(directory,state).get(replay_id)
        if not baseline or not matching_drill(baseline,item):
            raise ValueError('重跑基线已变化或训练重点不一致')
        coach = current_coach(next(r for r in baseline['items'] if r['case']['case']==item['case']['case']))
    if not target:
        if item.get('training') and not payload.get('replace_plan') is True:
            raise ValueError('已有训练任务，请先确认重新建立')
        item['training'] = {'player_id': session['player_id'], 'conditions': _text(payload, 'conditions'),
                            'baseline': _ratings(baseline, stroke, focus), 'baseline_revision': event_version(state),
                            'baseline_replay': replay_id, 'baseline_geometry': baseline['geometry'],
                            'drill': coach['drill'], 'check': coach['check'], 'focus': focus, 'stroke': stroke,
                            'status': 'planned', 'results': []}
    else:
        training = item.get('training')
        if not training or training['player_id'] != session['player_id'] or target['player_id'] != session['player_id']:
            raise ValueError('请选择同一学员已登记的训练任务')
        if (session['session_id'] == target['session_id'] or training_time(target) <= training_time(session)
                or payload.get('same_conditions') is not True):
            raise ValueError('请确认相同喂球条件并选择后续场次')
        other_dir = directory.parent / target['session_id']
        other = snapshot(other_dir)
        other_paths = discover_session_paths(other_dir)
        if (not other or not baseline['geometry'] or other['geometry'] != baseline['geometry']
                or state['video_sha256'] == other['video_sha256']
                or other_paths['state'].exists() or other_paths['annotations'].exists()):
            raise ValueError('需要新的同机位录像、相同标定版本和有效的 Astra 复核')
        if 'target_revision' in payload and payload['target_revision'] != event_version(other):
            raise ValueError('复测录像已更新，请刷新后核对')
        if any(r['session_id'] == target['session_id'] and r['revision_id'] == event_version(other)
               for r in training['results']):
            raise ValueError('这段录像的当前版本已复测，请选择后续录像')
        after = _ratings(other, stroke, focus)
        if not after:
            raise ValueError('没有相同动作、相同维度的可比拍次')
        if (training.get('baseline_revision') != event_version(state)
                or _ratings(baseline, stroke, focus) != training['baseline']):
            raise ValueError('基线已变化，请重新建立任务')
        follow_up = payload.get('follow_up', 'pending')
        if follow_up not in ('pending', 'continue', 'adjust', 'complete'):
            raise ValueError('未知的下一步训练安排')
        result = {'session_id': target['session_id'], 'revision_id': event_version(other), 'follow_up': follow_up,
                  'practice_note': _text(payload, 'practice_note'), 'after': after, 'at': time.time()}
        result['target_position'] = next(i['case']['case'] for i in other['items']
                                         if i['event_id'] == after[0]['event_id'])
        if follow_up == 'adjust':
            result['adjustment'] = _text(payload, 'adjustment')
        for label, points in [('before', training['baseline']), ('after', after)]:
            result[label + '_median'] = statistics.median(p['rating'] for p in points)
        result['delta'] = result['after_median'] - result['before_median']
        training['results'] = [r for r in training['results'] if r['session_id'] != target['session_id']] + [result]
        training['status'] = 'retested'
    return _publish(paths, state, expected, events_changed=False)
