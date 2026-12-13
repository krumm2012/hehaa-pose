"""Read-only, per-stroke agreement with final human references. No claim of independent accuracy."""
from collections import Counter, defaultdict
from contextlib import closing
import json

from astra_evidence import reported_timeline
from control_panel.coach_practice import PracticeBook
from control_panel.effective_events import load_effective_event_revision
from manual_review_workflow import _load_json, _sha256_json, discover_session_paths
from swing_evaluation import _annotation_id, _is_valid_manual_event, _norm_label, evaluate_swing_events

STROKES = ('Forehand', 'Backhand', 'Two-Handed Backhand', 'Serve', 'Volley', 'Unclear')


def _stroke(name):
    name = _norm_label(name)
    return name if name in STROKES else 'Unclear'


def _method(annotations):
    source = annotations.get('source') or {}
    kind = source.get('reference_method')
    if kind == 'automated_contract_fixture':
        return None
    if (kind == 'model_assisted_review' or source.get('model_predictions_visible') is True
            or any(a.get('annotation_origin') in ('auto_calibration', 'model_prefill', 'model_assisted_review')
                   for a in annotations['events'])):
        return 'assisted'
    if kind == 'independent_annotation' and source.get('model_predictions_visible') is False:
        return 'declared_blind'
    return 'unspecified'


def reference_rows(raw, annotations, times, *, archived=None):
    """Use the same ordered match as the signed report, without counting a relabel as a miss."""
    report = evaluate_swing_events(raw, annotations)
    if report.get('schema_version') != 'swing_evaluation_v2' or not report['summary']['metrics_finalized']:
        raise ValueError('只统计完成整段核查的标注')
    if archived is not None and any(archived.get(key) != report[key]
                                    for key in ('schema_version', 'summary', 'events', 'review')):
        raise ValueError('无法复现原先保存的动作配对和差异')
    counts = defaultdict(Counter)
    valid = [a for a in annotations['events'] if _is_valid_manual_event(a)]
    missed = set(report['review']['unmatched_annotation_ids'])
    extra = set(report['review']['unmatched_model_event_ids'])
    for i, annotation in enumerate(valid):
        row = counts[_stroke(annotation.get('actual_stroke_type'))]
        row['reference'] += 1
        row['missed'] += int(_annotation_id(annotation, i) in missed)
        row['uncertain'] += int(annotation.get('contact_review') == 'uncertain')
        row['confirmed'] += int(annotation.get('contact_review') == 'confirmed')
        row['unreviewed'] += int(annotation.get('contact_review') not in ('uncertain','confirmed'))
    for event in raw['events']:
        row = counts[_stroke(event.get('stroke_type'))]
        row['predicted'] += 1
        row['extra'] += int(event['event_id'] in extra)
    for match in report['events']:
        row = counts[_stroke(match['actual_stroke_type'])]
        row['different'] += int(match.get('stroke_type_correct') is False)
        row['unresolved'] += int(match.get('stroke_type_correct') is None)
        if match['contact_review'] != 'confirmed':
            continue
        a, b = match['model_contact_frame'], match['manual_contact_frame']
        if type(a) is not int or type(b) is not int or a not in times or b not in times:
            continue
        row['timed'] += 1
        row['error_ms'] += abs(times[a] - times[b]) * 1000
    return counts, len(annotations['events']) - len(valid)


def _summarize(groups):
    answer = []
    for (legacy, method), group in sorted(groups.items()):
        rows = []
        for stroke in STROKES:
            data = group['rows'][stroke]
            row = {key:data[key] for key in ('predicted','reference','missed','extra','different','unresolved',
                                             'uncertain','unreviewed','confirmed','timed')}
            row['mean_error_ms'] = round(data['error_ms']/data['timed'], 2) if data['timed'] else None
            rows.append(dict(row, stroke=stroke))
        answer.append(dict(method=method, legacy=legacy, unidentified=group['unidentified'],
                           recordings=group['recordings'], excluded=group['excluded'], rows=rows))
    return answer


def _source_review(root, row):
    sid, vid = row['session_id'], row['version_id']
    directory = root/sid
    paths = discover_session_paths(directory)
    revision = load_effective_event_revision(paths['events'])
    if (not revision or revision['revision_source'] != 'manual' or revision['publication_id'] != vid
            or directory.is_symlink()):
        raise ValueError('人工版已更新')
    record = _load_json(directory/'manual_review_revisions'/(vid+'.json'))
    if _sha256_json(record) != row['source_digest']:
        raise ValueError('核查记录与登记版本不一致')
    docs = record['documents']
    raw = _load_json(paths['events'])
    state = docs['state']
    if state.get('source_event_sha256') is not None and state['source_event_sha256'] != _sha256_json(raw):
        raise ValueError('原始事件有变化')
    if not (row['source_sha256'] and state.get('source_event_sha256') and state.get('source_frames_sha256')):
        # The legacy resolver checks the paths, publication order and model anchors.
        # Require identical archived matches as well. Never infer a clock or distinct source.
        return raw, docs['annotations'], {}, state.get('evaluation') or {}
    try:
        with paths['frames'].open(encoding='utf-8') as handle:
            times = reported_timeline((json.loads(line) for line in handle if line.strip()), sid)
    except (ValueError, TypeError, OSError, AttributeError, KeyError):
        times = {}
    return raw, docs['annotations'], times, None


def reference_coverage(store, player=None):
    if player is not None and (not isinstance(player, str) or not player):
        raise ValueError('请选择学员')
    root = store.ledger.root/'control_panel'
    visible = store.list_sessions()
    with store.db._lock, closing(store.db._connect()) as conn:
        conn.execute('BEGIN')
        rows = list(PracticeBook(conn, visible, root).rows.values())
    # A byte-identical recording assigned to multiple students is not an independent sample.
    owners = Counter(r['source_sha256'] for r in rows if r['source_sha256'])
    groups = defaultdict(lambda:dict(recordings=0, unidentified=0, excluded=0, rows=defaultdict(Counter)))
    pending = total = 0
    skipped = Counter()
    for row in rows:
        if player is not None and row['player_id'] != player:
            continue
        total += 1
        if row['draft'] or row['kind'] != 'manual':
            pending += 1
            continue
        if row['source_changed'] or (row['source_sha256'] and owners[row['source_sha256']] != 1):
            skipped['identity'] += 1
            continue
        try:
            raw, annotations, times, archived = _source_review(root, row)
            method = _method(annotations)
            if not method:
                skipped['fixture'] += 1
                continue
            detail, excluded = reference_rows(raw, annotations, times, archived=archived)
        except (ValueError, KeyError, AttributeError, TypeError, OSError):
            skipped['unverified'] += 1
            continue
        group = groups[archived is not None, method]
        group['recordings'] += 1
        group['unidentified'] += int(not row['source_sha256'])
        group['excluded'] += excluded
        for key, values in detail.items():
            group['rows'][key].update(values)
    return dict(total=total, pending=pending, skipped=sum(skipped.values()), skip_reasons=dict(skipped),
                groups=_summarize(groups),
                independence_verified=False, accuracy_validated=False)
