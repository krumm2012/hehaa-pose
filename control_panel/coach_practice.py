"""Coach-signed practice is an append-only record, separate from AI publications."""
from collections import defaultdict
from contextlib import closing, ExitStack
import fcntl
import json
import re
from statistics import median
import time
import uuid

from astra_evidence import geometry_key, manifest_path
from control_panel.db_common import DEFAULT_PLAYER_ID, _SESSION_ID_SAFE_PATTERN
from control_panel.effective_events import load_effective_event_revision
from control_panel.recording_time import apply_clocks, training_time
from control_panel.training_policy import canonical_rank, eligible_for_training, training_status
from manual_review_policy import validate_review_fields
from manual_review_workflow import (_load_json, _REVIEW_LOCK, _sha256_json,
                                    discover_session_paths, VALID_STROKE_TYPES)
from practice_scoring import DIMENSIONS, POLICY_SHA256, score_review


SCHEMA = """
CREATE TABLE IF NOT EXISTS coach_plans (
    plan_id TEXT PRIMARY KEY, player_id TEXT NOT NULL, session_id TEXT NOT NULL,
    version_id TEXT NOT NULL, binding TEXT NOT NULL, event_id INTEGER NOT NULL,
    stroke TEXT NOT NULL, focus TEXT NOT NULL, baseline TEXT NOT NULL,
    conditions TEXT NOT NULL, drill TEXT NOT NULL, goal TEXT NOT NULL, created_at REAL NOT NULL,
    FOREIGN KEY(session_id, version_id) REFERENCES training_versions(session_id, version_id)
);
CREATE INDEX IF NOT EXISTS coach_plans_owner ON coach_plans(player_id,session_id);
CREATE TABLE IF NOT EXISTS coach_retests (
    plan_id TEXT NOT NULL REFERENCES coach_plans(plan_id), seq INTEGER NOT NULL,
    target TEXT, version_id TEXT, binding TEXT, ratings TEXT,
    practice_note TEXT NOT NULL, follow_up TEXT NOT NULL, created_at REAL NOT NULL, adjustment TEXT,
    PRIMARY KEY(plan_id,seq),
    FOREIGN KEY(target, version_id) REFERENCES training_versions(session_id, version_id)
);
CREATE INDEX IF NOT EXISTS coach_retests_target ON coach_retests(target);
"""
WRITES = ('signed_plan', 'signed_retest', 'signed_close')


def _text(payload, field):
    text = payload.get(field)
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        raise ValueError('请填写练习内容、复测标准、喂球条件或实际记录，单项最多 500 字')
    return text.strip()


def _points(row, stroke, focus):
    return [{'event_id': e['event_id'], 'rating': e['ratings'][focus]}
            for e in row['signed'] if e['stroke'] == stroke]


def _median(points):
    return median(p['rating'] for p in points)


def _verified_scores(conn, row, revision):
    """Require agreement of the signed annotation, delivered event and database projection."""
    events = {e['event_id']: e for e in revision['events']}
    result = []
    for move in conn.execute("""SELECT * FROM training_swings WHERE session_id=? AND version_id=?
            AND included=1 AND signed_score IS NOT NULL ORDER BY position""",
            (row['session_id'], row['version_id'])):
        event = events.get(move['event_id']) or {}
        annotation = json.loads(move['detail']).get('annotation') or {}
        score = event.get('human_practice_score') or {}
        if (move['stroke'] not in VALID_STROKE_TYPES - {'Unknown', 'Unclear'}
                or event.get('stroke_type') != move['stroke']
                or event.get('human_contact_review') != 'confirmed'
                or not annotation.get('valid_hit', True)
                or validate_review_fields(annotation) != 'confirmed'
                or score.get('status') != 'coach_confirmed' or score.get('method') != 'coach_manual'
                or score.get('policy_sha256') != POLICY_SHA256
                or move['signed_score'] != score.get('score')
                or score_review(annotation.get('practice_review') or {}) != score):
            continue
        result.append(dict(event_id=move['event_id'], position=move['position'],
                           stroke=move['stroke'], ratings=score['ratings']))
    return result


def _manual_reason(conn, root, row):
    if row['player_id'] == DEFAULT_PLAYER_ID:
        return '先在学员管理中确认录像归属。'
    if row['draft'] or row['kind'] != 'manual':
        return '先完成整段核查并签署五维评分。'
    if not re.fullmatch('[0-9a-f]{64}', row['source_sha256'] or ''):
        return '缺少原片摘要，无法排除同一录像重跑。'
    if not row['geometry']:
        return '未记录可比较的机位标定，请绑定机位后重新分析。'
    directory = root / row['session_id']
    try:
        manifest = _load_json(manifest_path(directory))
        session = manifest['session']
        sources = [a['sha256'] for a in manifest.get('artifacts', []) if a.get('role') == 'source_video']
        if (session.get('session_id') != row['session_id'] or geometry_key(manifest) != row['geometry']
                or (sources and sources != [row['source_sha256']])):
            return '原片或标定记录有变化，请核对录像版本。'
        rev = load_effective_event_revision(discover_session_paths(directory)['events'])
        if not rev or rev['revision_source'] != 'manual' or rev['publication_id'] != row['version_id']:
            return '签署版本正在更新，请刷新。'
        row['signed'] = _verified_scores(conn, row, rev)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return '无法验证本场证据，请核对原片和签署版本。'
    if not row['signed']:
        return '暂无动作明确、已确认触球并签署完整五维评分的拍次。'
    return ''


def _binding(row):
    # The browser can only echo an opaque identity. It never supplies scores.
    return _sha256_json([row['player_id'], row['session_id'], row['version_id'], row['source_sha256'],
                         row['geometry'], training_time(row), row['signed'], POLICY_SHA256])


class PracticeBook:
    """One ownership and publication snapshot for writes, coach tasks and the growth page."""

    def __init__(self, conn, visible, root, player=None):
        self.conn = conn
        self.rows = {}
        self.plans = defaultdict(list)
        known = {s['session_id']: s for s in visible if (not player or s['player_id'] == player)
                 and eligible_for_training(s)
                 and _SESSION_ID_SAFE_PATTERN.fullmatch(s['session_id'])}
        grouped = defaultdict(list)
        for item in conn.execute("""SELECT s.session_id,s.timestamp,s.player_id,s.source_sha256,
                h.version_id,h.draft,v.kind,v.geometry,v.metadata,v.source_digest FROM sessions s
                JOIN training_heads h USING(session_id)
                JOIN training_versions v USING(session_id,version_id)"""):
            row = dict(item)
            sid = row['session_id']
            entry = known.get(sid)
            if not entry or entry['player_id'] != row['player_id']:
                continue
            row.update(signed=[], metadata=json.loads(row['metadata']))
            grouped[(row['player_id'], row['source_sha256'] or 'id:'+sid)].append(row)
        for group in grouped.values():
            winner = max(group, key=lambda r: canonical_rank(known[r['session_id']]))
            self.rows[winner['session_id']] = winner
        apply_clocks(conn, self.rows.values())
        for sid, row in self.rows.items():
            row['reason'] = _manual_reason(conn, root, row)
            row['source_changed'] = row['source_sha256'] != known[sid].get('source_sha256')
            if row['source_changed']:
                row['reason'] = '原片摘要有变化，请刷新后再核对。'
                row['signed'] = []
            if not row['reason']:
                row['binding'] = _binding(row)
        latest = set()
        for p in conn.execute('SELECT * FROM coach_plans ORDER BY created_at DESC, rowid DESC'):
            base = self.rows.get(p['session_id'])
            if base and p['player_id'] == base['player_id']:
                key = p['session_id'], p['stroke'], p['focus']
                plan = self._plan(base, dict(p))
                if plan.pop('_can_restart', False) and key not in latest and base.get('binding'):
                    restart = self._restart_hit(root, base, plan)
                    if restart:
                        plan['restart'] = restart
                latest.add(key)
                self.plans[p['session_id']].append(plan)

    def _restart_hit(self, root, base, plan):
        """Offer text only when the old signed binding and the original event still match."""
        sid, old = base['session_id'], plan['version_id']
        if old == base['version_id'] or not re.fullmatch('[0-9a-f]{32}', old):
            return None
        version = self.conn.execute("""SELECT source_digest FROM training_versions
             WHERE session_id=? AND version_id=? AND kind='manual'""", (sid,old)).fetchone()
        try:
            archive = _load_json(root/sid/'manual_review_revisions'/(old+'.json'))
            if not version or _sha256_json(archive) != version['source_digest']:
                return None
            # Reconstruct the original binding against today's owner, media, camera,
            # clock and scoring policy. Any difference other than the new publication stops reuse.
            previous = dict(base, version_id=old)
            previous['signed'] = _verified_scores(self.conn, previous, archive['documents']['manual_events'])
            if _binding(previous) != plan['binding']:
                return None
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            return None
        row = self.conn.execute("""SELECT b.event_id, b.position FROM training_swings a JOIN training_swings b
            ON a.session_id=b.session_id AND a.source_event_id=b.source_event_id AND a.stroke=b.stroke
            WHERE a.session_id=? AND a.version_id=? AND a.event_id=? AND b.version_id=?""",
            (sid, old, plan['event_id'], base['version_id'])).fetchone()
        if row and any(s['event_id'] == row['event_id'] and s['stroke'] == plan['stroke'] for s in base['signed']):
            return dict(row)
        return None

    def _plan(self, base, plan):
        plan['baseline'] = json.loads(plan['baseline'])
        plan['before'] = _median(plan['baseline'])
        plan['stale'] = plan['binding'] != base.get('binding')
        plan.update(results=[], seq=0, status='planned', original_drill=plan['drill'])
        last_action = None
        for r in self.conn.execute('SELECT * FROM coach_retests WHERE plan_id=? ORDER BY seq', (plan['plan_id'],)):
            plan['seq'] = r['seq']
            last_action = r['follow_up']
            if not r['target']:
                plan.update(status='closed', close_note=r['practice_note'])
                continue
            target = self.rows.get(r['target'])
            if (plan['stale'] or not target or r['binding'] != target.get('binding')
                    or self._reason(base, target, plan)):
                plan['results'].append(dict(stale=True, at=r['created_at']))
                continue
            after = json.loads(r['ratings'])
            first = next(h for h in target['signed'] if h['stroke'] == plan['stroke'])
            plan['results'].append(dict(stale=False, at=r['created_at'], target=r['target'],
                                        adjustment=r['adjustment'], target_position=first['position'],
                                        after=_median(after), n_after=len(after),
                                        practice_note=r['practice_note'], follow_up=r['follow_up']))
            if r['follow_up'] == 'adjust' and r['adjustment']:
                plan['drill'] = r['adjustment']
            plan['status'] = r['follow_up']
        if plan['stale']:
            plan['status'] = 'stale'
            plan['_can_restart'] = last_action not in ('closed','complete')
        return plan

    @staticmethod
    def _reason(base, target, plan):
        if target['player_id'] != base['player_id']:
            return '学员不同'
        if base['source_sha256'] == target['source_sha256']:
            return '同一原片不能复测'
        if training_time(target) <= training_time(base):
            return '请选择基线之后的录像'
        if target['reason']:
            return target['reason']
        if base['geometry'] != target['geometry']:
            return '机位或标定版本不同'
        if not _points(target, plan['stroke'], plan['focus']):
            return '没有相同动作的签署评分'
        return ''

    def candidates(self, base, plan):
        used = {r['target'] for r in plan['results'] if not r['stale']}
        last = max([training_time(self.rows[sid]) for sid in used] + [training_time(base)])
        for target in sorted(self.rows.values(), key=training_time, reverse=True):
            if (base['player_id'] != target['player_id'] or target['session_id'] in used
                    or training_time(target) <= last):
                continue
            reason = self._reason(base, target, plan)
            result = dict(session_id=target['session_id'], reason=reason)
            if not reason:
                pts = _points(target, plan['stroke'], plan['focus'])
                result.update(binding=target['binding'], count=len(pts), median=_median(pts))
            yield result

    def view(self, sid):
        row = self.rows.get(sid)
        if not row:
            return dict(reason='请使用学员成长中当前采用的有效录像。', signed=[], plans=[])
        plans = []
        for plan in self.plans[sid]:
            targets = [] if plan['status'] in ('closed', 'complete', 'stale') else list(self.candidates(row, plan))
            plans.append(dict(plan, targets=targets))
        return dict(reason=row['reason'], binding=row.get('binding'), signed=row['signed'], plans=plans,
                    legacy=bool((row['geometry'] or '').startswith('legacy-')))

    def write(self, payload):
        sid = payload['session_id']
        base = self.rows.get(sid)
        if not base or base['reason'] or base['binding'] != payload.get('binding'):
            raise ValueError('签署版本、学员或基线已变化，请刷新后重试')
        action = payload['operation']
        if action == 'signed_plan':
            event_id, focus = payload.get('event_id'), payload.get('focus')
            hit = next((p for p in base['signed'] if p['event_id'] == event_id), None)
            if type(event_id) is not int or not hit or focus not in DIMENSIONS:
                raise ValueError('请选择已签署拍次和训练维度')
            stroke = hit['stroke']
            if any(p['stroke'] == stroke and p['focus'] == focus and p['status'] not in ('closed','complete','stale')
                   for p in self.plans[sid]):
                raise ValueError('本场同一动作和维度已有练习，请继续现有任务')
            self.conn.execute("""INSERT INTO coach_plans
                (plan_id,player_id,session_id,version_id,binding,event_id,stroke,focus,baseline,conditions,drill,goal,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, base['player_id'], sid, base['version_id'], base['binding'], event_id,
                 stroke, focus, json.dumps(_points(base, stroke, focus)), _text(payload, 'conditions'),
                 _text(payload, 'drill'), _text(payload, 'goal'), time.time()))
            return
        plan = next((p for p in self.plans[sid] if p['plan_id'] == payload.get('plan_id')), None)
        if (not plan or plan['status'] in ('closed','complete')
                or (plan['stale'] and not (action == 'signed_close' and plan.get('restart')))
                or type(payload.get('seq')) is not int or payload['seq'] != plan['seq']):
            raise ValueError('任务已结束或有新记录，请刷新后核对')
        note = _text(payload, 'practice_note')
        target_id = version = binding = ratings = adjustment = None
        follow_up = 'closed'
        if action == 'signed_retest':
            follow_up = payload.get('follow_up')
            if follow_up not in ('pending','continue','adjust','complete') or payload.get('same_conditions') is not True:
                raise ValueError('请确认相同喂球条件并指定下一步安排')
            if follow_up == 'adjust':
                adjustment = _text(payload, 'adjustment')
            target_id = payload.get('target')
            candidate = next((r for r in self.candidates(base, plan) if r['session_id'] == target_id), None)
            if not candidate or candidate['reason'] or candidate['binding'] != payload.get('target_binding'):
                raise ValueError('复测录像或签署版本已变化，请重新选择同条件的后续录像')
            target = self.rows[target_id]
            version, binding = target['version_id'], target['binding']
            ratings = json.dumps(_points(target, plan['stroke'], plan['focus']))
        elif action != 'signed_close':
            raise ValueError('未知训练操作')
        self.conn.execute("""INSERT INTO coach_retests
            (plan_id,seq,target,version_id,binding,ratings,practice_note,follow_up,created_at,adjustment)
            VALUES(?,?,?,?,?,?,?,?,?,?)""", (plan['plan_id'], plan['seq']+1, target_id, version, binding,
                                          ratings, note, follow_up, time.time(), adjustment))

    def add_to_timeline(self, row):
        for plan in self.plans[row['session_id']]:
            if plan['stale']:
                continue
            hit = next(h for h in self.rows[row['session_id']]['signed'] if h['event_id'] == plan['event_id'])
            if plan['status'] not in ('closed', 'complete'):
                row['drills'].append(dict(position=hit['position'], focus=plan['focus'], drill=plan['drill'],
                                          check=plan['goal'], planned=True, source='manual'))
            for result in plan['results']:
                if not result['stale']:
                    row['retests'].append(dict(source='manual', focus=plan['focus'], stroke=plan['stroke'],
                        plan_id=plan['plan_id'], binding=plan['binding'],
                        before=plan['before'], after=result['after'], n_before=len(plan['baseline']),
                        n_after=result['n_after'], target=result['target'], note=result['practice_note'],
                        follow_up=result['follow_up'], adjustment=result['adjustment'],
                        target_position=result['target_position'], position=hit['position']))


def save_practice(store, payload):
    """Use the publication lock order used by duplicate cleanup, then check both heads under SQLite."""
    root = store.ledger.root / 'control_panel'
    ids = [payload.get('session_id')]
    if payload.get('operation') == 'signed_retest':
        ids.append(payload.get('target'))
    if any(not isinstance(s, str) or not _SESSION_ID_SAFE_PATTERN.fullmatch(s) for s in ids):
        raise ValueError('无效的训练场次')
    with store._state_lock, _REVIEW_LOCK, store.ledger.lock, ExitStack() as stack:
        for sid in sorted(set(ids)):
            directory = root / sid
            if directory.is_symlink() or not directory.is_dir() or training_status(directory) != 'eligible':
                raise ValueError('场次不可用或分析未完成')
            lock = stack.enter_context((directory/'.manual_review.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        visible = store.list_sessions()
        with store.db._lock, closing(store.db._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            hidden = store.history.hidden_session_ids()
            visible = [s for s in visible if s['session_id'] not in hidden]
            for sid in ids:
                row = next((s for s in visible if s['session_id'] == sid), None)
                if not row:
                    raise ValueError('未找到当前学员的有效训练记录')
                source = conn.execute('SELECT source_path FROM sessions WHERE session_id=?', (sid,)).fetchone()
                if source and source[0] and store._file_sha256(source[0]) not in (None, row['source_sha256']):
                    raise ValueError('原片已变化，请重新分析')
            PracticeBook(conn, visible, root).write(payload)


def _ai_rows(root, row):
    """Read only the selected immutable publication, never the archived copy of another run."""
    if (row['kind'] in ('raw', 'manual') or row['draft'] or row['source_changed']
            or not re.fullmatch('[0-9a-f]{32}', row['version_id'])):
        return []
    path = root / row['session_id']
    try:
        revision = load_effective_event_revision(discover_session_paths(path)['events'])
        if not revision or revision['publication_id'] != row['version_id']:
            return []
        return _load_json(path/'astra_revisions'/(row['version_id']+'.json'))['items']
    except (KeyError, ValueError, OSError, TypeError):
        return []


def _ai_targets(book, base, task, ai):
    from astra_review import _ratings
    for other in sorted(book.rows.values(), key=training_time, reverse=True):
        sid = other['session_id']
        if (other['player_id'] != base['player_id'] or training_time(other) <= training_time(base)
                or other['source_sha256'] == base['source_sha256']):
            continue
        result = dict(session_id=sid, reason='')
        if other['source_changed'] or base['source_changed']:
            result['reason'] = '原片已变化，请重新分析'
        elif not other['source_sha256'] or not base['source_sha256']:
            result['reason'] = '原片摘要不完整'
        elif other['geometry'] != task.get('baseline_geometry', base['geometry']):
            result['reason'] = '机位或标定版本不同'
        elif other['draft'] or other['kind'] == 'manual':
            result['reason'] = '整段审核与 AI 暂评分别比较'
        elif not ai[sid]:
            result['reason'] = '待完成 AI 复核'
        else:
            points = _ratings({'items': ai[sid]}, task['stroke'], task['focus'])
            if not points:
                result['reason'] = '没有同动作、同维度的可评拍次'
            else:
                result.update(count=len(points), median=_median(points),
                              revision_id=other['metadata'].get('event_revision_id') or other['version_id'])
        yield result


def _ai_options(book, base, task, ai):
    """Only the next unused recording after the last valid result can advance a task."""
    targets = list(_ai_targets(book, base, task, ai))
    active = {t['session_id']:t['revision_id'] for t in targets if not t['reason']}
    used = [r for r in task['results'] if active.get(r['session_id']) == r['revision_id']]
    last = max((training_time(book.rows[r['session_id']]) for r in used), default=training_time(base))
    done = bool(used and used[-1]['follow_up'] == 'complete')
    return ([] if done else [t for t in targets if training_time(book.rows[t['session_id']]) > last]), used


def _previous_drills(directory, base):
    """Only reuse exercise wording for the same original event. Scores stay separate."""
    from astra_review import event_version, snapshot
    if base['kind'] != 'manual' or base['reason']:
        return {}
    try:
        state = snapshot(directory)
    except (OSError, ValueError, TypeError, KeyError):
        return {}
    if not state or state['video_sha256'] != base['source_sha256'] or state['geometry'] != base['geometry']:
        return {}
    previous = {}
    for item in state['items']:
        task = item.get('training')
        source = item['case'].get('source_event_id')
        if (not task or type(source) is not int or not item.get('advice_active')
                or task.get('player_id') != base['player_id'] or task.get('baseline_replay')
                or task.get('baseline_revision') != event_version(state)
                or task.get('baseline_geometry') != base['geometry']
                or task.get('focus') not in DIMENSIONS):
            continue
        previous[str(source)] = {k:task[k] for k in ('drill', 'check', 'conditions', 'focus', 'stroke')}
    return previous


def _impact(book, ai, sid):
    """Count current outgoing plans and incoming comparisons, without disclosing other students."""
    result = dict(ai_plans=0, signed_plans=0, comparisons=0)
    for key, base in book.rows.items():
        for plan in book.plans[key]:
            if not plan['stale']:
                result['signed_plans'] += int(key == sid)
                result['comparisons'] += sum(not r['stale'] and r['target'] == sid for r in plan['results'])
        for item in ai[key]:
            task = item.get('training')
            if (not item.get('advice_active') or not task or task.get('player_id') != base['player_id']
                    or task.get('baseline_revision') != base['metadata'].get('event_revision_id')):
                continue
            result['ai_plans'] += int(key == sid)
            if any(r['session_id'] == sid for r in task['results']):
                _, used = _ai_options(book, base, task, ai)
                result['comparisons'] += sum(r['session_id'] == sid for r in used)
    return result


def _signing_tasks(conn, base):
    """A partially signed recording can still need contact review on *other* swings."""
    contacts = grades = signed = 0
    for move in conn.execute("""SELECT stroke,signed_score,detail FROM training_swings
            WHERE session_id=? AND version_id=? AND included=1""", (base['session_id'],base['version_id'])):
        detail = json.loads(move['detail'])
        contact = detail.get('contact') or 'unreviewed'
        if move['signed_score'] is not None:
            signed += 1
        elif contact == 'unreviewed':
            contacts += 1
        elif (contact == 'confirmed' and move['stroke'] in VALID_STROKE_TYPES - {'Unknown','Unclear'}
                and (detail.get('coach') or {}).get('verdict') != 'insufficient'):
            grades += 1
    if contacts or grades:
        reason = '先从连续帧确认触球。看不清时可保留存疑。' if contacts else '已确认触球，证据充分时再签分。'
        if not base['source_sha256'] or not base['geometry'] or base['source_changed']:
            reason += base['reason']
        return dict(contacts=contacts, grades=grades, reason=reason)
    if signed and not base['signed']:
        return dict(contacts=0, grades=0, reason=base['reason'])
    return None


def coach_tasks(book, ai, jobs):
    from astra_review import pending_reassessment
    tasks = []
    for sid, base in book.rows.items():
        def add(kind, positions=(), **info):
            tasks.append(dict(kind=kind, session_id=sid, player_id=base['player_id'],
                              timestamp=training_time(base), positions=positions, **info))

        job = jobs.get(sid, {})
        if job.get('status') in ('failed','interrupted') and (
                base['draft'] or job.get('revision') != (None if base['kind'] == 'raw' else base['version_id'])):
            job = {}
        if job.get('status') in ('interrupted','failed','queued','running'):
            add('job', job=job['status'])
        if base['draft']:
            add('editor')
            continue
        if base['kind'] == 'manual':
            remaining = _signing_tasks(book.conn, base)
            if remaining:
                add('signed_missing', **remaining)
            for plan in book.plans[sid]:
                if plan.get('restart'):
                    add('rebuild', [plan['restart']['position']], source='manual',
                        reason='签分版本已变化，可核对原练习文字后确认新基线，或停止跟踪。')
                if plan['status'] in ('complete','closed','stale'):
                    continue
                hit = next(h for h in base['signed'] if h['event_id'] == plan['event_id'])
                add('practice', [hit['position']], source='manual', stroke=plan['stroke'], focus=plan['focus'],
                    drill=plan['drill'], ready=sum(not t['reason'] for t in book.candidates(base, plan)))
            continue
        if base['kind'] == 'raw':
            if not job or job.get('status') == 'completed':
                add('raw')
            continue
        groups = defaultdict(list)
        for item in ai[sid]:
            position = item['case']['case']
            if pending_reassessment(item):
                groups['pending'].append(position)
            elif item.get('reassessment') and not item.get('advice_active'):
                groups['conflict'].append(position)
            elif item['priority'] in ('required','recommended','sample'):
                groups[item['priority']].append(position)
            task = item.get('training')
            if not task or not item['advice_active'] or task['player_id'] != base['player_id']:
                continue
            if task['baseline_revision'] != base['metadata'].get('event_revision_id'):
                groups['rebuild'].append(position)
                continue
            targets, used = _ai_options(book, base, task, ai)
            if used and used[-1]['follow_up'] == 'complete':
                continue
            drill = next((r['adjustment'] for r in reversed(used) if r.get('adjustment')), task['drill'])
            add('practice', [position], source='ai', stroke=task['stroke'], focus=task['focus'],
                drill=drill, ready=sum(not t['reason'] for t in targets))
        for kind, positions in groups.items():
            add(kind, positions)
    return dict(tasks=tasks, recordings=len(book.rows))


def _compare_clips(book, ai, root, sid, request):
    """Resolve only the two eligible series, including past comparisons still in force."""
    from astra_review import _ratings, current_decision, replay_baselines, snapshot
    unavailable = '对比录像或练习版本已变化，请刷新后重新选择'
    base = book.rows.get(sid)
    target_id = request.get('target')
    target = book.rows.get(target_id) if isinstance(target_id, str) else None
    if (not base or not target or base['source_changed'] or target['source_changed']
            or base['player_id'] != target['player_id'] or base['draft'] or target['draft']):
        raise ValueError(unavailable)
    manual = base['kind'] == 'manual'
    if manual:
        plan = next((p for p in book.plans[sid] if p['plan_id'] == request.get('plan_id')), None)
        if (not plan or plan['stale'] or plan['binding'] != request.get('binding')
                or book._reason(base, target, plan)):
            raise ValueError(unavailable)
        previous = any(not r['stale'] and r['target'] == target_id for r in plan['results'])
        if not previous and (plan['status'] in ('closed', 'complete')
                or not any(c['session_id'] == target_id and c.get('binding') == request.get('target_binding')
                           for c in book.candidates(base, plan))):
            raise ValueError(unavailable)

        def series(row):
            grades = {p['event_id']:p['ratings'][plan['focus']] for p in row['signed']
                      if p['stroke'] == plan['stroke']}
            return [dict(position=m['position'], rating=grades[m['event_id']], start=m['start_frame'],
                         contact=m['contact_frame'], end=m['end_frame'])
                    for m in book.conn.execute('''SELECT * FROM training_swings WHERE session_id=? AND version_id=?
                            ORDER BY position''', (row['session_id'],row['version_id'])) if m['event_id'] in grades]
        before, after = series(base), series(target)
    else:
        item = next((i for i in ai[sid] if i['case']['case'] == request.get('case')), None)
        plan = item and item.get('training')
        if (not plan or not item['advice_active'] or plan['player_id'] != base['player_id']
                or request.get('revision_id') != base['version_id']
                or plan['baseline_revision'] != base['metadata'].get('event_revision_id')):
            raise ValueError(unavailable)
        options, used = _ai_options(book, base, plan, ai)
        if not (any(r['session_id'] == target_id for r in used) or
                any(t['session_id'] == target_id and not t['reason'] and t['revision_id'] == request.get('target_revision')
                    for t in options)):
            raise ValueError(unavailable)
        original = ai[sid]
        if plan.get('baseline_replay'):
            replay = replay_baselines(root/sid, snapshot(root/sid)).get(plan['baseline_replay'])
            if not replay:
                raise ValueError(unavailable)
            original = replay['items']

        def series(items):
            scores = _ratings({'items':items}, plan['stroke'], plan['focus'])
            values = {p['event_id']:p['rating'] for p in scores}
            return [dict(position=i['case']['case'], rating=values[i['event_id']],
                         **{k:current_decision(i)[k] for k in ('start','contact','end')})
                    for i in items if i['event_id'] in values]
        if _ratings({'items':original}, plan['stroke'], plan['focus']) != plan['baseline']:
            raise ValueError(unavailable)
        before, after = series(original), series(ai[target_id])
    if not before or not after:
        raise ValueError(unavailable)
    return dict(before=before, after=after, focus=plan['focus'], stroke=plan['stroke'],
                source='manual' if manual else 'ai', conditions=plan['conditions'])


def practice_read(store, jobs, sid=None, *, comparison=None):
    visible = store.list_sessions()
    player = None
    if sid:
        player = next((s['player_id'] for s in visible if s['session_id'] == sid), None)
        if not player:
            raise ValueError('该场次不可用')
    root = store.ledger.root/'control_panel'
    with store.db._lock, closing(store.db._connect()) as conn:
        conn.execute('BEGIN')
        book = PracticeBook(conn, visible, root, player)
        ai = {k:_ai_rows(root, r) for k, r in book.rows.items()}
        if not sid:
            return coach_tasks(book, ai, jobs)
        if comparison is not None:
            return _compare_clips(book, ai, root, sid, comparison)
        view = book.view(sid)
        view['impact'] = _impact(book, ai, sid)
        view['canonical'] = sid in book.rows and not book.rows[sid]['source_changed']
        if sid in book.rows:
            view['previous_drills'] = _previous_drills(root/sid, book.rows[sid])
            view['ai_targets'] = {str(i['case']['case']):_ai_options(book, book.rows[sid], i['training'], ai)[0]
                                  for i in ai[sid] if (i.get('training') or {}).get('player_id') == player}
        return view
