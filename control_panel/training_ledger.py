"""Durable, rebuildable publication history. Only validated heads feed student timelines."""
import json
import logging
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from astra_evidence import geometry_key
from astra_review import snapshot
from control_panel.db_common import DEFAULT_PLAYER_ID, _SESSION_ID_SAFE_PATTERN
from control_panel.training_policy import canonical_rank, eligible_for_training
from control_panel.coach_practice import PracticeBook, SCHEMA as PRACTICE_SCHEMA
from control_panel.recording_time import apply_clocks, training_time
from control_panel.effective_events import effective_review_signature, load_effective_event_revision
from manual_review_workflow import _load_json, _sha256_json

LOG = logging.getLogger(__name__)
_ID = re.compile('[a-f0-9]{32}')
_SCHEMA = """
CREATE TABLE IF NOT EXISTS training_versions (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    version_id TEXT NOT NULL, parent_id TEXT, kind TEXT NOT NULL, recorded_at REAL NOT NULL,
    source_digest TEXT NOT NULL, geometry TEXT, metadata TEXT NOT NULL,
    PRIMARY KEY(session_id,version_id)
);
CREATE TABLE IF NOT EXISTS training_swings (
    session_id TEXT NOT NULL, version_id TEXT NOT NULL, position INTEGER NOT NULL,
    event_id INTEGER, source_event_id INTEGER, stroke TEXT,
    start_frame INTEGER, contact_frame INTEGER, end_frame INTEGER,
    included INTEGER NOT NULL, status TEXT NOT NULL, signed_score REAL, detail TEXT NOT NULL,
    PRIMARY KEY(session_id,version_id,position),
    FOREIGN KEY(session_id,version_id) REFERENCES training_versions(session_id,version_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS training_heads (
    session_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, draft INTEGER NOT NULL,
    FOREIGN KEY(session_id,version_id) REFERENCES training_versions(session_id,version_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS training_version_order ON training_versions(session_id,recorded_at);
"""


def _dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _sig(path):
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_ctime_ns, st.st_size
    except FileNotFoundError:
        return None


def _geometry(manifest):
    try:
        return geometry_key(manifest)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _swings(events, items=(), annotations=()):
    by_id = {e.get('event_id'): e for e in events}
    reviews = {a.get('annotation_id'): a for a in annotations}
    for pos, item in enumerate(items or events, 1):
        if items:
            case = item['case']
            e = by_id.get(item['event_id'], {})
            source, pos = case['source_event_id'], case['case']
            human = item.get('human')
            reassessed = item.get('reassessment') or {}
            status = item['status']
            if reassessed:
                status = 'supported' if item['advice_active'] else 'uncertain'
            elif (human or {}).get('decision', {}).get('verdict') == 'valid':
                status = 'pending'
            coach = reassessed.get('coaching') or item.get('coaching') or {}
            detail = dict(human=human, audit=reassessed.get('audit') or item.get('audit'),
                          active=item['advice_active'], coaching=coach, training=item.get('training'),
                          calibration=item.get('calibration'))
        else:
            e = item
            source = e.get('source_event_id', e.get('event_id'))
            status = 'manual' if annotations else 'raw'
            detail = dict(annotation=reviews.get((e.get('review_provenance') or {}).get('annotation_id')),
                          coach=e.get('human_coach_review'), contact=e.get('human_contact_review'))
        decision = ((detail.get('human') or {}).get('decision') or {})
        score = e.get('human_practice_score') or {}
        signed = score.get('score') if annotations and score.get('status') == 'coach_confirmed' else None
        included = bool(e) and not e.get('is_shadow_swing')
        yield (pos, e.get('event_id'), source, e.get('stroke_type', decision.get('stroke')),
               *(e.get(k+'_frame', decision.get(k)) for k in ('start','contact','end')),
               int(included), status, signed, _dump(detail))


def _astra_version(state, parent, replay=False):
    calls = [{k: call.get(k) for k in ('stage','model','request_sha256','prompt_version','frames')}
             for call in state['calls']]
    kind = 'replay' if replay else 'astra'
    if not replay and parent and not parent.startswith('raw-'):
        if state.get('event_revision_id') != state['revision_id']:
            kind = 'practice'
        elif any((r.get('reassessment') or {}).get('source_revision') == parent for r in state['items']):
            kind = 'reassessment'
        else:
            kind = 'correction'
    meta = dict(calls=calls, analysis_id=state['session_id'], video_sha256=state['video_sha256'],
                frame_sha256=state['frame_sha256'], event_revision_id=state.get('event_revision_id'))
    return (state['revision_id'], parent, kind, state['updated_at'], _sha256_json(state), state['geometry'],
            _dump(meta), list(_swings(state['events'], state['items'])))


def _versions(path, doc, effective, manifest, comparisons):
    directory = path.parent
    sid = directory.name
    raw = _sha256_json(doc)
    base = 'raw-'+raw
    geometry = _geometry(manifest)
    session = manifest.get('session') or {}
    meta = dict(stream=session.get('stream_id'), config_hash=session.get('config_hash'), status=manifest.get('status'),
                processing_mode=manifest.get('capture', {}).get('processing_mode'))
    versions = [(base, None, 'raw', path.stat().st_mtime, raw, geometry, _dump(meta),
                 list(_swings(doc['events'])))]
    marker = directory / 'astra_current.json'
    if marker.is_file():
        state = snapshot(directory, doc)
        seen = set()
        while state:
            rid = state['revision_id']
            if rid in seen or state['session_id'] != sid or state['source_event_sha256'] != raw:
                raise ValueError('版本链与原始训练不符')
            seen.add(rid)
            parent = state.get('previous_revision_id')
            versions.append(_astra_version(state, parent or base))
            if not parent or not _ID.fullmatch(parent):
                break
            prev = directory/'astra_revisions'/(parent+'.json')
            if not prev.is_file():
                break
            state = _load_json(prev)
            if state['revision_id'] != parent:
                raise ValueError('版本链断开')
        for run, link in comparisons:
            if link['revision_id'] not in seen:
                continue
            try:
                result = snapshot(run)
            except (ValueError, KeyError, TypeError, OSError):
                continue
            if (result and result['revision_id'] == link['replay_revision_id']
                    and result.get('inherited_from') == dict(session_id=sid, revision_id=link['revision_id'])
                    and result['video_sha256'] == state['video_sha256']):
                versions.append(_astra_version(result, link['revision_id'], True))
    current = effective['publication_id'] if effective else base
    for p in (directory/'manual_review_revisions').glob('*.json'):
        if not _ID.fullmatch(p.stem):
            continue
        record = _load_json(p)
        docs = record['documents']
        state = docs['state']
        annotations = docs['annotations']
        if (record['publication_id'] != p.stem or state.get('publication_id') != p.stem
                or state.get('annotation_sha256') != _sha256_json(annotations)
                or state.get('source_event_sha256',raw) != raw):
            continue
        final = state.get('status') == 'finalized'
        manual = docs.get('manual_events') or {}
        events = (effective['events'] if current == p.stem else manual.get('events', []))
        versions.append((p.stem, base, 'manual' if final else 'draft', p.stat().st_mtime,
                         _sha256_json(record), geometry, _dump(dict(annotations=annotations['events'])),
                         list(_swings(events, annotations=annotations['events']))))
    if current not in {v[0] for v in versions}:
        raise ValueError('有效版本未找到')
    draft = (any(directory.glob('*_manual_review_state.json')) or any(directory.glob('*_manual_annotations.json')))
    return current, draft and (effective or {}).get('revision_source') != 'manual', versions


class TrainingLedger:
    def __init__(self, db, workspace):
        self.db = db
        self.root = Path(workspace)/'data/analysis_results'
        self.cache = {}
        self.lock = threading.RLock()
        with db._lock, closing(db._connect()) as conn, conn:
            conn.executescript(_SCHEMA + PRACTICE_SCHEMA)
            if 'adjustment' not in {r[1] for r in conn.execute('PRAGMA table_info(coach_retests)')}:
                conn.execute('ALTER TABLE coach_retests ADD COLUMN adjustment TEXT')

    def _comparisons(self):
        result = {}
        for p in (self.root/'reprocess').glob('*/comparison.json'):
            try:
                link = _load_json(p)
                if (link['replay_id'] == p.parent.name and _ID.fullmatch(link['revision_id'])
                        and _ID.fullmatch(link['replay_revision_id'])):
                    result.setdefault(link['session_id'], []).append((p.parent, link))
            except (ValueError, KeyError, TypeError, OSError):
                LOG.warning('Invalid replay index: %s', p.parent.name)
        return result

    def sync(self, sessions):
        with self.lock:
            comparisons = self._comparisons()
            for row in sessions:
                sid = row['session_id']
                if not _SESSION_ID_SAFE_PATTERN.fullmatch(sid):
                    continue
                if row.get('index_status', 'ready') != 'ready':
                    self.cache.pop(sid, None)
                    continue
                directory = self.root/'control_panel'/sid
                path = next(directory.glob('*_swing_events.json'), None)
                if path is None:
                    self._invalidate(sid)
                    continue
                try:
                    self._sync(path, comparisons.get(sid, []))
                except (ValueError, TypeError, KeyError, AttributeError, OSError, sqlite3.Error) as exc:
                    # Never display a stale head as a current result. Retry on the next read.
                    LOG.warning('Growth sync deferred: %s (%s)', sid, type(exc).__name__)
                    self._invalidate(sid)

    def _invalidate(self, sid):
        self.cache.pop(sid, None)
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute('DELETE FROM training_heads WHERE session_id=?', (sid,))

    def _sync(self, path, comparisons):
        sid = path.parent.name
        mf = next(path.parent.glob('*_evidence_manifest.json'), None)
        def signature():
            return (_sig(path), effective_review_signature(path), _sig(mf) if mf else None,
                    _sig(path.with_name(path.name.replace('_events.json','_manual_annotations.json'))),
                    tuple((run.name, link['replay_revision_id'], _sig(run/'astra_current.json'))
                          for run, link in comparisons))
        sig = signature()
        if self.cache.get(sid) == sig:
            return
        doc = _load_json(path)
        if (doc.get('session') or {}).get('session_id',sid) != sid:
            raise ValueError('会话与路径不匹配')
        manifest = _load_json(mf) if mf else {}
        if mf and manifest.get('status') not in (None,'completed','stopped','failed'):
            self._invalidate(sid)
            return
        revision = load_effective_event_revision(path)
        current, draft, versions = _versions(path, doc, revision, manifest, comparisons)
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            if signature() != sig or not conn.execute('SELECT 1 FROM sessions WHERE session_id=?',(sid,)).fetchone():
                self.cache.pop(sid, None)
                conn.execute('DELETE FROM training_heads WHERE session_id=?', (sid,))
                return
            for version in versions:
                inserted = conn.execute('INSERT INTO training_versions VALUES(?,?,?,?,?,?,?,?) '
                                        'ON CONFLICT(session_id,version_id) DO NOTHING', (sid,*version[:-1]))
                if inserted.rowcount:
                    conn.executemany('INSERT INTO training_swings VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                     [(sid,version[0],*r) for r in version[-1]])
                else:
                    old = conn.execute('SELECT source_digest FROM training_versions WHERE session_id=? AND version_id=?',
                                       (sid,version[0])).fetchone()
                    if old[0] != version[4]:
                        raise ValueError('已归档的修订内容发生变化')
            conn.execute('INSERT INTO training_heads VALUES(?,?,?) ON CONFLICT(session_id) DO UPDATE SET '
                         'version_id=excluded.version_id, draft=excluded.draft', (sid,current,int(draft)))
        self.cache[sid] = sig

    @staticmethod
    def _clip_key(row):
        # Revision-local evidence can change on publication. Group only by the
        # recording identity shared with the profile and comparison queries.
        return (row['source_sha256'] or '').strip().lower() or 'session:'+row['session_id']

    def recording_counts(self, visible):
        allowed = {s['session_id']:s['player_id'] for s in visible if eligible_for_training(s)}
        clips = {}
        with self.db._lock, closing(self.db._connect()) as conn:
            for row in conn.execute("""
                SELECT s.session_id, s.player_id, s.source_sha256 FROM sessions s
                JOIN training_heads h USING(session_id)
            """):
                if allowed.get(row['session_id']) != row['player_id']:
                    continue
                clips.setdefault(row['player_id'], set()).add(self._clip_key(row))
        return {player: len(keys) for player, keys in clips.items()}

    def timeline(self, player, visible, session_id=None):
        """Attribute through today's owner. An analysis date is not a verified capture date."""
        if not player or player == DEFAULT_PLAYER_ID:
            raise ValueError('请先给训练记录绑定具体学员')
        allowed = {s['session_id']:s for s in visible if s['player_id'] == player}
        with self.db._lock, closing(self.db._connect()) as conn:
            conn.execute('BEGIN')
            rows = [dict(r) for r in conn.execute("""
                SELECT s.session_id, s.timestamp, s.source_sha256, v.version_id, v.kind, h.draft,
                       v.geometry, v.metadata, p.display_name,
                       (SELECT count(*) FROM training_versions t WHERE t.session_id=s.session_id) AS versions
                FROM sessions s JOIN players p USING(player_id) JOIN training_heads h USING(session_id)
                JOIN training_versions v USING(session_id, version_id)
                WHERE s.player_id=? ORDER BY s.timestamp DESC,s.session_id DESC
            """, (player,)) if r['session_id'] in allowed
                    and allowed[r['session_id']].get('index_status','ready') == 'ready']
            if session_id:
                if not any(r['session_id']==session_id for r in rows):
                    raise ValueError('该场次不属于当前学员或版本待同步')
                return self._history(conn, session_id)
            for row in rows:
                row['metadata'] = json.loads(row['metadata'])
            apply_clocks(conn, rows)
            failed = [s for s in allowed.values() if s.get('training_status') == 'failed']
            rows = [row for row in rows if allowed[row['session_id']].get('training_status','eligible') == 'eligible']
            unindexed = len(allowed) - len(rows) - len(failed)
            current = {r['session_id']:r for r in rows}
            practice = PracticeBook(conn, visible, self.root/'control_panel', player)
            groups = {}
            for r in rows:
                moves = conn.execute("""SELECT * FROM training_swings
                    WHERE session_id=? AND version_id=? AND included=1 ORDER BY position""",
                    (r['session_id'],r['version_id'])).fetchall()
                r.update(count=len(moves), signed=0, reviewed=0, drills=[], retests=[], strokes={})
                for move in moves:
                    detail = json.loads(move['detail'])
                    stroke = move['stroke'] or 'Unknown'
                    r['strokes'][stroke] = r['strokes'].get(stroke,0)+1
                    r['signed'] += int(move['signed_score'] is not None)
                    r['reviewed'] += int(bool(detail.get('human')))
                    coach = detail.get('coaching') or {}
                    if r['draft'] or not detail.get('active') or coach.get('focus','none') == 'none':
                        continue
                    plan = detail.get('training') or {}
                    planned = plan.get('player_id') == player and plan.get('baseline_revision') == r['metadata'].get('event_revision_id')
                    advice = plan if planned else coach
                    r['drills'].append(dict(position=move['position'], focus=coach['focus'], drill=advice.get('drill'),
                                            planned=planned, check=advice.get('check')))
                    if planned:
                        completed = False
                        for result in plan.get('results', []):
                            target = current.get(result['session_id'])
                            if (target and target['session_id'] in practice.rows
                                    and not practice.rows[target['session_id']]['source_changed']
                                    and not practice.rows.get(r['session_id'], {}).get('source_changed')
                                    and not target['draft'] and target['kind'] != 'manual' and r['geometry']
                                    and training_time(target) > training_time(r)
                                    and target['geometry']==plan.get('baseline_geometry', r['geometry'])
                                    and result['revision_id']==target['metadata'].get('event_revision_id')
                                    and r['source_sha256'] and target['source_sha256']
                                    and r['source_sha256'] != target['source_sha256']):
                                completed = result['follow_up'] == 'complete'
                                if result.get('adjustment'):
                                    r['drills'][-1]['drill'] = result['adjustment']
                                r['retests'].append(dict(focus=coach['focus'], stroke=stroke,
                                    source='ai', position=move['position'], adjustment=result.get('adjustment'),
                                    target_position=result.get('target_position'),
                                    before=result['before_median'], after=result['after_median'],
                                    n_before=len(plan['baseline']), n_after=len(result['after']),
                                    target=target['session_id'], note=result['practice_note'], follow_up=result['follow_up']))
                        if completed:
                            r['drills'].pop()
                key = self._clip_key(r)
                groups.setdefault(key, []).append(r)
            result = []
            for group in groups.values():
                best = max(group, key=lambda r:canonical_rank(allowed[r['session_id']]))
                practice.add_to_timeline(best)
                for retest in best['retests']:
                    target = current[retest['target']]
                    retest['target_timestamp'] = training_time(target)
                    retest['target_time_basis'] = target.get('time_basis')
                item = {k:v for k,v in best.items() if k not in ('metadata','source_sha256')}
                item['runs'] = [dict(session_id=r['session_id'], timestamp=r['timestamp'], versions=r['versions'],
                                     count=r['count'], kind=r['kind']) for r in group]
                item['first_seen'] = min(r['timestamp'] for r in group)
                item['training_timestamp'] = item['recorded_at'] or item['first_seen']
                result.append(item)
            result.sort(key=lambda r:r['training_timestamp'], reverse=True)
            return dict(player_id=player, player_name=rows[0]['display_name'] if rows else '',
                        sessions=result, analyses=len(rows), failed=len(failed), unindexed=unindexed)

    @staticmethod
    def _history(conn, sid):
        rows = conn.execute("""SELECT v.*,h.version_id=v.version_id AS active FROM training_versions v
            JOIN training_heads h USING(session_id) WHERE v.session_id=? ORDER BY recorded_at DESC""",(sid,))
        versions = []
        for row in rows:
            meta = json.loads(row['metadata'])
            swings = []
            for move in conn.execute("""SELECT * FROM training_swings WHERE session_id=? AND version_id=?
                                      ORDER BY position""",(sid,row['version_id'])):
                detail = json.loads(move['detail'])
                coach = detail.get('coaching') or {}
                human = detail.get('human') or {}
                swings.append(dict(position=move['position'], frames=[move[k+'_frame'] for k in ('start','contact','end')],
                    stroke=move['stroke'], included=bool(move['included']), status=move['status'],
                    source_event_id=move['source_event_id'], signed=move['signed_score'],
                    evidence=human.get('evidence_frame'), action=human.get('action'), reason=(detail.get('audit') or {}).get('reason'),
                    ratings={k:v['rating'] for k,v in coach.get('dimensions',{}).items()} if detail.get('active') else {},
                    drill=coach.get('drill') if detail.get('active') else None))
            versions.append(dict(version_id=row['version_id'], parent_id=row['parent_id'], kind=row['kind'],
                                 recorded_at=row['recorded_at'], active=bool(row['active']), geometry=row['geometry'],
                                 analysis_id=meta.get('analysis_id',sid), swings=swings,
                                 annotations=len(meta.get('annotations',[]))))
        return dict(session_id=sid, versions=versions)
