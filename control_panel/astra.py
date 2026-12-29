"""Bounded, opt-in Astra workers for completed local uploads."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import threading
from urllib.parse import quote

from astra_evidence import manifest_path, read_session
from astra_review import (_ratings, camera_view, current_coach, event_version, feedback, matching_drill,
                          pending_reassessment, reassess, replay_baselines, run_review, snapshot, train)
from astra_transport import configured
from manual_review_workflow import _load_json, discover_session_paths, review_edit_version
from control_panel.effective_events import load_effective_event_revision
from control_panel.recording_time import training_time
from control_panel.training_policy import eligible_for_training
from control_panel.coach_practice import WRITES, practice_read, save_practice
from control_panel.review_progress import ReviewProgress, ResumableTransport
from control_panel.review_media import media_options, read_playback
from analysis_metric_delivery import event_analysis_metrics


def _event_summary(event):
    row = {k: event.get(k) for k in ('event_id', 'source_event_id', 'start_frame', 'contact_frame', 'end_frame',
                                     'stroke_type', 'phase_counts', 'contact_status', 'human_contact_review',
                                     'human_practice_score', 'human_coach_review')}
    timing = event.get('phase_timing') or {}
    row['seconds'] = timing.get('duration_seconds') if timing.get('basis') == 'media_pts' else None
    row['measurements'] = [{k: m.get(k) for k in ('key', 'label', 'value', 'unit', 'method_label', 'sample_count')}
                           for m in event_analysis_metrics(event) if m.get('coach_eligible') is True
                           and m.get('display_eligible') is not False and m.get('source_frames')]
    return row


class ReviewCenter:
    def __init__(self, controller):
        self.controller = controller
        self.root = (controller.workspace / 'data/analysis_results/control_panel').resolve()
        store = getattr(controller, '_session_store', None)
        self.progress = ReviewProgress(store.db) if store else None
        self.jobs = self.progress.recover() if self.progress else {}
        self._media = OrderedDict()
        self._media_lock = threading.Lock()
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='astra')

    def _directory(self, sid):
        if not isinstance(sid, str) or not sid or '/' in sid or sid.startswith('.'):
            raise ValueError('无效会话')
        path = (self.root / sid).resolve()
        if (path.parent != self.root or path.name != sid or not path.is_dir()
                or sid in self.controller.training_history.hidden_session_ids()):
            raise ValueError('此训练记录不可用')
        return path

    def _set(self, sid, status, stage):
        with self.lock:
            old = self.jobs.get(sid, {})
            revision = old.get('revision')
            checkpoint = old.get('stage', '检查录像') if status == 'failed' else stage
            try:
                saved = self.progress.update(sid, revision, status, checkpoint) if self.progress else 0
            except (sqlite3.Error, OSError) as exc:
                if status == 'running':
                    raise RuntimeError('无法保存复核进度，已停止发送。请检查本机存储。') from exc
                # A storage failure must never leave a completed worker marked as running.
                saved = old.get('saved', 0)
                stage += '（进度未能写入，请检查本机存储）'
            self.jobs[sid] = dict(status=status, stage=stage, last_stage=checkpoint, revision=revision, saved=saved)

    def _run(self, sid, revision=None):
        try:
            path = self._directory(sid)
            self._set(sid, 'running', '检查原片及逐帧证据')
            def progress(stage):
                self._directory(sid)
                self._set(sid, 'running', stage)
            transport = ResumableTransport(self.progress.db, sid) if self.progress else None
            if revision:
                reassess(path, revision, progress, transport=transport)
            else:
                run_review(path, progress, transport=transport)
            self.controller.list_sessions()
        except (ValueError, RuntimeError) as exc:
            self._set(sid, 'failed', str(exc)[:180])
        except Exception:
            self._set(sid, 'failed', '证据读取或模型响应异常，原有记录已保留')
        else:
            self._set(sid, 'completed', '修订重评完成' if revision else '三轮复核完成')
        self.controller._notify_change()

    def _media_options(self, directory):
        return media_options(directory, _load_json(discover_session_paths(directory)['events']))

    def start(self, sid, revision=None, *, confirm_retry=False):
        directory = self._directory(sid)
        media = self._media_options(directory)
        if not media['can_review']:
            raise ValueError(media['media_notice'])
        if revision is not None:
            previous = snapshot(directory)
            if not previous or previous['revision_id'] != revision:
                raise ValueError('审核版本已变化，请刷新')
            if not any(map(pending_reassessment, previous['items'])):
                raise ValueError('没有待重评的人工修订')
        if not configured():
            raise ValueError('本机未配置 OPENAI_API_KEY')
        with self.lock:
            if not directory.is_dir():
                raise ValueError('此训练记录已移除，请刷新')
            if self.jobs.get(sid, {}).get('status') in ('running', 'queued'):
                return self.jobs[sid]
            job = self.jobs.get(sid, {})
            if (job.get('status') in ('failed', 'interrupted') and job.get('revision') == revision
                    and confirm_retry is not True):
                raise ValueError('上次任务未完成，请确认重试范围和可能产生的费用')
            try:
                saved = self.progress.update(sid, revision, 'queued', '排队中') if self.progress else 0
            except (sqlite3.Error, OSError) as exc:
                raise ValueError('无法保存复核进度，未发送。请检查本机存储。') from exc
            self.jobs[sid] = dict(status='queued', stage='排队中', revision=revision, saved=saved)
            self.pool.submit(self._run, sid, revision)
            return self.jobs[sid]

    def state(self, sid):
        directory = self._directory(sid)
        paths = discover_session_paths(directory)
        with self.lock:
            job = self.jobs.get(sid, {})
        result = {'job': job, 'configured': configured(), 'session_id': sid, 'edit_version': review_edit_version(paths),
                  'manual': paths['state'].exists() or paths['annotations'].exists(),
                  'report': '/artifacts/' + quote(str(paths['report'].relative_to(self.controller.workspace)))}
        doc = _load_json(paths['events'])
        result.update(media_options(directory, doc))
        # The independent local solver can also use an uncalibrated upload.
        # This is only a UI hint. The job rechecks the manifest and file bytes.
        uploads = self.controller.workspace/'data/control_uploads'
        source = (doc.get('session') or {}).get('source')
        source_path = Path(source) if isinstance(source, str) else None
        result['file_motion_available'] = bool(
            source_path and source_path.parent == uploads and not source_path.is_symlink() and source_path.is_file())
        revision = load_effective_event_revision(paths['events'])
        source = revision['revision_source'] if revision else 'raw'
        finalized = source == 'manual'
        if job.get('status') in ('failed', 'interrupted') and (
                not result['can_review'] or result['manual']
                or job.get('revision') != (revision or {}).get('publication_id')):
            result['job'] = {}
        result.update(source=source, camera_view=camera_view(doc), stream_id=doc.get('session', {}).get('stream_id'),
                      manual_status='finalized' if finalized else ('draft' if result['manual'] else 'none'),
                      event_revision_id=revision['revision_id'] if revision else None,
                      events=[_event_summary(e) for e in (revision or doc)['events']],
                      pending=[])
        if finalized:
            return result
        state = snapshot(directory, doc)
        if state:
            if not revision or event_version(state) != revision['revision_id']:
                raise ValueError('复核版本已变化，请刷新')
            result.update({k: state[k] for k in ('revision_id', 'items', 'calls', 'updated_at')})
            if not result['manual']:
                result['pending'] = [r['case']['case'] for r in state['items'] if pending_reassessment(r)]
            sessions = None
            replays = replay_baselines(directory,state)
            result['legacy_geometry'] = state['geometry'].startswith('legacy-')
            for row in result['items']:
                if row['advice_active']:
                    for replay in sorted(replays.values(),key=lambda r:r['updated_at'],reverse=True):
                        if matching_drill(replay,row):
                            entry = next(i for i in replay['items'] if i['case']['case']==row['case']['case'])
                            row['replay_option'] = dict(revision_id=replay['revision_id'],check=current_coach(entry)['check'])
                            break
                task = row.get('training')
                if task:
                    if sessions is None:
                        sessions = {s['session_id']: s for s in self.controller.list_sessions()
                                    if eligible_for_training(s)}
                    if sessions.get(sid, {}).get('player_id') != task['player_id']:
                        row['training'] = {'stale': True}
                        continue
                    origin = replays.get(task['baseline_replay']) if task.get('baseline_replay') else state
                    task['stale'] = (result['manual'] or not origin
                                     or task.get('baseline_revision') != event_version(state)
                                     or _ratings(origin, task['stroke'], task['focus']) != task['baseline'])
                    for comparison in task['results']:
                        try:
                            other = self._directory(comparison['session_id'])
                            newer = snapshot(other)
                            other_paths = discover_session_paths(other)
                            comparison['stale'] = (task['stale'] or not newer or event_version(newer) != comparison['revision_id']
                                                   or sessions.get(other.name, {}).get('player_id') != task['player_id']
                                                   or training_time(sessions[other.name]) <= training_time(sessions[sid])
                                                   or other_paths['state'].exists() or other_paths['annotations'].exists())
                        except (ValueError, OSError):
                            comparison['stale'] = True
                        if comparison['stale']:
                            comparison.clear()
                            comparison['stale'] = True
        return result

    def motion_replay(self, payload):
        from control_panel.motion_3d import render
        from reconstruction import DEFAULT_POSE_MODE
        sid = payload.get('session_id')
        directory = self._directory(sid)
        data = render(self.controller, directory, payload.get('page', 0),
                      refine_racket=payload.get('refine_racket', False),
                      pose_review=payload.get('pose_review', DEFAULT_POSE_MODE))
        self._directory(sid)  # The session may have been hidden or removed while solving.
        return data

    def request(self, payload):
        sid = payload.get('session_id')
        action = payload.get('operation')
        if action == 'coach_queue':
            with self.lock:
                jobs = self.jobs.copy()
            # Old clients could submit a stream. Preserve its audit row, but never offer a retry.
            for key, job in list(jobs.items()):
                if job.get('status') in ('failed', 'interrupted'):
                    try:
                        if not self._media_options(self._directory(key))['can_review']:
                            jobs.pop(key)
                    except (OSError, ValueError):
                        jobs.pop(key)
            return practice_read(self.controller._session_store, jobs)
        if action == 'reference_coverage':
            from control_panel.reference_summary import reference_coverage
            return reference_coverage(self.controller._session_store, payload.get('player_id'))
        if action == 'state':
            result = self.state(sid)
            if (payload.get('include_practice') is True and result['source'] != 'raw'
                    and getattr(self.controller, '_session_store', None)):
                result['practice'] = practice_read(self.controller._session_store, {}, sid)
            return result
        directory = self._directory(sid)
        if action == 'practice_clips':
            return practice_read(self.controller._session_store, {}, sid, comparison=payload)
        if action in WRITES:
            save_practice(self.controller._session_store, payload)
            self.controller._notify_change()
            return self.request(dict(operation='state', session_id=sid, include_practice=True))
        if action == 'start' and payload.get('send_frames') is True:
            return self.start(sid, confirm_retry=payload.get('confirm_retry'))
        if action == 'reassess' and payload.get('send_frames') is True:
            if not payload.get('revision_id'):
                raise ValueError('请刷新并选择需要重评的修订')
            return self.start(sid, payload['revision_id'], confirm_retry=payload.get('confirm_retry'))
        if action == 'feedback':
            feedback(directory, payload)
        elif action in ('plan', 'retest'):
            sessions = {s['session_id']: s for s in self.controller.list_sessions() if eligible_for_training(s)}
            target = None
            if action == 'retest':
                self._directory(payload.get('target'))
                target = sessions.get(payload['target'])
                if not target:
                    raise ValueError('复测场次不存在')
            if sid not in sessions:
                raise ValueError('未找到基线场次')
            if getattr(self.controller, '_session_store', None):
                context = practice_read(self.controller._session_store, {}, sid)
                if not context['canonical']:
                    raise ValueError('请使用当前有效原片和版本建立复测任务')
                if target:
                    choices = context.get('ai_targets', {}).get(str(payload.get('case')), [])
                    selected = next((t for t in choices if t['session_id'] == target['session_id']), None)
                    if not selected or selected['reason']:
                        raise ValueError('请重新选择尚未使用、晚于上次复测的同条件录像')
                    if payload.get('target_revision', selected['revision_id']) != selected['revision_id']:
                        raise ValueError('复测录像已更新，请刷新后重新核对')
                    payload = dict(payload, target_revision=selected['revision_id'])
            train(directory, payload, sessions[sid], target)
        else:
            raise ValueError('请确认仅向 OpenAI 发送所选训练的动作帧和数值证据')
        self.controller.list_sessions()
        self.controller._notify_change()
        return self.request(dict(operation='state', session_id=sid, include_practice=payload.get('include_practice')))

    def source(self, sid, *, media='source', event_id=None):
        # Source-only clients (including two-session comparisons) must never receive a playback clock.
        if media not in ('source', 'recording', 'clip') or (media == 'clip') != (event_id is not None):
            raise ValueError('无效的回放类型或动作编号')
        if event_id is not None and (type(event_id) is not int or event_id < 0):
            raise ValueError('无效动作编号')
        directory = self._directory(sid)
        paths = discover_session_paths(directory)
        key = sid, media, event_id
        def stamp(video):
            return tuple(self.controller._file_stamp(p) for p in
                         (video, paths['events'], paths['frames'], manifest_path(directory)))
        # Two players seek alternately. Share the verified timelines between range requests,
        # never video bytes, and invalidate on any source or evidence file change.
        with self._media_lock:
            cached = self._media.pop(key, None)
            if cached and stamp(cached[0]) == cached[2]:
                self._media[key] = cached
                return cached[0], cached[1]
            if media == 'source':
                _, _, _, _, times, video = read_session(directory)
            else:
                video, times = read_playback(paths, event_id)
            self._media[key] = (video, times, stamp(video))
            if len(self._media) > 2:
                self._media.popitem(last=False)
            return video, times
