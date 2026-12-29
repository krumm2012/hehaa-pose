"""Single-flight, cancellable offline solver. Only accepts checked local recordings."""
from pathlib import Path
import re
import secrets
import threading
import time

from control_panel.settings import LOCAL_VIDEO_ID
from control_panel.motion_3d import _idle, render_file
from reconstruction import file_motion as motion

RESULTS = Path('data/analysis_results/motion_3d/file-window')
HEX = re.compile('[0-9a-f]{64}')


def _original(controller, data):
    """Return a checked local file, digest, and optional frozen session directory."""
    sid, vid = data.get('session_id'), data.get('video_id')
    if ((sid is None) == (vid is None) or not isinstance(sid if vid is None else vid, str)
            or 'path' in data or 'url' in data):
        raise ValueError('请选择一段本地原片或已完成的本地场次')
    uploads = controller.workspace/'data/control_uploads'
    if vid is not None:
        stream = controller._stream_from_payload(dict(stream_id=LOCAL_VIDEO_ID, video_id=vid))
        video = Path(stream['source'])
        if video.parent != uploads or video.name != vid or video.is_symlink() or not video.is_file():
            raise ValueError('本地原片路径无效')
        return video, motion.digest(video), None
    from astra_evidence import manifest_path
    from session_evidence_bundle import load_evidence_manifest
    from reconstruction.evidence import _entry
    directory = controller.review_center._directory(sid)
    manifest = manifest_path(directory)
    if manifest.is_symlink() or directory != controller.workspace/'data/analysis_results/control_panel'/sid:
        raise ValueError('请使用本机完成的录像场次')
    doc = load_evidence_manifest(manifest)
    capture, session = doc['capture'], doc['session']
    if (doc['status'] != 'completed' or doc['completeness']['replayable'] is not True
            or capture['source_kind'] != 'video_file' or session['source'] != capture['source']
            or doc['bundle_id'] != sid or session['session_id'] != sid):
        raise ValueError('只支持带原片的已完成本地视频，不支持直播、录屏或未完成场次')
    video, sha = _entry(manifest, doc, 'source_video', uploads)
    if Path(session['source']).absolute() != video:
        raise ValueError('原片路径与历史记录不一致')
    return video, sha, directory


def _public(result):
    settings = result['recipe']
    base = f"/artifacts/{RESULTS}/{settings['source']}/{result['key']}/"
    return dict(key=result['key'], created_at=result['created_at'], elapsed_seconds=result['elapsed_seconds'],
                reused_observations=result.get('reused_observations', False),
                hand=settings['hand'], racket_inch=settings['racket_inch'], ball_mm=settings['ball_mm'],
                reviewed=settings['review'] is not None, summary=result['summary'], base=base)


def _lookup(folder, key, source):
    if not isinstance(key, str) or not HEX.fullmatch(key):
        raise ValueError('无效的分析版本')
    result = motion.load_result(folder/key, source)
    if result['key'] != key:
        raise ValueError('报告目录与分析版本不一致')
    return _public(result)


class FileMotionJobs:
    def __init__(self, controller, slot):
        self.controller = controller
        self.slot = slot
        self.lock = threading.Lock()
        self.job = {}
        self.cancel = None
        self.observations = motion.RecentObservations()

    def _update(self, **values):
        with self.lock:
            self.job.update(values)

    def _worker(self, request, video, output, settings, cancel):
        def guard():
            if cancel.is_set():
                raise ValueError('已取消本次分析')
            _idle(self.controller)

        def validate():
            if _original(self.controller, request)[:2] != (video, settings['source']):
                raise ValueError('分析期间原片或场次发生变化，请重新打开')

        finished = dict(state='failed', stage='本次分析未完成，请检查原片、引擎和磁盘空间')
        try:
            result = motion.generate(video, output, settings, guard=guard,
                                     stage=lambda name: self._update(stage=name),
                                     before_publish=validate, observations=self.observations)
            finished = dict(state='done', stage='分析完成', result=_public(result))
        except ValueError as exc:
            finished = dict(state='cancelled' if cancel.is_set() else 'failed', stage=str(exc)[:200])
        except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError):
            pass
        finally:
            with self.lock:
                self.job.update(finished)
                self.slot.release()

    def _start(self, request, video, folder, settings):
        key = motion.key(settings)
        if (folder/key).exists():
            return dict(state='done', cached=True, result=_lookup(folder, key, settings['source']))
        if not self.slot.acquire(blocking=False):
            raise ValueError('另一项三维任务正在进行，请稍后重试')
        try:
            _idle(self.controller)
            cancel = threading.Event()
            job = dict(job_id=secrets.token_hex(16), source=settings['source'], state='running',
                       stage='准备本地分析', started_at=time.time(), key=key)
            with self.lock:
                self.cancel, self.job = cancel, dict(job)
            worker = threading.Thread(target=self._worker, name='file-motion', daemon=False,
                                      args=(request, video, folder/key, settings, cancel))
            worker.start()
            return job
        except Exception:
            self._update(state='failed', stage='无法启动分析')
            self.slot.release()
            raise

    def request(self, data):
        try:
            return self._request(data)
        except (OSError, KeyError, TypeError, IndexError, AttributeError):
            raise ValueError('无法核验原片、会话或分析版本，请检查本机文件') from None

    def _request(self, data):
        action = data.get('action')
        if action in ('status', 'cancel'):
            with self.lock:
                if not self.job or data.get('job_id') != self.job['job_id']:
                    raise ValueError('任务已结束或服务已重启，请刷新查看已保存的版本')
                if action == 'cancel' and self.job['state'] == 'running':
                    self.cancel.set()
                return dict(self.job)
        if action not in ('open', 'start', 'page'):
            raise ValueError('无效的本地三维请求')
        video, source, session = _original(self.controller, data)
        folder = self.controller.workspace/RESULTS/source
        if folder.resolve() != folder:
            raise ValueError('无效的复盘存储路径')
        if action == 'open':
            results, invalid = [], 0
            for path in folder.glob('*'):
                if HEX.fullmatch(path.name):
                    try:
                        results.append(_lookup(folder, path.name, source))
                    except (ValueError, OSError, KeyError, TypeError, AttributeError):
                        invalid += 1
            with self.lock:
                job = dict(self.job) if self.job.get('state') == 'running' and self.job['source'] == source else None
            return dict(source=source, size=video.stat().st_size, solver=motion.engine.REVISION,
                        installed=(motion.engine.INSTALL/motion.engine.PYTHON).is_file(),
                        results=sorted(results, key=lambda r: r['created_at'], reverse=True), invalid=invalid, job=job)
        if data.get('source') != source:
            raise ValueError('原片已变化，请刷新后重新分析')
        if action == 'start':
            settings = motion.recipe(source, hand=data.get('hand', 'auto'), review=data.get('review'),
                                     racket_inch=data.get('racket_inch', 27.), ball_mm=data.get('ball_mm', 67.))
            return self._start(data, video, folder, settings)
        page = data.get('page', 0)
        if type(page) is not int or not 0 <= page < 2**31:
            raise ValueError('无效的复盘页号')
        if not self.slot.acquire(blocking=False):
            raise ValueError('另一项三维任务正在进行，请稍后重试')
        try:
            _idle(self.controller)
            key = data.get('key')
            _lookup(folder, key, source)
            result = render_file(self.controller, video, folder/key, page, session)
            if session is not None:
                self.controller.review_center._directory(data['session_id'])
            return result
        finally:
            self.slot.release()
