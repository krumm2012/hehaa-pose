"""Run the pinned local-file solver without changing a measurement session.

Usage: ./venv_yolo26/bin/python -m reconstruction.file_motion INPUT --out NEW_DIR
"""
import argparse
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from . import file_engine as engine
from .rtmpose_asset import digest

SCHEMA = 'tennis.file-motion.v1'
IDENTITY = 'file-motion.json'
HANDS = ('auto', 'right', 'left')
# No filename, player ID, current camera profile or user-provided output path
# enters the cache key. A review is bound to the bytes of one original.
EXPORTS = ('index.html', '分析.json', '复核表.json', '逐球指标.csv', '逐帧观测.csv',
           '三维动力链.csv', '触球前后拍速.csv', '空间指标.csv', '球拍轨迹.csv', '球路轨迹.csv')


class RecentObservations:
    """One in-memory copy of the engine's pre-QC, pre-review numeric observations.

    The panel's single solver slot owns this object. No model, video frames or
    decompressed arrays survive the child process. The engine separately checks
    its own filename key (video, tracking code and extraction options).
    """
    limit = 16 * 1024 * 1024

    def __init__(self):
        self.last = None

    @staticmethod
    def _identity(settings):
        return tuple(settings[k] for k in ('source', 'solver', 'dependencies'))

    def restore(self, directory, settings):
        if self.last is None or self.last[0] != self._identity(settings):
            self.last = None
            return False
        _, name, blob = self.last
        directory.mkdir()
        (directory/name).write_bytes(blob)
        return True

    def remember(self, directory, settings):
        files = list(directory.glob('*.npz'))
        self.last = None
        if len(files) == 1:
            path = files[0]
            if (re.fullmatch(r'[a-f0-9]{64}\.npz', path.name) and not path.is_symlink()
                    and path.is_file() and 0 < path.stat().st_size <= self.limit):
                self.last = self._identity(settings), path.name, path.read_bytes()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def _review(review, source):
    if review is None:
        return None
    if not isinstance(review, dict) or review.get('source') != source or not isinstance(review.get('events'), list):
        raise ValueError('复核表须与当前原片摘要一致')
    result = []
    seen = set()
    for row in review['events']:
        if not isinstance(row, dict):
            raise ValueError('复核条目格式无效')
        frame, label, note, verified = (row.get(k) for k in ('frame', 'label', 'note', 'verified'))
        if type(frame) is not int or frame < 0 or frame in seen or type(verified) is not bool:
            raise ValueError('复核需提供不重复的源帧号和明确的确认状态')
        if (not isinstance(label, str) or not label.strip() or len(label) > 60
                or not isinstance(note, str) or len(note) > 1000
                or any(c in label + note for c in ('<', '>', '\0'))):
            raise ValueError('复核动作名称或备注无效')
        seen.add(frame)
        result.append(dict(frame=frame, label=label.strip(), note=note, verified=verified))
    return dict(source=source, events=sorted(result, key=lambda v: v['frame']))


def recipe(source, *, hand='auto', review=None, racket_inch=27., ball_mm=67.):
    if not isinstance(source, str) or not re.fullmatch('[a-f0-9]{64}', source):
        raise ValueError('原片摘要无效')
    if hand not in HANDS:
        raise ValueError('请选择自动、右手或左手')
    for n, a, b in [(racket_inch, 15, 32), (ball_mm, 40, 95)]:
        if type(n) not in (float, int) or not a <= n <= b:
            raise ValueError('拍长须为 15–32 英寸，球径须为 40–95 毫米')
    return dict(schema=SCHEMA, source=source, solver=engine.REVISION,
                dependencies=digest(engine.REQUIREMENTS), hand=hand,
                racket_inch=float(racket_inch), ball_mm=float(ball_mm),
                review=_review(review, source))


def key(settings):
    return hashlib.sha256(_encoded(settings).encode()).hexdigest()


def load_result(directory, source):
    """Read a complete immutable export. Never trust a directory name alone."""
    if directory.is_symlink() or (directory/IDENTITY).is_symlink():
        raise ValueError('报告路径无效')
    doc = read_json(directory/IDENTITY)
    settings = doc['recipe']
    if (doc['key'] != key(settings) or settings.get('source') != source
            or settings.get('schema') != SCHEMA or settings.get('solver') != engine.REVISION
            or doc.get('models') != engine.MODELS):
        raise ValueError('三维分析与当前原片或引擎版本不匹配')
    for name in EXPORTS:
        path = directory/name
        if path.is_symlink() or not path.is_file() or digest(path) != doc['hashes'].get(name):
            raise ValueError('三维报告不完整或已变更，请检查导出目录')
    if doc['summary'] != _summarize(directory, settings):
        raise ValueError('报告摘要与逐拍分析不一致')
    return doc


def _stop(proc):
    if proc.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _call(root, script, args, temp, guard, stage, cache=None):
    # Do not forward app tokens, camera credentials, provider keys or PYTHONPATH.
    env = {k: os.environ[k] for k in ('HOME', 'LANG', 'PATH', 'TMPDIR') if k in os.environ}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MPLCONFIGDIR=str(root/'mpl'))
    command = ['/usr/bin/nice', '-n', '10', str(root/engine.PYTHON), '-E', '-s', '-B',
               str(root/'scripts'/script), *map(str, args)]
    guard()
    with tempfile.TemporaryFile(dir=temp) as log:
        proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        try:
            last = None
            while proc.poll() is None:
                guard()
                if cache is not None:
                    name = ('正在拟合镜面、骨架与握拍' if (temp/'result/逐帧观测.csv').exists()
                            else '正在复核挥拍与腕肘' if any(cache.glob('*.npz'))
                            else '正在提取原片姿态与源时间')
                    if name != last:
                        stage(name)
                        last = name
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=.25)
            if proc.returncode:
                log.seek(max(0, log.tell() - 4096))
                tail = log.read().decode('utf-8', errors='replace')
                if '请使用已采样帧号' in tail:
                    raise ValueError('复核帧不在原片采样范围，请核对源帧号')
                if '无法解码' in tail or '没有可解码' in tail:
                    raise ValueError('原片无法解码，请检查视频文件')
                if script == 'check_report.py':
                    raise ValueError('三维报告未通过引擎自检，没有发布此次结果')
                raise ValueError('离线引擎运行失败，请检查模型、视频和磁盘空间')
        finally:
            _stop(proc)


def _summarize(output, settings):
    doc = read_json(output/'分析.json')
    meta, rows = doc['meta'], doc['events']
    if (meta['source'] != settings['source'] or meta['hand'] != settings['hand']
            or not meta['frames'] or meta['step'] < 1):
        raise ValueError('分析结果与原片或持拍侧不一致')
    if settings['review'] is not None and read_json(output/'复核表.json') != settings['review']:
        raise ValueError('复核帧或确认状态与提交内容不一致')
    events = []
    for row in rows:
        m = row['motion']
        ids = m.get('ids', [])
        if (ids and (row['frame'] not in ids or len(ids) != len(m['x']) or
                     any(type(i) is not int or i < 0 or i >= meta['frames'] or i % meta['step'] for i in ids)
                     or ids != sorted(set(ids)))):
            raise ValueError('三维窗口与源帧不一致')
        def count_arm(side):
            return sum(all(len(p[j]) == 3 and all(v is not None and math.isfinite(v) for v in p[j])
                           for j in (side, side+2, side+4)) for p in m.get('x', []))
        s = row['spatial']
        events.append(dict(frame=row['frame'], time=row['time'], label=row['label'],
                           note=row['note'], verified=row['review'], mode=m['mode'],
                           temporal=m.get('temporal', False), grip=m.get('grip', 0),
                           mirror=m.get('mirror', 0), first=ids[0] if ids else None,
                           last=ids[-1] if ids else None, samples=len(ids), left=count_arm(0),
                           right=count_arm(1), fit=m.get('fit', False),
                           reason=m.get('reason') or s.get('reason'), warnings=s.get('warnings', [])))
    return dict(frames=meta['frames'], fps=meta['fps'], step=meta['step'], duration=meta['duration'],
                pts=meta['pts'], size=[meta['w'], meta['h']], events=events, replay=meta['replay'],
                depth_check_error=bool(meta.get('depthCheckError')), auto_frames=meta['autoFrames'],
                arm_flags=len(meta.get('armQC', [])), coach_eligible=False, accuracy_validated=False,
                source_time='ffprobe_relative_pts' if meta['pts'] else 'nominal_fps',
                native_clock='average_sample_interval', exposure_time_verified=False)


def generate(video, output, settings, *, guard=lambda: None, stage=lambda name: None, root=engine.INSTALL,
             before_publish=lambda: None, observations=None):
    """Private work tree, no persistent decoded frames. Publish only after both checks."""
    video, output = Path(video).resolve(), Path(output).absolute()
    started = time.monotonic()
    if output.exists():
        raise ValueError('输出目录已存在，请使用新的目录')
    guard()
    if not video.is_file() or digest(video) != settings['source']:
        raise ValueError('原片已变化，请重新选择')
    stage('正在核对引擎与模型')
    engine.verify(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fit-', dir=output.parent) as work:
        temp = Path(work)
        out, cache = temp/'result', temp/'cache'
        reused = bool(observations and observations.restore(cache, settings))
        args = [video, '--out', out, '--cache', cache, '--hand', settings['hand'],
                '--racket-inch', settings['racket_inch'], '--ball-mm', settings['ball_mm']]
        if settings['review'] is not None:
            review = temp/'review.json'
            review.write_text(_encoded(settings['review']), encoding='utf-8')
            args += ['--review', review]
        _call(root, 'analyze.py', args, temp, guard, stage, cache)
        stage('正在校验逐帧身份与三维回放')
        _call(root, 'check_report.py', [out], temp, guard, stage)
        summary = _summarize(out, settings)
        if digest(video) != settings['source']:
            raise ValueError('求解期间原片发生变化，已丢弃此次结果')
        result = dict(key=key(settings), recipe=settings, summary=summary, models=engine.MODELS,
                      reused_observations=reused,
                      hashes={name: digest(out/name) for name in EXPORTS},
                      elapsed_seconds=round(time.monotonic()-started, 3), created_at=time.time())
        (out/IDENTITY).write_text(_encoded(result), encoding='utf-8')
        before_publish()
        guard()
        out.rename(output)
        if observations is not None:
            with suppress(OSError):
                observations.remember(cache, settings)
    return result


def main():
    parser = argparse.ArgumentParser(description='对本地原片独立运行全窗三维拟合，不改写训练记录')
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hand', choices=HANDS, default='auto')
    parser.add_argument('--review', type=Path, help='同一原片的完整复核表 JSON')
    parser.add_argument('--racket-inch', type=float, default=27.)
    parser.add_argument('--ball-mm', type=float, default=67.)
    opts = parser.parse_args()
    try:
        settings = recipe(digest(opts.video), hand=opts.hand, racket_inch=opts.racket_inch,
                          ball_mm=opts.ball_mm, review=read_json(opts.review) if opts.review else None)
        data = generate(opts.video, opts.out, settings, stage=lambda name: print(name, flush=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(opts.out/'index.html', data['summary']['replay'])


if __name__ == '__main__':
    main()
