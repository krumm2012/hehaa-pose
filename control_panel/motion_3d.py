"""On-demand, local-only review. No resident model, permanent job or result cache."""
import os
import subprocess
import sys
import tempfile
import time

from reconstruction import DEFAULT_POSE_MODE, POSE_MODES


def _idle(controller):
    status = controller.status()
    if (controller.is_server_stopped() or status.get('preparation') or status.get('pid')
            or status['state'] not in ('stopped', 'failed')):
        raise ValueError('分析任务优先，已暂停三维复盘。请在分析结束后重试。')


def render(controller, directory, page, *, refine_racket=False, pose_review=DEFAULT_POSE_MODE):
    if type(page) is not int or page < 0:
        raise ValueError('无效的复盘页号')
    if type(refine_racket) is not bool:
        raise ValueError('补检开关必须是布尔值')
    if pose_review not in POSE_MODES:
        raise ValueError('无效的姿态复核方式')
    command = [sys.executable, '-B', '-m', 'reconstruction', str(directory), '--panel', '--page', str(page),
               '--pose-review', pose_review]
    if refine_racket:
        command.append('--refine-racket')
    return _run(controller, command, 240 if refine_racket else 120)


def render_file(controller, video, directory, page, session):
    command = [sys.executable, '-B', '-m', 'reconstruction.file_frames', str(video), str(directory),
               '--panel', '--page', str(page)]
    if session is not None:
        command.extend(['--session', str(session)])
    return _run(controller, command, 240)


def _run(controller, command, timeout):
    # Do not forward camera credentials or the resident-inference socket.
    _idle(controller)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR', 'LANG') if k in os.environ}
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, cwd=controller.workspace, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=errors, env=env)
        deadline = time.monotonic() + timeout
        try:
            while proc.poll() is None:
                _idle(controller)
                if time.monotonic() > deadline:
                    raise ValueError('本页复盘超时，请用本地命令行导出')
                try:
                    proc.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                errors.seek(0)
                message = errors.read(512).decode('utf-8', errors='replace').strip()
                if proc.returncode == 2 and message and message.isprintable() and '/' not in message:
                    raise ValueError(message)
                raise ValueError('无法生成本场复盘，请核对证据清单和原片')
            _idle(controller)
            output.seek(0)
            return output.read()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
