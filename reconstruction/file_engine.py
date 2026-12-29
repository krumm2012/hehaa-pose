"""Opt-in installer for the isolated, pinned 3dtennis-analysis file engine.

The control panel never installs packages, downloads weights or imports this
engine into its own interpreter.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from .rtmpose_asset import MODEL, MODEL_SHA256, digest

REPO = 'krumm2012/3dtennis-analysis'
REVISION = '436330a3266e69869e3cedbf7e4b03843c9c1914'
SOURCE_SHA = '4fedbed06a08f3836368cb5ae99bd7cd103d0734cf76612d1953e702fa11a606'
MODELS = {
    'pose.task': '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1',
    'pose-heavy.task': '64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b',
    'rtm.onnx': MODEL_SHA256,
}
REQUIREMENTS = Path(__file__).resolve().parents[1] / 'requirements-file-motion.txt'
INSTALL = Path.home() / 'Library/Application Support/tennis_analyzer/file-motion' / REVISION
PYTHON = Path('.runtime/bin/python')
ASSETS = ('motion.html', 'motion.js', 'report.html', 'three.LICENSE', 'three.min.js')


def verify_source(root):
    files = [*root.glob('scripts/*.py'), root/'scripts/requirements.txt',
             *(root/'assets'/name for name in ASSETS)]
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in files}
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != SOURCE_SHA:
        raise ValueError('离线引擎源码与指定版本不符，请重新安装')


def verify(root):
    if not (root/PYTHON).is_file() or not (root/'dependencies.txt').is_file():
        raise ValueError('全窗三维引擎未安装。请在项目目录运行 ./venv_yolo26/bin/python -m reconstruction.file_engine')
    if digest(root/'dependencies.txt') != digest(REQUIREMENTS):
        raise ValueError('全窗三维引擎依赖版本已变化，请重新安装')
    verify_source(root)
    for name, expected in MODELS.items():
        path = root/'assets'/name
        if not path.is_file() or digest(path) != expected:
            raise ValueError('全窗三维模型不完整或校验失败，请重新安装')


def _fetch(folder):
    """Read only the necessary plain files from the pinned private archive."""
    archive = folder/'engine.tar.gz'
    with archive.open('wb') as out:
        subprocess.run(['gh', 'api', f'repos/{REPO}/tarball/{REVISION}'], stdout=out, check=True)
    with tarfile.open(archive, 'r:gz') as bundle:
        for entry in bundle:
            parts = Path(entry.name).parts
            if len(parts) != 3 or not entry.isfile() or entry.size > 2_000_000:
                continue
            _, parent, name = parts
            if ((parent == 'scripts' and (name.endswith('.py') or name == 'requirements.txt'))
                    or (parent == 'assets' and name in ASSETS)):
                dest = folder/parent/name
                dest.parent.mkdir(exist_ok=True)
                with bundle.extractfile(entry) as src, dest.open('xb') as out:
                    shutil.copyfileobj(src, out)
    return folder


def install(source=None, python='python3.13', full=None, heavy=None, root=INSTALL):
    if root.exists():
        verify(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        temp = Path(tmp)
        src = Path(source) if source else _fetch(temp)
        verify_source(src)
        stage = temp/'install'
        (stage/'scripts').mkdir(parents=True)
        (stage/'assets').mkdir()
        for file in [*src.glob('scripts/*.py'), src/'scripts/requirements.txt']:
            shutil.copyfile(file, stage/'scripts'/file.name)
        for name in ASSETS:
            shutil.copyfile(src/'assets'/name, stage/'assets'/name)
        verify_source(stage)
        shutil.copyfile(REQUIREMENTS, stage/'dependencies.txt')
        subprocess.run(['uv', 'venv', '--no-project', '--relocatable', '--python', python,
                        str(stage/'.runtime')], check=True)
        exe = str(stage/PYTHON)
        subprocess.run(['uv', 'pip', 'install', '--python', exe, '--only-binary', ':all:',
                        '-r', str(stage/'dependencies.txt')], check=True)
        for name, local in [('pose.task', full), ('pose-heavy.task', heavy), ('rtm.onnx', MODEL)]:
            if local is None or (name == 'rtm.onnx' and not local.exists()):
                local = src/'assets'/name
            if local.is_file():
                if digest(local) != MODELS[name]:
                    raise ValueError(f'{name} 与锁定的权重不一致')
                dest = stage/'assets'/name
                try:
                    os.link(local, dest)
                except OSError:
                    shutil.copyfile(local, dest)
        subprocess.run([exe, '-B', '-s', '-E', str(stage/'scripts/setup_models.py')], check=True)
        verify(stage)
        stage.rename(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='安装本地文件三维分析引擎，运行分析时不联网')
    parser.add_argument('--source', type=Path, help='已检出的参考仓库目录，省略时用 gh 获取指定版本')
    parser.add_argument('--python', default='python3.13', help='仅供独立引擎使用的 Python 3.13')
    parser.add_argument('--full', type=Path, help='本机 Pose Landmarker Full 模型')
    parser.add_argument('--heavy', type=Path, help='本机 Pose Landmarker Heavy 模型')
    try:
        install(**vars(parser.parse_args()))
    except (ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.error(str(error))
    print('全窗三维引擎已通过校验', REVISION[:12])
