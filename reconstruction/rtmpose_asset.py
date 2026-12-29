"""Pinned COCO-17 RTMPose-X. Only this explicit installer accesses the network."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
       'rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip')
ARCHIVE_SHA256 = '1174dd5ccf780501835017eb7376a93fc202238457549a8af8f6aa6d44ae548a'
MODEL_SHA256 = 'df0c0fa91e9870b1515dcaff741fd76cc753dcfb12786862f61b243bae81cd52'
MODEL = Path.home() / 'Library/Caches/tennis_analyzer/rtmpose-x' / 'coco17-384x288-71d7b7e9.onnx'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def install(archive=None):
    if MODEL.exists():
        if digest(MODEL) != MODEL_SHA256:
            raise ValueError('缓存文件校验失败，请先移走原文件')
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as directory:
        if archive is None:
            archive = Path(directory) / 'download.zip'
            with urllib.request.urlopen(URL, timeout=90) as stream, archive.open('wb') as out:
                shutil.copyfileobj(stream, out)
        if digest(archive) != ARCHIVE_SHA256:
            raise ValueError('RTMPose-X 压缩包校验失败')
        staged = Path(directory) / 'verified.onnx'
        with zipfile.ZipFile(archive) as package:
            entry, = [e for e in package.infolist() if e.filename.endswith('/end2end.onnx')]
            with package.open(entry) as stream, staged.open('wb') as out:
                shutil.copyfileobj(stream, out)
        if digest(staged) != MODEL_SHA256:
            raise ValueError('RTMPose-X 权重校验失败')
        # Same filesystem, atomic publication with no overwrite on concurrent installs.
        os.link(staged, MODEL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='为离线三维复盘安装校验过的 RTMPose-X')
    parser.add_argument('--archive', type=Path, help='使用已下载的官方 zip，跳过联网')
    try:
        install(parser.parse_args().archive)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print('RTMPose-X · SHA-256 OK', MODEL)
