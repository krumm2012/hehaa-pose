"""Small frame-indexed JPEG previews. Never seek an encoded video by average FPS."""
import base64
import math

import cv2
import numpy as np

from session_evidence_bundle import sha256_file


def _crop(frames, size):
    w, h = size
    xy = [p for f in frames for layer in ('body', 'observations') for v in f[layer].values()
          for p in v.values()]
    if not xy:
        return [0, 0, w, h]
    # Rounding is solely for the decoded image slice; evidence stays subpixel.
    low = np.floor(np.min(xy, axis=0) - [w*.055, h*.07]).astype(int)
    high = np.ceil(np.max(xy, axis=0) + [w*.055, h*.07]).astype(int)
    return [max(0, int(low[0])), max(0, int(low[1])), min(w, int(high[0])), min(h, int(high[1]))]


def _jpeg(image, quality):
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('无法生成复盘画面')
    return base64.b64encode(buf).decode('ascii')


def _grips(image, frame):
    """Save small native-resolution closeups only at directly observed grips."""
    height, width = image.shape[:2]
    crops = {}
    for key, pose in frame['observations'].items():
        grip = pose.get('grip_center')
        if grip is None:
            continue
        side = max(1, round(width*(.094 if key == 'front' else .064)))
        x = max(0, min(width-side, round(grip[0]-side/2)))
        y = max(0, min(height-side, round(grip[1]-side/2)))
        x1, y1 = min(width, x+side), min(height, y+side)
        crops[key] = dict(rect=[x, y, x1, y1], jpeg=_jpeg(image[y:y1, x:x1], 92))
    return crops


def decoded(video, meta, frames):
    """Read by source index and verify each PTS before exposing pixels."""
    stream = meta['source_kind'] == 'stream'
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('录像无法打开')
    try:
        width, height = round(cap.get(3)), round(cap.get(4))
        if not stream and [width, height] != meta['size']:
            raise ValueError('解码画幅与冻结机位不同')
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        index = 0
        for i, frame in enumerate(frames):
            target = meta['offset'] + i if stream else frame['frame_id']
            while index <= target:
                if not cap.grab():
                    raise ValueError('录像比逐帧记录短，无法对齐画面')
                index += 1
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError('视频解码中断或画幅发生变化')
            ts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not stream and frame['pts'] is not None and (
                    not math.isfinite(ts) or abs(ts-frame['pts']) > .001):
                raise ValueError('录像与逐帧记录的源 PTS 不一致')
            yield i, image, fps
        if stream:
            # Every encoded frame corresponds to one verified journal write.
            while index < meta['total'] and cap.grab():
                index += 1
            if index != meta['total'] or cap.grab():
                raise ValueError('直播回放与写入帧数不同，无法对齐画面')
    finally:
        cap.release()
    if sha256_file(video) != meta['hashes']['video']:
        raise ValueError('复盘过程中录像内容发生变化')


def previews(video, meta, frames):
    """Decoded derivatives of a stream are for playback only, never projection."""
    images = []
    stream = meta['source_kind'] == 'stream'
    for i, image, fps in decoded(video, meta, frames):
        if not i:
            height, width = image.shape[:2]
            rect = [0, 0, width, height] if stream else _crop(frames, meta['size'])
            x0, y0, x1, y1 = rect
            scale = min(1., 720/(x1-x0), 660/(y1-y0))
            shape = (max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale)))
            meta['preview'] = dict(rect=rect, size=shape, original_pixels=not stream,
                                   decoded_fps=fps, alignment='verified_write_order' if stream else 'source_frame_id')
        thumb = cv2.resize(image[y0:y1, x0:x1], shape, interpolation=cv2.INTER_AREA)
        images.append(dict(jpeg=_jpeg(thumb, 74), grips={} if stream else _grips(image, frames[i])))
    return images
