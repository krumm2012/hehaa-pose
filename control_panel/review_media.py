"""Local playback of recorded streams. Playback timestamps never enter source-time analysis."""
import json
import math
from pathlib import Path

import cv2

from astra_evidence import (LIVE_REVIEW_REASON, check_session_identity, digest,
                            manifest_path, upload_video)
from manual_annotation_contract import require_manual_frame_id
from manual_review_workflow import _load_json


def _stream_manifest(directory, manifest, doc):
    check_session_identity(directory, manifest, doc['session'])
    if (manifest.get('capture') or {}).get('source_kind') != 'stream':
        raise ValueError('此场次没有直播录像')
    if manifest.get('status') not in ('stopped', 'completed'):
        raise ValueError('这场直播尚未正常收尾，无法核对回放文件')


def _local_artifact(directory, manifest, role, relative=None):
    entries = [a for a in manifest.get('artifacts', []) if a.get('role') == role
               and (relative is None or a.get('path') == relative)]
    if len(entries) != 1:
        raise ValueError('直播回放证据缺失或重复')
    entry = entries[0]
    rel = Path(entry.get('path') or '')
    path = directory.resolve() / rel
    if (entry.get('external') is not False or entry.get('exists') is not True
            or rel.is_absolute() or '..' in rel.parts or path.resolve() != path
            or not path.is_file() or not entry.get('sha256')
            or (role in ('annotated_video', 'swing_clip') and path.suffix.lower() != '.mp4')):
        raise ValueError('直播回放文件缺失或不属于本场录像')
    return path, entry['sha256']


def _clips(doc):
    """A clip belongs to its original event, never to a possibly renumbered review row."""
    result = {}
    for event in doc['events']:
        event_id = event.get('event_id')
        if (type(event_id) is int and event.get('clip_status') in ('ready', 'partial')
                and event.get('session_id') == doc['session']['session_id'] and event.get('clip_path')):
            if event_id in result:
                raise ValueError('直播片段的动作编号重复')
            result[event_id] = event['clip_path']
    return result


def media_options(directory, doc):
    """Describe available controls without hashing or decoding a video on every state poll."""
    try:
        manifest = _load_json(manifest_path(directory))
        if manifest['capture'].get('source_kind') != 'stream':
            upload_video(directory, manifest, doc['session'])
            return dict(media_kind='source', has_media=True, can_review=True)
        _stream_manifest(directory, manifest, doc)
        clips = []
        for event_id, relative in _clips(doc).items():
            try:
                _local_artifact(directory, manifest, 'swing_clip', relative)
            except (ValueError, OSError):
                continue
            clips.append(event_id)
        try:
            _local_artifact(directory, manifest, 'annotated_video')
            kind = 'recording'
        except (ValueError, OSError):
            if not clips:
                raise ValueError('本场直播没有可核对的整段录像或挥拍片段')
            kind = 'clip'
        return dict(media_kind=kind, has_media=True, can_review=False, clip_event_ids=clips,
                    media_notice=LIVE_REVIEW_REASON)
    except ValueError as exc:
        message = str(exc)
    except (OSError, KeyError, TypeError, AttributeError, RuntimeError):
        message = '无法核对本场录像的证据清单'
    return dict(media_kind='none', has_media=False, can_review=False, media_notice=message)


def _recording_timeline(video, journal, sid):
    # The analyzer writes the rendered canvas once, then submits its journal row.
    # Require a matching write for every row and an exact count, even on manual stop.
    times = {}
    cap = cv2.VideoCapture(str(video))
    try:
        last_id, last_pts = -1, -1.
        with journal.open(encoding='utf-8') as stream:
            for line in stream:
                r = json.loads(line)
                if not isinstance(r, dict):
                    raise ValueError('直播逐帧日志格式错误')
                fid = require_manual_frame_id(r.get('frame_id'))
                source = r.get('source_time') or {}
                output = r.get('output_stage_ms') or {}
                if not isinstance(source, dict) or not isinstance(output, dict):
                    raise ValueError('直播录像缺少逐帧写入信息')
                write_ms = output.get('encoder_write_ms')
                if (r.get('session_id') != sid or fid <= last_id or source.get('source_kind') != 'stream'
                        or require_manual_frame_id(source.get('source_frame_id')) != fid
                        or type(write_ms) not in (int, float) or not math.isfinite(write_ms) or write_ms < 0):
                    raise ValueError('直播录像与逐帧写入记录不一致')
                if not cap.grab():
                    raise ValueError('直播录像帧数少于逐帧写入记录')
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(pts) or pts < 0 or pts <= last_pts:
                    raise ValueError('直播回放时间戳缺失或未递增')
                times[fid] = pts
                last_id, last_pts = fid, pts
        if not times or cap.grab():
            raise ValueError('直播录像帧数与逐帧写入记录不一致')
    finally:
        cap.release()
    return times


def read_playback(paths, event_id=None):
    """Verify local derivatives independently of the upload-only Astra evidence path."""
    directory = paths['session_dir']
    manifest = _load_json(manifest_path(directory))
    doc = _load_json(paths['events'])
    _stream_manifest(directory, manifest, doc)
    for role, key in [('event_snapshot', 'events'), ('frame_journal', 'frames')]:
        path, expected = _local_artifact(directory, manifest, role)
        if path != paths[key] or digest(path) != expected:
            raise ValueError('直播事件或逐帧日志与证据清单不匹配')
    if event_id is None:
        video, expected = _local_artifact(directory, manifest, 'annotated_video')
    else:
        clip = _clips(doc).get(event_id)
        if not clip:
            raise ValueError('本拍没有可用的直播片段')
        video, expected = _local_artifact(directory, manifest, 'swing_clip', clip)
    if digest(video) != expected:
        raise ValueError('直播录像与证据清单不匹配')
    # Old clips have padding and possible gaps, with no per-frame index.
    times = _recording_timeline(video, paths['frames'], directory.name) if event_id is None else {}
    return video, times
