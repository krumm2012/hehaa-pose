"""Resolve a sealed evidence bundle, never a live stream or a current config."""
import json
from pathlib import Path

from joint_racket_2d_analysis import finite
from session_evidence_bundle import load_evidence_manifest, sha256_file

from .camera import frozen_camera

# Only the requested window is retained. Page by journal position, never by
# the assumption that position == source frame id.
PAGE_SIZE = 360


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _entry(manifest, doc, role, uploads=None):
    entries = [a for a in doc['artifacts'] if a['role'] == role]
    _require(len(entries) == 1, '证据清单缺少必要文件或文件角色重复')
    entry = entries[0]
    name = Path(entry['path'])
    path = (manifest.parent / name).resolve()
    if role == 'source_video':
        if uploads is not None:
            _require(path.parent == uploads and path.suffix.lower() in ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm'),
                     '原片必须是本机上传目录内的视频')
        _require(path == Path(doc['session']['source']).resolve(), '原片与本场输入不一致')
    else:
        _require(not entry['external'] and name.name == str(name) and path == manifest.parent/name,
                 '会话文件不属于此证据目录')
    _require(path.is_file() and entry['exists'] and path.stat().st_size == entry['bytes']
             and sha256_file(path) == entry['sha256'], '原片、录像、逐帧或事件文件缺失或摘要已变化')
    return path, entry['sha256']


def _events(path, session):
    document = json.loads(path.read_text(encoding='utf-8'))
    _require(document['session'] == session, '事件与证据清单的会话、机位或输入不一致')
    events = []
    seen = set()
    for e in document['events']:
        n, start, end, contact = (e.get(k) for k in ('event_id', 'start_frame', 'end_frame', 'contact_frame'))
        _require(e.get('session_id') == session['session_id'] and type(n) is int and n not in seen
                 and type(start) is int and type(end) is int and 0 <= start <= end
                 and (contact is None or type(contact) is int and start <= contact <= end),
                 '事件编号、源帧区间或会话归属无效')
        seen.add(n)
        events.append({k: e.get(k) for k in ('event_id', 'start_frame', 'end_frame', 'contact_frame',
                                             'stroke_type', 'contact_status', 'is_shadow_swing')})
    return events


def _journal(path, sid, size, kind, start, count, source_ids=None):
    rows = []
    last = -1
    total = 0
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            fid, source = row.get('frame_id'), row.get('source_time')
            _require(row.get('schema_version') == 'tennis.frame.v1' and row.get('session_id') == sid
                     and type(fid) is int and last < fid <= 2**53-1
                     and row.get('source_frame_size') == size and isinstance(source, dict)
                     and source.get('schema_version') == 'tennis.source-time.v1'
                     and source.get('source_kind') == kind and type(source.get('source_frame_id')) is int
                     and source['source_frame_id'] == fid, '逐帧身份、顺序、画幅或时间来源不一致')
            if kind == 'stream':
                write = (row.get('output_stage_ms') or {}).get('encoder_write_ms')
                _require(finite(write) and write >= 0, '直播录像没有完整的逐帧写入记录')
            if (total >= start and (count is None or total < start+count)
                    and (source_ids is None or fid in source_ids)):
                rows.append(row)
            total += 1
            last = fid
    _require(rows, '该范围没有逐帧记录')
    return rows, total


def load_bundle(path, page=None, panel_root=None, *, source_ids=None):
    """The panel supplies only a vetted directory. Explicit CLI paths are local."""
    manifest = Path(path).resolve()
    if manifest.is_dir():
        candidates = list(manifest.glob('*_evidence_manifest.json'))
        if not candidates and (manifest/'bundle.json').is_file():
            candidates = [manifest/'bundle.json']
        _require(len(candidates) == 1 and not candidates[0].is_symlink(), '需要一份已完成的录像证据清单')
        manifest = candidates[0]
    doc = load_evidence_manifest(manifest)
    session, capture = doc['session'], doc['capture']
    sid, kind, size = session['session_id'], capture['source_kind'], capture['resolution']
    uploads = None
    if panel_root is not None:
        root = Path(panel_root).resolve()
        _require(manifest.parent.parent == root/'data/analysis_results/control_panel'
                 and manifest.parent.name == sid, '会话目录与本场证据不一致')
        uploads = root/'data/control_uploads'
    _require(kind in ('stream', 'video_file') and doc['bundle_id'] == sid
             and doc['completeness']['replayable'] is True
             and (doc['status'] == 'completed' or (kind == 'stream' and doc['status'] == 'stopped'))
             and session['source'] == capture['source'], '需要已结束且来源一致的完整场次')
    _require(isinstance(size, list) and len(size) == 2 and all(type(x) is int and x > 0 for x in size),
             '原图尺寸无效')
    camera = frozen_camera(session, size)
    if camera:
        roi = capture.get('roi') or {}
        _require(roi.get('matched') is True and roi.get('stream_id') == session['stream_id']
                 and roi.get('frame_size') == size
                 and roi.get('points') == session['camera_geometry']['roi']['points_px'],
                 '实际取景范围与机位快照不一致')
    video_role = 'source_video' if kind == 'video_file' else 'annotated_video'
    video, video_digest = _entry(manifest, doc, video_role, uploads)
    journal, frame_digest = _entry(manifest, doc, 'frame_journal')
    snapshot, event_digest = _entry(manifest, doc, 'event_snapshot')
    events = _events(snapshot, session)
    _require(page is None or type(page) is int and page >= 0, '页号无效')
    offset = (page or 0)*PAGE_SIZE
    if source_ids is not None:
        _require(kind == 'video_file' and page is None and 0 < len(source_ids) <= PAGE_SIZE,
                 '只能按原片源帧选择一页记录')
    rows, total = _journal(journal, sid, size, kind, offset, PAGE_SIZE if page is not None else None, source_ids)
    hand = doc.get('replay', {}).get('swing_options', {}).get('dominant_hand', 'right')
    models = {k: v.get('sha256') for k, v in session.get('models', {}).items() if isinstance(v, dict)}
    binding = dict(manifest=sha256_file(manifest), frame_journal=frame_digest, event_snapshot=event_digest,
                   video=video_digest, video_role=video_role, models=models,
                   camera=(session.get('camera_geometry') or {}).get('sha256'))
    meta = dict(session_id=sid, stream_id=session.get('stream_id'), size=size, source_kind=kind,
                recorded_at=(capture.get('recording_clock') or {}).get('recorded_at'), fps=capture.get('fps'),
                hand=hand, hashes=binding, total=total, offset=offset, page=page, page_size=PAGE_SIZE,
                events=[e for e in events if e['end_frame'] >= rows[0]['frame_id']
                        and e['start_frame'] <= rows[-1]['frame_id']])
    return meta, rows, session, camera, video
