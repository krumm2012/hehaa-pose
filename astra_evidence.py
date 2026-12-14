"""Source-bound, time ordered visual evidence for offline Astra review."""
import base64
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from manual_annotation_contract import require_manual_frame_id
from manual_review_workflow import (_load_json, _load_jsonl, _sha256_json, discover_session_paths,
                                    AUTO_REVIEW_MIN_CONTACT_SCORE, AUTO_REVIEW_MAX_CONTACT_OFFSET)
from swing_motion_features import extract_motion_features
from swing_event_segmenter import motion_energy_by_frame
from camera_geometry import geometry_sha256


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def manifest_path(directory):
    manifests = list(directory.glob('*_evidence_manifest.json'))
    if len(manifests) != 1:
        raise ValueError('需要一份已完成的录像证据清单')
    return manifests[0]


LIVE_REVIEW_REASON = '直播回放仅供本机查看。Astra 复核需要上传带原始时间戳的录像并绑定拍摄机位。'


def check_session_identity(directory, manifest, session):
    recorded = manifest.get('session') or {}
    capture = manifest.get('capture') or {}
    if (not session.get('source') or session.get('session_id') != directory.name
            or recorded.get('session_id') != directory.name
            or recorded.get('source') != session['source']
            or capture.get('source', session['source']) != session['source']):
        raise ValueError('录像证据清单与事件的会话来源不一致')
    if (recorded.get('camera_geometry') != session.get('camera_geometry')
            or recorded.get('stream_id') != session.get('stream_id')):
        raise ValueError('录像证据清单与事件的机位或标定版本不一致')


def upload_video(directory, manifest, session):
    """Cheap eligibility check. read_session still verifies all digests and the source clock."""
    check_session_identity(directory, manifest, session)
    if (manifest.get('capture') or {}).get('source_kind') == 'stream':
        raise ValueError(LIVE_REVIEW_REASON)
    if manifest.get('status') != 'completed':
        raise ValueError('本地录像分析尚未完成，请使用已完整分析的原片')
    if not geometry_key(manifest):
        raise ValueError('机位未匹配或标定版本不一致，请绑定真实拍摄机位后重新分析')
    # Only the selected panel upload can leave the workstation. Never follow arbitrary paths.
    uploads = directory.parents[2] / 'control_uploads'
    video = Path(session['source']).resolve()
    if (video.parent != uploads.resolve() or not video.is_file()
            or sum(a.get('role') == 'source_video' for a in manifest['artifacts']) != 1):
        raise ValueError('仅支持控制台上传且保留原片的本地录像')
    return video


def read_session(directory):
    paths = discover_session_paths(directory)
    manifest = _load_json(manifest_path(directory))
    doc = _load_json(paths['events'])
    video = upload_video(directory, manifest, doc['session'])
    checks = {'source_video': video, 'frame_journal': paths['frames'], 'event_snapshot': paths['events']}
    for role, path in checks.items():
        items = [a for a in manifest['artifacts'] if a.get('role') == role]
        if len(items) != 1 or items[0].get('sha256') != digest(path):
            raise ValueError('原片、逐帧日志或事件与证据清单不匹配')
    records = _load_jsonl(paths['frames'])
    times = reported_timeline(records, directory.name)
    return paths, doc, records, manifest, times, video


def reported_timeline(records, session_id):
    """Only reported, strictly ordered source frames are usable for time comparisons."""
    times = {}
    for r in records:
        fid = require_manual_frame_id(r['frame_id'])
        st = r.get('source_time') or {}
        pts = st.get('timestamp_seconds')
        if (r.get('session_id') != session_id or require_manual_frame_id(st.get('source_frame_id')) != fid
                or st.get('basis') != 'media_pts' or st.get('quality') != 'reported'
                or type(pts) not in (int, float) or not math.isfinite(pts) or pts < 0
                or times and (fid <= last or pts <= times[last])):
            raise ValueError('需要同一会话、严格递增的源帧号和原片 PTS')
        times[fid] = pts
        last = fid
    if not times:
        raise ValueError('缺少逐帧观测')
    return times


def geometry_key(manifest):
    session = manifest['session']
    geometry = session.get('camera_geometry')
    roi = manifest['capture'].get('roi') or {}
    if not (roi.get('enabled') and roi.get('matched') and roi.get('points') and roi.get('stream_id')
            and roi['stream_id'] == session.get('stream_id')):
        return None
    if geometry:
        if (geometry.get('status') != 'resolved' or geometry.get('stream_id') != roi['stream_id']
                or geometry.get('frame_size') != roi.get('frame_size')
                or geometry.get('roi', {}).get('points_px') != roi['points']
                or geometry.get('sha256') != geometry_sha256({k:v for k,v in geometry.items() if k != 'sha256'})):
            return None
        return geometry['sha256']
    # Older panel sessions retain the applied stream-specific crop and mirror polygon.
    if not (roi.get('mirror_view') or {}).get('polygon'):
        return None
    return 'legacy-' + _sha256_json({k: roi.get(k) for k in (
        'stream_id', 'frame_size', 'points', 'mirror_view', 'front_view', 'exclusion_polygons')})


def _supports_contact(f, record):
    ball = record.get('ball_observation') or {}
    return (ball.get('measurement_eligible') is True and ball.get('observed') is True
            and ball.get('source_frame_id') == f['frame_id'] and f.get('ball_racket_distance') is not None
            and (f.get('contact_score') or 0) >= AUTO_REVIEW_MIN_CONTACT_SCORE
            and f.get('has_pose') and f.get('has_racket') and f.get('racket_center_source') == 'detected'
            and not ball.get('is_recovered'))


def cases_for(doc, records, times):
    """Offer only observed local anchors, plus motion-supported unassigned peaks for missed swings."""
    features = extract_motion_features(records, dominant_hand=(doc.get('summary', {}).get('thresholds') or {}).get('dominant_hand', 'right'))
    energy = motion_energy_by_frame(features)
    by_id = {f['frame_id']: f for f in features}
    contacts = {f['frame_id'] for f, r in zip(features, records) if _supports_contact(f, r)}
    cases = []
    ids = list(times)
    assigned = set()
    for e in doc['events']:
        a, c, b = [require_manual_frame_id(e.get(k + '_frame')) for k in ('start', 'contact', 'end')]
        if not (a <= c <= b and all(i in times for i in (a, c, b))):
            raise ValueError('原始事件缺少可定位的源帧，请先人工复核')
        assigned.update(i for i in ids if a <= i <= b)
        cases.append((require_manual_frame_id(e['event_id']), a, c, b, e['stroke_type']))
    if len(set(c[0] for c in cases)) != len(cases):
        raise ValueError('重复事件编号')
    for c in sorted(contacts - assigned, key=lambda i: -by_id[i]['contact_score']):
        if any(abs(times[c] - times[old[2]]) < .5 for old in cases):
            continue
        window = [i for i in ids if i not in assigned and -.5 <= times[i] - times[c] <= .45]
        if len(window) < 6 or not any(energy[i] >= 6 for i in window):
            continue
        if not window[0] < c < window[-1] or any(window[0] < i < window[-1] for i in assigned):
            continue
        cases.append((None, window[0], c, window[-1], 'Unclear'))
        assigned.update(window)
    result = []
    for index, (eid, a, c, b, stroke) in enumerate(sorted(cases, key=lambda x: x[1]), 1):
        inside = [i for i in ids if a <= i <= b]
        possible = sorted(i for i in contacts if a <= i <= b and abs(i - c) <= AUTO_REVIEW_MAX_CONTACT_OFFSET)
        # Include the entire preparation and follow-through as well as dense contact neighbors.
        visible = {inside[round(x)] for x in np.linspace(0, len(inside) - 1, 9)}
        visible.update(i for i in inside if abs(i - c) <= 3)
        visible.update(possible)
        threshold = max(4.5, max(energy[j] for j in inside) * .22)
        active = [i for i in inside if energy[i] >= threshold]
        starts, ends = {a}, {b}
        if active:
            starts.add(max(a, active[0] - 3) if max(a, active[0] - 3) in times else a)
            ends.add(min(b, active[-1] + 3) if min(b, active[-1] + 3) in times else b)
        visible.update(starts | ends)
        result.append({'case': index, 'source_event_id': eid, 'original': [a, c, b], 'stroke': stroke,
                       'starts': sorted(x for x in starts if x <= c), 'ends': sorted(x for x in ends if x >= c),
                       'candidates': possible, 'frames': sorted(visible),
                       'motion': bool(active), 'missing_candidate': eid is None})
    return result


def frame_fact(record, pts):
    fid = record['frame_id']
    def point(p):
        if (p and p.get('observed') is True and p.get('source_frame_id') == fid
                and not p.get('is_recovered') and not p.get('recovered_from_mirror') and (p.get('confidence') or 0) >= .5):
            return [round(p['x'], 1), round(p['y'], 1)]
    pose = (record.get('kinematic_views') or {}).get('front') or {}
    racket = record.get('racket_pose') or {}
    index = ((record.get('joint_racket_2d_live') or {}).get('assignment') or {}).get('candidate_index')
    candidates = racket.get('candidates') or []
    points = {}
    if (racket.get('status') == 'observed' and racket.get('frame_id') == fid
            and type(index) is int and 0 <= index < len(candidates)):
        points = candidates[index].get('keypoints') or {}
    ball = record.get('ball_observation') or {}
    return {'frame': fid, 'pts': round(pts, 6),
            'ball': ball.get('position') if ball.get('measurement_eligible') and ball.get('source_frame_id') == fid else None,
            'joints': {k: point(p) for k, p in pose.items() if k.endswith(('shoulder', 'hip', 'wrist', 'elbow', 'ankle'))},
            'racket_candidate': {k: point(p) for k, p in points.items()}}


def _tile(frame, roi, record):
    h, w = frame.shape[:2]
    # Hide the front face where keypoints locate it. No sound, paths, names or metadata.
    pose = record.get('pose') or {}
    nose = pose.get('nose')
    if nose:
        cv2.circle(frame, (round(nose[0]), round(nose[1])), max(12, h // 24), (75, 75, 75), -1)
    poly = roi.get('points') or []
    if not poly or roi.get('frame_size') != [w, h]:
        raise ValueError('原片与当前会话的标定尺寸不匹配')
    left, right = min(p[0] for p in poly), max(p[0] for p in poly)
    top = min(p[1] for p in poly)
    front = frame[max(0, int(top - .20 * h)):, max(0, int(left - w * .03)):min(w, int(right + w * .03))]
    mirror = roi.get('mirror_view') or {}
    bounds = mirror.get('reflection_roi')
    def fit(image, width, height):
        if not image.size:
            raise ValueError('标定区域为空')
        scale = min(width / image.shape[1], height / image.shape[0])
        reduced = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:reduced.shape[0], :reduced.shape[1]] = reduced
        return panel
    parts = [fit(front, 512, 360)]
    if mirror.get('enabled') and bounds:
        x, y, x2, y2 = bounds
        back = frame[int(y*h):int(y2*h), int(x*w):int(x2*w)]
        if mirror.get('horizontal_flip'):
            back = cv2.flip(back, 1)
        parts.append(fit(back, 280, 360))
    return np.hstack(parts)


def visual_evidence(video, records, times, manifest, wanted):
    """Decode sequentially. Never equate frame/FPS with media time or silently borrow a frame."""
    rows = {r['frame_id']: r for r in records}
    cap = cv2.VideoCapture(str(video))
    try:
        tiles = {}
        for i in range(max(wanted) + 1):
            if not cap.grab():
                raise ValueError('原片在证据帧之前结束')
            if i not in wanted:
                continue
            ok, frame = cap.retrieve()
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or not math.isfinite(pts) or abs(times[i] - pts) > .001:
                raise ValueError('原片源帧与日志时间不一致')
            tile = _tile(frame, manifest['capture']['roi'], rows[i])
            cv2.putText(tile, 'F%d  %.3fs' % (i, pts), (6, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (30, 245, 255), 2, cv2.LINE_AA)
            ok, jpeg = cv2.imencode('.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 89])
            if not ok:
                raise ValueError('证据帧编码失败')
            tiles[i] = (f'F{i} PTS {pts:.6f}', base64.b64encode(jpeg).decode('ascii'))
        return tiles
    finally:
        cap.release()
