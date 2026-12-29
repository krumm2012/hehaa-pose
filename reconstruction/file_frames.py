"""Read-only source-frame review of a pinned 3D analysis.

Native event windows, hip-relative poses and a calibrated session live in
different coordinate systems. They remain separate through serialization.
"""
import argparse
from contextlib import redirect_stdout
import csv
import math
import os
from pathlib import Path
import sys

from .file_motion import load_result, read_json, digest

LABELS = '左肩 右肩 左肘 右肘 左腕 右腕 左髋 右髋 左膝 右膝 左踝 右踝'.split()


def _xyz(p):
    return isinstance(p, (list, tuple)) and len(p) == 3 and all(
        type(x) in (int, float) and math.isfinite(x) for x in p)


def _points(values):
    from .window_fit import NAMES
    return {name: p for name, p in zip(NAMES, values) if p is not None}


def _observations(lines, meta, flags, dual):
    import numpy as np
    from .window_fit import NAMES, TORSO
    fid, seconds = int(lines[0][0]), float(lines[0][1])
    if (not math.isfinite(seconds) or seconds < 0 or len(lines) != 12 or
            any(len(row) != 13 or int(row[0]) != fid or float(row[1]) != seconds or row[2] != LABELS[j]
                for j, row in enumerate(lines))):
        raise ValueError('逐帧关节或原片时间无效')
    a = np.array([[float(x) if x else np.nan for x in row[3:12]] for row in lines])
    front_ok = np.isfinite(a[:, :3]).all(1) & (a[:, 2] > .36)
    valid = front_ok & np.isfinite(a).all(1) & (a[:, 8] > .48)
    blocked = []
    for flag in flags:
        side = ('左', '右').index(flag['side'])
        for j in [side+2, side+4]:
            valid[j] = False
            if flag['drop2d']:
                front_ok[j] = False
                blocked.append(NAMES[j])
    for j in range(2):
        valid[2+j] &= valid[j]
        valid[4+j] &= valid[2+j]
    if not valid[list(TORSO)].all():
        valid[:] = False
    relative = a[:, 5:8] - a[6:8, 5:8].mean(0)
    pts = seconds if meta['pts'] else None
    source = dict(schema_version='tennis.source-time.v1', source_frame_id=fid, source_kind='video_file',
                  timestamp_seconds=seconds, exposure_time_verified=False,
                  basis='media_pts' if meta['pts'] else 'nominal_fps',
                  provider='ffprobe_relative_pts' if meta['pts'] else 'frame_index_over_fps',
                  quality='reported' if meta['pts'] else 'estimated')
    return dict(frame_id=fid, pts=pts, seconds=seconds, source_time=source,
                front=[p[:2].tolist() if ok else None for p, ok in zip(a, front_ok)],
                relative=[p.tolist() if ok else None for p, ok in zip(relative, valid)],
                score=[float(p[2]) if ok else 0. for p, ok in zip(a, front_ok)],
                flags=flags, blocked=blocked, dual=fid in dual)


def _screen_limbs(rows):
    """Apply the reference solver's segment ratios to the out-of-window preview."""
    import numpy as np
    x = np.array([[[np.nan]*3 if p is None else p for p in row['relative']] for row in rows])
    norms = np.linalg.norm(x[:, :2].mean(1)-x[:, 6:8].mean(1), axis=1)
    scales = norms[np.isfinite(norms) & (norms > .1)]
    if len(scales) < 3:
        for row in rows:
            row['relative'] = [None]*12
        return
    scale = np.median(scales)
    for j in (0, 1):
        for a, b, limit in [(j, j+2, 1.18), (j+2, j+4, 1.15),
                            (6+j, 8+j, 1.55), (8+j, 10+j, 1.55)]:
            length = np.linalg.norm(x[:, a]-x[:, b], axis=1)
            bad = ~np.isfinite(length) | (length < .12*scale) | (length > limit*scale)
            x[bad, b] = np.nan
            for i in np.flatnonzero(bad):
                rows[i]['relative'][b] = None


def read_rows(directory, document, page):
    from image_motion_measurements import source_intervals, NEIGHBORS_PER_SIDE
    from .evidence import PAGE_SIZE
    meta = document['meta']
    step = meta['step']
    total = len(range(0, meta['frames'], step))
    if type(page) is not int or page < 0 or page*PAGE_SIZE >= total:
        raise ValueError('没有这一页原片观测')
    start, stop = page*PAGE_SIZE, min(total, (page+1)*PAGE_SIZE)
    lo, hi = max(0, start-NEIGHBORS_PER_SIDE-1), min(total, stop+NEIGHBORS_PER_SIDE)
    flags, dual = {}, set()
    for flag in meta.get('armQC', []):
        flags.setdefault(flag['frame'], []).append(flag)
    for e in document['events']:
        if e['review'] and any(name in e['label'] for name in ('双反', '双手反拍', '双手正拍')):
            dual.update(e['frame']+k*step for k in range(-2, 3))
    cuts = set(meta.get('cuts', []))
    rows = []
    with (directory/'逐帧观测.csv').open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        next(reader, None)
        for i in range(hi):
            lines = [next(reader, None) for _ in LABELS]
            if not all(lines) or int(lines[0][0]) != i*step:
                raise ValueError('缺少连续的源帧身份')
            if i >= lo:
                row = _observations(lines, meta, flags.get(i*step, []), dual)
                row['cut'] = i in cuts
                rows.append(row)
        if hi == total and next(reader, None) is not None:
            raise ValueError('观测数量与原片不符')
    for row, interval in zip(rows, source_intervals(rows, stride=step)):
        reason = ('scene_cut' if row['cut'] else interval['reason'] if row['pts'] is not None
                  else 'no_reported_pts')
        row.update(continuous=not reason, interval_reason=reason)
    rows = rows[start-lo:stop-lo]
    boundaries = [0] + [i for i, row in enumerate(rows) if i and row['cut']] + [len(rows)]
    for first, last in zip(boundaries, boundaries[1:]):
        _screen_limbs(rows[first:last])
    return rows, total


def _projection(segment, points, mirror, size):
    """Diagnostic projection to *raw* source pixels, including radial distortion."""
    import numpy as np
    if not points or not segment or not all(k in segment for k in ('principal', 'focal', 'vp', 'vertical', 'distance')):
        return {}

    def unit(a):
        return a / np.linalg.norm(a)

    c, f = np.array(segment['principal']), segment['focal']
    if c[0] <= 0 or f <= 0:
        return {}
    n = unit(np.r_[(segment['vp']-c)/f, 1.])
    v = unit(np.r_[(segment['vertical']-c)/f, 1.])
    x = unit(np.cross(v if v[1] >= 0 else -v, n))
    xyz = np.array(list(points.values()), dtype=float)
    if mirror:
        xyz[:, 2] = 2*segment['distance']-xyz[:, 2]
    rays = xyz @ np.stack([x, np.cross(n, x), n])
    delta = f*rays[:, :2]/np.maximum(1e-8, rays[:, 2:])
    k = segment.get('lens', 0.)*np.sum(delta**2, axis=1, keepdims=True)/(2*c[0])**2
    factor = np.ones_like(k)
    for _ in range(6):
        factor -= (factor*(1+k*factor**2)-1)/np.maximum(.1, 1+3*k*factor**2)
    uv = c+factor*delta
    return {name: p.tolist() for name, p, ray in zip(points, uv, rays)
            if ray[2] > 0 and 0 <= p[0] < size[0] and 0 <= p[1] < size[1]}


def _racket(row, side, transform):
    import numpy as np
    if not row or not all(_xyz(row.get(key)) for key in ('butt', 'tip', 'center', 'edge')):
        return None
    butt, tip, center, edge = [np.array(row[key]) for key in ('butt', 'tip', 'center', 'edge')]
    samples = [butt, butt+.10*(tip-butt), butt+.46*(tip-butt), center, tip, 2*center-edge, edge]
    return dict(points=[transform(p) for p in samples], wrist='right_wrist' if side == 1 else 'left_wrist',
                mode='fitted', mirror=_xyz((row.get('mirror') or [])[:3]), grip_gap_m=None)


def _windows(document, rows, size):
    segments = (document['meta'].get('geometry') or {}).get('segments', [])
    windows, priority = {}, {}
    use = {row['frame_id']: row for row in rows}
    for e in document['events']:
        m, space = e['motion'], e['spatial']
        if m['mode'] == 'none':
            continue
        metric = m['mode'] == 'metric'
        segment = next((g for g in segments if g['start'] <= e['frame'] <= g['end']), {})
        floor = segment.get('floorY') if metric else None
        if metric and floor is None:
            feet = [p[1] for points in m['x'] for p in points[10:12] if _xyz(p)]
            hips = [p[1] for points in m['x'] for p in points[6:8] if _xyz(p)]
            floor = max(feet)+.085 if feet else (max(hips)+.9 if hips else 0.)
        rackets = {r['frame']: r for r in space.get('racket', [])}
        for i, fid in enumerate(m['ids']):
            rank = (not metric, abs(fid-e['frame']))
            if fid not in use or (fid in priority and priority[fid] <= rank):
                continue
            priority[fid] = rank
            native = _points([p if _xyz(p) else None for p in m['x'][i]])
            # Display axis order is +X right, +Y towards the camera, +Z down.
            def display(p):
                return [p[0], -p[2], p[1]-(floor if metric else .9)]
            item = dict(mode=m['mode'], event=e['frame'], temporal=m['temporal'], grip=m['grip'],
                        joints={name: display(p) for name, p in native.items()},
                        continuous=use[fid]['continuous'] and i > 0 and i-1 not in m.get('breaks', []),
                        floor_calibrated=metric and segment.get('floorY') is not None)
            if metric:
                item['projection'] = {view: _projection(segment, native, view == 'back', size)
                                      for view in ('front', 'back')}
                item['racket'] = _racket(rackets.get(fid), space.get('gripSide'), display)
            windows[fid] = item
    return windows

def _session_layer(session, meta, rows, frames, settings, panel_root):
    from .evidence import load_bundle
    from .window_fit import fit_session, NAMES
    from .replay import build_loaded
    indices = {row['frame_id']: i for i, row in enumerate(rows)}
    bundle = load_bundle(session, panel_root=panel_root, source_ids=set(indices))
    camera = bundle[3]
    if (bundle[0]['hashes']['video'] != settings['source'] or bundle[0]['size'] != meta['size']
            or bundle[0]['source_kind'] != 'video_file'):
        raise ValueError('场次与原片不匹配')
    if camera is None:
        return dict(reason='本场缺少有效的冻结机位，仅提供原片独立求解')
    if not any(row['pts'] is not None for row in rows):
        return dict(reason='原片没有可核验的源时间，未关联场次')
    hand = settings['hand'] if settings['hand'] != 'auto' else bundle[0]['hand']
    bundle[0]['hand'] = hand
    strict = build_loaded(bundle, settings['racket_inch']*.0254, include_images=False)
    audit = strict['meta']['geometry']
    if audit.get('reason'):
        return dict(reason='本场机位与人体观测未通过几何检查')
    points = strict['frames']
    priors = [rows[indices[f['frame_id']]] for f in points]
    if any(f['pts'] is None or row['pts'] is None or abs(f['pts']-row['pts']) > .001
           for f, row in zip(points, priors)):
        raise ValueError('场次与原片的源时间不匹配')
    solved = fit_session(camera, points, priors, audit.get('bone_priors_m', {}), hand)
    for i, f in enumerate(points):
        item = frames[indices[f['frame_id']]]
        anchors = {name: v for name, v in f['joints'].items() if name in NAMES and name not in f['estimated']}
        item['stereo'] = dict(joints=anchors, continuous=f['continuous'] and item['continuous'])
        item['session_observations'] = {v: {n: p for n, p in f['body'][v].items() if n in NAMES}
                                        for v in ('front', 'back')}
        item['body']['back'] = item['session_observations']['back']
        if solved:
            layer = solved['frames'][i]
            layer['continuous'] = item['stereo']['continuous']
            item['session'] = layer
        for field in ('session', 'stereo'):
            if field not in item or not item[field]['joints']:
                continue
            js = item[field]['joints']
            item[field]['projection'] = {view: dict(zip(js, camera.project(list(js.values()), n)))
                                          for n, view in enumerate(('front', 'back'))}
    return dict(reason=None if solved else '镜面与单目有效观测不足，保留会话双目对照',
                hand=hand, matched=len(points), hashes=bundle[0]['hashes'],
                policy=solved['policy'] if solved else None, counts=solved['counts'] if solved else {},
                baseline=strict['meta']['summary'], pose_review=strict['meta']['pose_review'].get('mode'))


def build(video, directory, page=0, *, session=None, panel_root=None, include_images=True):
    from .evidence import PAGE_SIZE
    from .preview import previews
    video, directory = Path(video), Path(directory)
    source = digest(video)
    result = load_result(directory, source)
    doc = read_json(directory/'分析.json')
    if doc['meta']['source'] != source:
        raise ValueError('报告与视频源不符')
    rows, total = read_rows(directory, doc, page)
    summary = result['summary']
    meta = dict(size=summary['size'], hand=result['recipe']['hand'], source_kind='video_file',
                hashes=dict(video=source), key=result['key'], step=summary['step'], fps=summary['fps'],
                page=page, page_size=PAGE_SIZE, total=total, offset=page*PAGE_SIZE, pts=summary['pts'],
                solver=result['recipe']['solver'], input_report=result['hashes']['分析.json'],
                coordinates=dict(image='original_pixels', window_metric='x_right_y_toward_camera_z_down_m',
                                 relative='hip_relative_display_only_x_right_y_toward_camera_z_down',
                                 session='A_origin_X_AB_Y_toward_camera_Z_down_m'),
                coach_eligible=False, accuracy_validated=False, exposure_time_verified=False)
    windows = _windows(doc, rows, meta['size'])
    frames = []
    for row in rows:
        f = {k: row[k] for k in ('frame_id', 'pts', 'seconds', 'source_time', 'flags',
                                  'continuous', 'interval_reason', 'cut')}
        window = windows.get(f['frame_id'])
        f.update(body=dict(front=_points(row['front']), back={}), observations=dict(front={}, back={}),
                 relative=dict(joints={name: [p[0], -p[2], p[1]-.9]
                                       for name, p in _points(row['relative']).items()},
                               continuous=row['continuous']), window=window)
        if window:
            f['observations'] = window.get('projection', f['observations'])
        frames.append(f)
    if session:
        # A failed session binding must never contaminate the independent file solve.
        try:
            meta['session'] = _session_layer(session, meta, rows, frames, result['recipe'], panel_root)
        except (KeyError, ValueError, OSError, TypeError, ArithmeticError, IndexError, AttributeError):
            meta['session'] = dict(reason='本场观测、标定或源时间无法匹配，未加载场次层')
            for f in frames:
                f['body']['back'] = {}
                for field in ('session', 'stereo', 'session_observations'):
                    f.pop(field, None)
    images = previews(video, meta, frames) if include_images else []
    for f in frames:
        f.pop('observations')
    return dict(schema='tennis.file-motion-frames.v1', meta=meta, frames=frames, images=images)


def main():
    from .__main__ import ROOT, dumps
    parser = argparse.ArgumentParser(description='按原片源帧对照本地三维结果')
    parser.add_argument('video', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('--page', type=int, default=0)
    parser.add_argument('--session', type=Path)
    parser.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)
    options = parser.parse_args()
    os.nice(10)
    for name in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    try:
        with redirect_stdout(sys.stderr):
            import cv2
            cv2.setNumThreads(1)
            report = build(options.video, options.result, options.page, session=options.session,
                           panel_root=ROOT if options.panel else None, include_images=options.panel)
        sys.stdout.buffer.write(dumps(report).encode('utf-8'))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as exc:
        print(str(exc) if type(exc) is ValueError else '无法核验原片或三维观测', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
