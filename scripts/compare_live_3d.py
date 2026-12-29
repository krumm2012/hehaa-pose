"""Audit matched preview-off/on local runs and replay the causal geometry, without inference."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pipeline.live_3d import SCHEMA
from pipeline.live_skeleton import LiveSkeleton
from reconstruction.body import _pairs, SCENE_LIMIT
from reconstruction.evidence import load_bundle
from reconstruction.observations import JOINTS, VIEWS, points


def percentiles(values):
    return dict(zip(('p50', 'p95', 'p99'), np.percentile(values, [50, 95, 99]).round(3).tolist()))


def geometry(rows, session, hand, *, stress=False):
    """One ordered pass. Inject errors only into independent copies of qualified pairs."""
    size = session['camera_geometry']['frame_size']
    model = LiveSkeleton(session, size)
    if not model.camera:
        raise ValueError('需要已绑定镜面区域的机位快照')
    counts = Counter()
    reasons = Counter()
    frames = []
    other = 'left' if hand == 'right' else 'right'
    wrist = hand+'_wrist'
    arm = {hand+'_'+k for k in ('shoulder', 'elbow', 'wrist')}
    for row in rows:
        live = model.update(row)
        frames.append(live)
        joints = live['joints']
        counts['frames'] += 1
        counts['usable'] += bool(joints)
        counts['arm'] += arm <= joints.keys()
        if live['reason']:
            reasons[live['reason']] += 1
        if not stress:
            continue
        fid, pose = row['frame_id'], row.get('pose_observations') or {}
        if row.get('pose_observation_coordinate_space') != 'original_source_pixels':
            continue
        body = {v: points(pose.get(v), JOINTS, fid, size)[0] for v in VIEWS}
        probe = dict(body=body)
        raw = _pairs(model.camera, probe)
        if probe['anchor_px'] is None or probe['anchor_px'] > SCENE_LIMIT*model.camera.scale:
            continue
        counts['raw_geometry'] += 1
        counts['raw_arm'] += arm <= raw.keys()
        if joints:
            # Isolate same-exposure rejection without temporal assistance.
            shifted = {k: dict(pose['back'][k], x=xy[0]+60*model.camera.scale)
                       for k, xy in body['back'].items()}
            modified = dict(row, pose_observations=dict(pose, back=shifted))
            counts['shift_tested'] += 1
            counts['shift_visible'] += bool(LiveSkeleton(session, size).update(modified)['joints'])
        if not (arm | {other+'_elbow', other+'_wrist'}) <= raw.keys():
            continue
        swapped = dict(pose['back'])
        for name in ('elbow', 'wrist'):
            a, b = hand+'_'+name, other+'_'+name
            swapped[a], swapped[b] = swapped[b], swapped[a]
        modified = dict(row, pose_observations=dict(pose, back=swapped))
        altered = dict(body, back=points(swapped, JOINTS, fid, size)[0])
        counts['swap_tested'] += 1
        counts['swap_original_arm'] += arm <= joints.keys()
        counts['swap_raw_wrist'] += wrist in _pairs(model.camera, dict(body=altered))
        counts['swap_visible_wrist'] += wrist in LiveSkeleton(session, size).update(modified)['joints']
    return dict(counts=counts, fallback=reasons), frames


def mixed_views(first, second):
    """Controlled substitution, both directions. No true multi-person labels."""
    a, b = (load_bundle(p) for p in (first, second))
    if (a[0]['hashes']['video'] == b[0]['hashes']['video']
            or not a[3] or a[0]['hashes']['camera'] != b[0]['hashes']['camera']
            or a[2]['models']['pose'] != b[2]['models']['pose']
            or [r['frame_id'] for r in a[1]] != [r['frame_id'] for r in b[1]]):
        raise ValueError('请使用同一机位、姿态模型和源帧编号范围的两段不同录像')
    valid = []
    for meta, rows, session, _, _ in (a, b):
        live = LiveSkeleton(session, meta['size'])
        valid.append([bool(live.update(row)['joints']) for row in rows])
    result = {}
    for span in (1, 5):
        counts = Counter()
        for primary, donor in ((a,b), (b,a)):
            meta, rows, session, _, _ = primary
            live = LiveSkeleton(session, meta['size'])
            for start in range(0, len(rows), span):
                # Each block begins with at most one authentic preceding pair.
                live.reset()
                if start:
                    live.update(rows[start-1])
                for i in range(start, min(len(rows), start+span)):
                    row = rows[i]
                    views = dict(row.get('pose_observations') or {})
                    views['back'] = (donor[1][i].get('pose_observations') or {}).get('back')
                    frame = live.update(dict(row, pose_observations=views))
                    if valid[0][i] and valid[1][i]:
                        counts['tested'] += 1
                        counts['visible'] += bool(frame['joints'])
                        counts['visible_arm'] += meta['hand']+'_wrist' in frame['joints']
        result[str(span)] = counts
    return result


_ASYNC_CARDS = ('coach', 'telemetry_card')


def _frame_data(row):
    # Preserve all source clocks and model outputs. The async HUD is compared
    # separately because a completed event can be published between draws.
    ignore = {'session_id', 'timing', 'reader_schedule_lag_ms', 'inference_stage_ms',
              'render_stage_ms', 'output_stage_ms', 'pipeline_queue_depth'}
    result = {k:v for k, v in row.items() if k not in ignore}
    if isinstance(row.get('racket_pose'), dict):
        result['racket_pose'] = {k:v for k, v in row['racket_pose'].items() if k != 'timing'}
    if isinstance(row.get('render_features'), dict):
        result['render_features'] = {k:v for k, v in row['render_features'].items() if k not in _ASYNC_CARDS}
    return result


def _card_changes(old, new):
    def flags(row):
        return {k: v for k, v in (row.get('render_features') or {}).items() if k in _ASYNC_CARDS}

    return [dict(frame_id=a['frame_id'], off=flags(a), on=flags(b))
            for a, b in zip(old, new) if flags(a) != flags(b)]


def _event_data(events):
    ignored = {'session_id', 'timing', 'clip_path', 'impact_freeze_path', 'snapshots'}
    return [{k:v for k, v in event.items() if k not in ignored} for event in events]


def _one(directory, pattern):
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'需要唯一的 {pattern} 文件')
    return matches[0]


def _run(manifest, enabled):
    path = Path(manifest)
    if path.is_dir():
        path = _one(path, '*_evidence_manifest.json')
    meta, rows, session, _, _ = load_bundle(path)
    doc = json.loads(path.read_text())
    capture = doc['capture']
    if meta['source_kind'] != 'video_file' or len(rows) < 2:
        raise ValueError('对照需要至少两帧且来源为同一录像')
    event_path = next(a['path'] for a in doc['artifacts'] if a['role'] == 'event_snapshot')
    events = json.loads((path.parent/event_path).read_text())['events']
    ids = [r['frame_id'] for r in rows]
    if ids != list(range(len(rows))) or capture['dropped_stale_frames']:
        raise ValueError('源帧有缺口，不可作为无丢帧对照')
    elapsed = rows[-1]['timing']['analysis_completed_at_unix_ns']-rows[0]['timing']['analysis_completed_at_unix_ns']
    result = dict(frames=len(rows), analysis_fps=round((len(rows)-1)*1e9/elapsed, 4),
                  contacts=[e['contact_frame'] for e in events if not e['is_shadow_swing']])
    for key in ('capture_to_analysis_ms','capture_to_output_submit_ms','capture_to_inference_start_ms',
                'inference_to_analysis_start_ms'):
        result[key] = percentiles([r['timing'][key] for r in rows])
    display = [json.loads(x) for x in _one(path.parent, '*_display.jsonl').read_text().splitlines()]
    if ids != [d['frame_id'] for d in display]:
        raise ValueError('显示帧与分析帧未完整对齐')
    result['capture_to_display_return_ms'] = percentiles([
        (d['display_returned_at_unix_ns']-r['timing']['captured_at_unix_ns'])/1e6
        for r, d in zip(rows, display)])
    snapshots = list(path.parent.glob('*_3d_latest.json'))
    if len(snapshots) != int(enabled):
        raise ValueError('三维开关与最新快照不一致')
    if enabled:
        latest = json.loads(snapshots[0].read_text())
        if (latest['schema'] != SCHEMA or latest['session_id'] != meta['session_id']
                or latest['geometry_sha256'] != meta['hashes']['camera']
                or latest['source_frame_size'] != meta['size']
                or latest['frame_id'] != ids[-1] or latest['stats']['submitted'] != len(rows)):
            raise ValueError('三维快照没有到达本场最后一帧')
        result['preview'] = latest['stats']
    identity = {k:capture[k] for k in ('processing_mode','inference_schedule','racket_pose_mode',
                                       'racket_ipc','fps','output_fps','resolution','drop_stale_frames')}
    identity.update(video=meta['hashes']['video'], camera=meta['hashes']['camera'], hand=meta['hand'],
                    models=session['models'], replay=doc['replay'])
    return identity, rows, session, _event_data(events), result


def compare(off, on):
    config, old, _, before, left = _run(off, False)
    current, new, session, after, right = _run(on, True)
    if config != current:
        raise ValueError('录像、机位、模型或运行参数不同，不能对照')
    if len(old) != len(new) or any(_frame_data(a) != _frame_data(b) for a, b in zip(old, new)):
        raise ValueError('检测、源时间或主分析输出发生变化')
    if before != after:
        raise ValueError('事件、评分或教练建议发生变化')
    report, frames = geometry(new, session, current['hand'])
    contacts = set(right['contacts'])
    report['contact_arm'] = {str(p['frame_id']):current['hand']+'_wrist' in p['joints']
                             for p in frames if p['frame_id'] in contacts}
    return dict(video=config['video'], camera=config['camera'], model=config['models']['pose'],
                source_fps=config['fps'], mode=config['processing_mode'], off=left, on=right,
                same_analysis_data=True, same_event_data=True, card_changes=_card_changes(old, new),
                causal_replay=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=2, action='append', metavar=('OFF','ON'),
                        help='两次工作台运行的会话目录或证据清单')
    parser.add_argument('--stress', action='append', metavar='BUNDLE', help='用冻结观测做镜面错配试验')
    parser.add_argument('--mix', nargs=2, action='append', metavar=('A', 'B'), help='短时互换两段录像的镜像')
    args = parser.parse_args()
    if not (args.pair or args.stress or args.mix):
        parser.error('请提供 --pair、--stress 或 --mix')
    result = dict(pairs=[compare(*pair) for pair in args.pair or []], stress=[],
                  mixed_views=[mixed_views(*pair) for pair in args.mix or []])
    for src in args.stress or []:
        meta, rows, session, _, _ = load_bundle(src)
        report, _ = geometry(rows, session, meta['hand'], stress=True)
        result['stress'].append(dict(report, video=meta['hashes']['video']))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
