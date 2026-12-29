"""Compare offline pose policies on identical sealed exposures."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

from reconstruction import STANDARD_POSE_MODES as MODES
from reconstruction.observations import adjacent
from reconstruction.pose_review import coverage, quality

ROOT = Path(__file__).resolve().parents[1]
ARM_MODES = ('cascade', 'arm')


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _assert(condition, problem):
    if not condition:
        raise ValueError(problem)


def _distribution(values):
    values = list(values)
    return dict(n=len(values), median=median(values) if values else None,
                p95=float(np.percentile(values, 95)) if values else None, peak=max(values, default=None))


def _state(frame, hand):
    direct = frame['joints'].keys()-set(frame['estimated'])
    state = quality(direct, hand)
    _assert(state == frame['pose_review']['after'], '导出覆盖与有效双目关节不一致')
    return state


def _errors(frames, states, joint):
    """Distance from the local PTS-weighted chord, in mm, on direct triples only."""
    result = {}
    for i in range(1, len(frames)-1):
        a, b, c = frames[i-1:i+2]
        if (not all(x['arm'] for x in states[i-1:i+2]) or not adjacent(a, b) or not adjacent(b, c)):
            continue
        ratio = (b['pts']-a['pts']) / (c['pts']-a['pts'])
        x, y, z = (np.asarray(f['joints'][joint]) for f in (a, b, c))
        result[b['frame_id']] = float(np.linalg.norm(y-((1-ratio)*x+ratio*z))*1000)
    return result


def _verify(data, mode, base):
    meta, frames = data['meta'], data['frames']
    p = meta['pose_review']
    _assert(p['mode'] == mode and p['recorded_model'] in ('n', 'm') and not p['reason'],
            '不是可复核的原片场次')
    _assert(not (p['m']['unavailable'] or p['x']['unavailable']), '复核模型不可用，请核对本机安装')
    _assert(not meta['coach_eligible'] and not meta['accuracy_validated'] and 'racket_supplement' not in meta,
            '比较时必须使用相同的球拍与评分条件')
    if base:
        _assert(all(meta[k] == base['meta'][k] for k in ('hashes', 'hand', 'size', 'build', 'racket_template_m'))
                and meta['geometry']['bone_priors_m'] == base['meta']['geometry']['bone_priors_m']
                and len(frames) == len(base['frames']), '证据、代码、骨长先验或范围不一致')
    for i, f in enumerate(frames):
        q = f['pose_review']
        if base:
            orig = base['frames'][i]
            initial = orig['pose_review']
            _assert(all(orig[k] == f[k] for k in ('frame_id', 'source_time', 'pts', 'continuous'))
                    and q['before'] == initial['before'], '源帧或初始覆盖不一致')
            _assert(q.get('original', f)['body'] == initial.get('original', orig)['body'], '复核来源无法追溯')
            if mode == 'arm':
                _verify_arm(f, orig, frames, i, meta)
        _assert(q['after']['torso'] >= q['before']['torso'] and (q['after']['arm'] or not q['before']['arm']),
                '替换导致躯干或持拍臂降级')
        if 'x' in q:
            m = q.get('m', {})
            previous = m['quality'] if m.get('result') == 'accepted' else q['before']
            _assert(mode in ARM_MODES and (p['recorded_model'] == 'm' or m)
                    and (previous['torso'] < 4 or not previous['arm']), '非困难帧调用了 X')
        if 'x_context' in q:
            neighbor = q['x'].get('neighbor_frame')
            _assert(any(0 <= k < len(frames) and frames[k]['frame_id'] == neighbor
                        and frames[k]['pose_review']['before']['arm']
                        and adjacent(frames[min(i,k)], frames[max(i,k)]) for k in (i-1, i+1)),
                    '扩框缺少相邻原始臂观测')
    _assert((not p['x']['calls'] or mode in ARM_MODES) and (not p['m']['calls'] or mode != 'recorded'),
            '实际模型调用与模式不匹配')
    if mode == 'arm' and base:
        first = base['meta']['pose_review']
        detail = p['arm_review']
        _assert(detail['baseline'] == first['after'] and p['m']['calls'] == first['m']['calls']
                and p['x']['calls'] == first['x']['calls']+detail['calls']
                and detail['accepted'] == p['after']['arm']['frames']-first['after']['arm']['frames'],
                '常规复核或精修统计与独立运行不符')


def _verify_arm(frame, original, frames, i, meta):
    p, old = frame['pose_review'], original['pose_review']
    q, after = old['after'], p['after']
    _assert(p['cascade'] == q and all(p.get(k) == old.get(k) for k in ('m', 'x', 'x_context'))
            and after['torso'] >= q['torso'] and (not q['arm'] or after['arm']), '第一轮或肩髋臂支持发生变化')
    arm = p.get('arm_review', {})
    _assert(not arm or (not q['arm'] and 'x' in old), '在未完成 X 复核或已有完整臂时二次精修')
    if arm.get('selected'):
        _assert(after['arm'] and p['source'] == 'x' and p['selected_step'] == 'x_'+arm['selected'],
                '新增持拍臂溯源不一致')
        if not arm['anchored']:
            corroboration = arm.get('confirmed_by')
            distance = arm['attempts'][arm['selected']].get('differences_m', {}).get(corroboration)
            _assert(distance is not None and distance <= meta['pose_review']['arm_review']['confirm_m'],
                    '孤立观测缺少第二组裁剪佐证')
    else:
        _assert(q == after and frame['body'] == original['body'], '无新增观测时替换了姿态')
    correction = p.get('wrist_adjustment')
    if correction:
        key = meta['hand']+'_wrist'
        delta = np.linalg.norm(np.subtract(frame['joints'][key], correction['before_m']))
        has_neighbor = lambda j: (0 <= j < len(frames) and frames[j]['pose_review']['after']['arm']
                                  and adjacent(frames[min(j,i)], frames[max(j,i)]))
        _assert(after['arm'] and not p.get('wrist_locked') and any(has_neighbor(j) for j in (i-1,i+1))
                and abs(delta*1000-correction['change_mm']) < 1e-5 and delta <= .025001
                and np.linalg.norm(np.subtract(frame['joints'][key], frame['raw'][key])) <= .035001
                and max(v[key] for v in frame['residuals_px'].values()) <= meta['geometry']['point_limit_px']+1e-6,
                '腕点调整不满足时序或回投约束')


def _compact(f, q, hand):
    direct = {k: [round(x, 6) for x in xyz] for k, xyz in f['joints'].items() if k not in f['estimated']}
    p = f['pose_review']
    marker = f.get('head_marker')
    return dict(frame_id=f['frame_id'], pts=f['pts'], continuous=f['continuous'], joints=direct, estimated=[],
                head_marker=marker if marker and not marker['estimated'] else None,
                source=p.get('selected_step', 'recorded'), arm=q['arm'], torso=q['torso'],
                wrist_px=f['pair_errors_px'].get(hand+'_wrist'),
                stages={k: p[k]['result'] for k in ('m', 'x', 'x_context') if k in p})


def compare(data, modes=MODES):
    reference = data[modes[0]]
    meta = reference['meta']
    hand = meta['hand']
    events = [e['contact_frame'] for e in meta['events'] if e['contact_frame'] is not None
              and not e['is_shadow_swing']]
    stats, tracks, residuals = {}, {}, {}
    for mode in modes:
        obj = data[mode]
        _verify(obj, mode, reference)
        frames, review = obj['frames'], obj['meta']['pose_review']
        states = [_state(f, hand) for f in frames]
        stat = coverage(frames, states)
        _assert(stat == review['after'] and review['before'] == reference['meta']['pose_review']['before'],
                '复算的整段覆盖与报告不一致')
        near = [s for f, s in zip(frames, states) if any(abs(f['frame_id']-e) <= 3 for e in events)]
        contacts = [s for f, s in zip(frames, states) if f['frame_id'] in events]
        stat.update(contact_arm=sum(s['arm'] for s in contacts), contacts=len(contacts),
                    near_arm=sum(s['arm'] for s in near), near_frames=len(near),
                    arm_gains=[f['frame_id'] for f, s in zip(reference['frames'], states)
                               if s['arm'] and not f['pose_review']['after']['arm']],
                    sources=dict(Counter(f['pose_review'].get('selected_step', 'recorded') for f in frames)),
                    stages={key: {k: v for k, v in review[key].items() if k not in ('load_ms', 'infer_ms')}
                            for key in ('m', 'x')},
                    racket={k: obj['meta']['summary'][k] for k in ('stereo', 'anchored', 'hidden', 'jumps')},
                    lost_stereo=[f['frame_id'] for a, f in zip(reference['frames'], frames)
                                 if (a.get('racket') or {}).get('mode') == 'stereo'
                                 and (f.get('racket') or {}).get('mode') != 'stereo'])
        tracks[mode] = [_compact(f, s, hand) for f, s in zip(frames, states)]
        residuals[mode] = {k: _errors(frames, states, hand+'_'+k) for k in ('elbow', 'wrist')}
        stats[mode] = stat
    for k in ('elbow', 'wrist'):
        common = set.intersection(*(set(residuals[mode][k]) for mode in modes))
        for mode in modes:
            errors = residuals[mode][k]
            stats[mode][k+'_chord_mm'] = dict(all=_distribution(errors.values()),
                                               common=_distribution(errors[i] for i in common))
    when = meta.get('recorded_at')
    label = datetime.fromtimestamp(when).strftime('%H:%M:%S') if when is not None else None
    report = dict(hand=hand, label=label, hashes=meta['hashes'], recorded_model=meta['pose_review']['recorded_model'],
                  build=meta['build'], candidates=events, modes=stats)
    if 'arm' in modes:
        _arm_metrics(data, report, tracks, residuals)
    return report, tracks


def _wrist_series(frames, hand):
    """Derivatives only within a direct-arm run, in measured source seconds."""
    key, elbow = hand+'_wrist', hand+'_elbow'
    speeds, jerk, errors, lengths = {}, {}, {}, {}
    run = []
    for f in frames:
        if run and not adjacent(run[-1], f):
            run.clear()
        if not f['pose_review']['after']['arm']:
            run.clear()
            continue
        i = f['frame_id']
        errors[i] = max(v[key] for v in f['residuals_px'].values())
        lengths[i] = float(np.linalg.norm(np.subtract(f['joints'][key], f['joints'][elbow])))
        run = run[-3:]+[f]
        if len(run) >= 2:
            a, b = run[-2:]
            speeds[i] = float(np.linalg.norm(np.subtract(b['joints'][key], a['joints'][key]))/(b['pts']-a['pts']))
        if len(run) == 4:
            dt = np.diff([r['pts'] for r in run])
            velocity = np.diff([r['joints'][key] for r in run], axis=0)/dt[:, None]
            accel = 2*np.diff(velocity, axis=0)/(dt[:-1]+dt[1:])[:, None]
            jerk[i] = float(3*np.linalg.norm(accel[1]-accel[0])/dt.sum())
    return dict(speed_m_s=speeds, jerk_m_s3=jerk, wrist_reprojection_px=errors, forearm_m=lengths)


def _arm_metrics(data, report, tracks, residuals):
    hand = report['hand']
    wrist = hand+'_wrist'
    stats = report['modes']
    series = {k: _wrist_series(data[k]['frames'], hand) for k in ARM_MODES}
    for mode in ARM_MODES:
        stat = stats[mode]
        for name, values in series[mode].items():
            common = values.keys() & series['cascade'][name].keys()
            stat[name] = dict(all=_distribution(values.values()), common=_distribution(values[i] for i in common))
        speed = series[mode]['speed_m_s']
        stat['contact_peaks'] = []
        for fid in report['candidates']:
            peak = max((i for i in speed if abs(i-fid) <= 3), key=speed.get, default=None)
            stat['contact_peaks'].append(dict(candidate=fid, frame=peak, m_s=speed.get(peak)))
        stat['gap_starts'] = []
        for i, row in enumerate(tracks[mode]):
            f = row['frame_id']
            body = data[mode]['frames'][i]['body']
            row['pixels'] = [[body[v].get(hand+'_'+joint) for joint in ('shoulder', 'elbow', 'wrist')]
                             for v in ('front', 'back')]
            row['chord_mm'] = residuals[mode]['wrist'].get(f)
            row['fit_px'] = series[mode]['wrist_reprojection_px'].get(f)
            if not row['arm'] and (not i or tracks[mode][i-1]['arm'] or not adjacent(tracks[mode][i-1], row)):
                stat['gap_starts'].append(f)
        _assert(len(stat['gap_starts']) == stat['arm']['gaps'], '缺口分段与覆盖统计不一致')
    missing = []
    for i, (orig, new) in enumerate(zip(data['cascade']['frames'], data['arm']['frames'])):
        p = new['pose_review']
        changed = p.get('wrist_adjustment')
        row = tracks['arm'][i]
        row.update(adjusted_mm=changed['change_mm'] if changed else None, locked=bool(p.get('wrist_locked')))
        if orig['pose_review']['after']['arm']:
            continue
        review = p.get('arm_review', {})
        reason = orig['joint_rejections'].get(wrist) or (
            'torso_conflict' if orig['pose_review']['after']['torso'] < 3 else 'missing_parent')
        views = {v: orig['rejected'][v].get(wrist) for v in ('front', 'back') if wrist not in orig['body'][v]}
        missing.append(dict(frame_id=orig['frame_id'], reason=reason, views=views,
                            elbow=orig['joint_rejections'].get(hand+'_elbow'),
                            first_x=orig['pose_review'].get('x', {}).get('result'),
                            source=review.get('selected'), confirmed_by=review.get('confirmed_by'),
                            calls=review.get('calls', 0), restored=row['arm']))
    meta = data['arm']['meta']['pose_review']
    report.update(missing=missing, causes=dict(Counter(x['reason'] for x in missing)),
                  remaining=dict(Counter(x['reason'] for x in missing if not x['restored'])),
                  arm_review=meta['arm_review'], stabilization=meta['stabilization'])


def _measure(src, mode, target):
    cmd = [sys.executable, '-B', '-m', 'reconstruction', str(src), '--pose-review', mode, '--out', str(target)]
    start = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    elapsed = time.perf_counter()-start
    result = json.loads((target/'reconstruction.json').read_bytes())
    p = result['meta']['pose_review']
    times = dict(wall_s=elapsed, review_s=p['elapsed_ms']/1000)
    for key in ('m', 'x'):
        for phase in ('load', 'infer'):
            times[key+'_'+phase+'_s'] = p[key][phase+'_ms']/1000
    return result, times


def run(label, src, dest, repeats, modes=MODES):
    timing = {key: [] for key in modes}
    fingerprints = {}
    reference = {}
    for r in range(repeats):
        offset = r % len(modes)
        for mode in modes[offset:]+modes[:offset]:
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                target = Path(tmp)/'report'
                result, times = _measure(src, mode, target)
                timing[mode].append(times)
                if r == 0:
                    reference[mode] = result
                    if mode == modes[-1]:
                        target.rename(dest/label)
                _verify(result, mode, reference[modes[0]])
                checksum = hashlib.sha256(_json(result['frames']).encode()).hexdigest()
                _assert(checksum == fingerprints.setdefault(mode, checksum), '重复运行逐帧结果不一致')
                print(label, mode, r+1, f"{times['wall_s']:.3f}s", flush=True)
    summary, tracks = compare(reference, modes)
    for mode, rows in timing.items():
        summary['modes'][mode].update(samples=rows, frame_sha256=fingerprints[mode],
                                      medians={k: median(x[k] for x in rows) for k in rows[0]})
    return summary, tracks


def publish(dest, summary, tracks):
    (dest/'comparison.json').write_text(_json(summary)+'\n', encoding='utf-8')
    html = (ROOT/'templates/reports/pose_review.html').read_text(encoding='utf-8')
    renderer = '\n'.join((ROOT/'static/js'/name).read_text(encoding='utf-8')
                         for name in ('motion_scene.js', 'motion_source.js'))
    html = html.replace('/*RENDERER*/', renderer)
    doc = _json(dict(summary=summary, tracks=tracks)).replace('<', '\\u003c')
    (dest/'index.html').write_text(html.replace('<!--DATA-->', doc), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='在相同的原片记录上轮换离线复核方式并生成对照页')
    parser.add_argument('--arm', action='store_true', help='只比较常规 M + X 与持拍臂精修')
    parser.add_argument('--input', action='append', nargs=2, metavar=('LABEL', 'MANIFEST'), required=True)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists() or args.runs < 1:
        parser.error('请使用新的输出目录，运行轮次应为正整数')
    sources = {}
    for key, src in args.input:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', key) or key in sources:
            parser.error('输入标签应唯一，仅使用英文字母、数字、下划线和短横线')
        path = Path(src).resolve()
        if (path if path.is_dir() else path.parent) in dest.parents:
            parser.error('输出目录须位于原会话之外')
        sources[key] = path
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/'comparison'
        staged.mkdir()
        modes = ARM_MODES if args.arm else MODES
        schema = 'tennis.arm-comparison.v1' if args.arm else 'tennis.pose-comparison.v1'
        summary = dict(schema=schema, runs=args.runs, clips={})
        tracks = {}
        for label, src in sources.items():
            summary['clips'][label], tracks[label] = run(label, src, staged, args.runs, modes)
        publish(staged, summary, tracks)
        staged.rename(dest)
    print(dest/'index.html')


if __name__ == '__main__':
    main()
