"""Compare matched offline 3D exports, without reading pixels or executing models."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


STAGES = ('before', 'reuse', 'refined')


def load(path):
    p = Path(path)
    return json.loads((p/'reconstruction.json' if p.is_dir() else p).read_text(encoding='utf-8'))


def mode(frame):
    return (frame.get('racket') or {}).get('mode', 'hidden')


def check(triple):
    ref, reuse, refined = triple
    if (ref['meta']['new_inference'] or reuse['meta']['new_inference']
            or 'racket_supplement' not in refined['meta']):
        raise ValueError('请按旧版、仅复用、原片补检的顺序输入')
    for data in triple[1:]:
        if any(data['meta'][k] != ref['meta'][k] for k in
               ('session_id', 'size', 'hand', 'hashes', 'racket_template_m', 'racket_points')):
            raise ValueError('证据、相机、惯用手或球拍模板不一致')
        if len(data['frames']) != len(ref['frames']) or not ref['frames']:
            raise ValueError('复盘范围不同或为空')
        for old, new in zip(ref['frames'], data['frames']):
            if any(old[k] != new[k] for k in ('frame_id', 'pts', 'source_time', 'continuous',
                                              'body', 'joints', 'estimated', 'geometry_ok')):
                raise ValueError('源帧、时间或人体结果已变化')
            if new['before']['mode'] != mode(old) or old['trail_link'] != new['before']['trail_link']:
                raise ValueError('内嵌的基线与输入旧版不匹配')
            if mode(old) == 'stereo' and (old['racket'] != new['racket']
                                          or old['observations'] != new['observations']):
                raise ValueError('已通过的旧版双目拟合发生变化')
    for a, b in zip(reuse['frames'], refined['frames']):
        if b['reuse_mode'] != mode(a) or (mode(a) == 'stereo' and mode(b) != 'stereo'):
            raise ValueError('补检与仅复用的双目记录不相容')


def dist(values):
    data = [x for x in values if x is not None]
    return dict(n=len(data), median=float(np.median(data)) if data else None,
                p95=float(np.percentile(data, 95)) if data else None)


def residuals(rackets):
    return dict(grip_m=dist(q['grip_gap_m'] for q in rackets), **{
        v: dict(withheld_px=dist(q['withheld_px'].get(v) for q in rackets),
                **{k: dist(q['fit'][v][k] for q in rackets)
                   for k in ('rms_px', 'head_px', 'shaft_rms_px', 'grip_px')}) for v in ('front', 'back')})


def steps(batch):
    """All consecutive same-hand fits, including large jumps hidden by the renderer."""
    out = {}
    for clip, frames in enumerate(batch):
        last = None
        for i, (a, b) in enumerate(zip(frames, frames[1:]), 1):
            u, v = a['racket'], b['racket']
            if (not u or not v or not b['continuous'] or a['frame_id']+1 != b['frame_id']
                    or u['wrist'] != v['wrist'] or a['pts'] is None or b['pts'] is None or b['pts'] <= a['pts']):
                last = None
                continue
            dt = b['pts']-a['pts']
            x, y = [np.subtract(q['points'][4], q['points'][0]) for q in (u, v)]
            axis = np.cross(x, y)
            sine = np.linalg.norm(axis)
            angle = math.atan2(sine, x @ y)
            w = (axis / max(1e-12, sine)) * (angle/dt)
            acc = float(2*np.linalg.norm(w-last[1])/(dt+last[0])) if last else None
            out[clip, i, v['wrist']] = dict(angle_deg=math.degrees(angle), accel_rad_s2=acc,
                                            center_m=math.dist(u['points'][3], v['points'][3]))
            last = dt, w
    return out


def motion(raw):
    return dict(jumps_gt60=sum(x['angle_deg'] > 60 for x in raw),
                **{k: dist(x[k] for x in raw) for k in ('angle_deg', 'accel_rad_s2', 'center_m')})


def summarize(batch, raw):
    frames = [f for clip in batch for f in clip]
    stats = Counter(mode(f) for f in frames)
    links, longest, spans = Counter(), Counter(), Counter()
    for clip in batch:
        for name in ('visible', 'stereo'):
            run = 0
            for f in clip:
                visible = mode(f) != 'hidden' if name == 'visible' else mode(f) == 'stereo'
                if not visible:
                    run = 0
                elif run and f.get('display_link', f['trail_link']):
                    links[name] += 1
                    run += 1
                else:
                    spans[name] += 1
                    run = 1
                longest[name] = max(longest[name], run)
    stereo = [f['racket'] for f in frames if mode(f) == 'stereo']
    return dict(frames=len(frames), stereo=stats['stereo'], anchored=stats['anchored'], hidden=stats['hidden'],
                visible=len(frames)-stats['hidden'], stereo_pct=round(100*stats['stereo']/len(frames), 2),
                links=dict(links), longest_frames=dict(longest), runs=dict(spans),
                stereo_alignment=residuals(stereo), motion=motion(list(raw.values())),
                hidden_reasons=dict(Counter(f['racket_reason'] for f in frames if not f['racket'])))


def compare(groups):
    old = [f for g in groups for f in g[0]['frames']]
    final = [f for g in groups for f in g[2]['frames']]
    matches = Counter('both' if all(f['observations'].values()) else 'front_only' if f['observations']['front']
                      else 'back_only' if f['observations']['back'] else 'neither' for f in old)
    rejected = Counter(f['racket_reason'] for f in old if all(f['observations'].values()) and not f['racket'])
    batches = [[x['frames'] for x in data] for data in zip(*groups)]
    raw = [steps(b) for b in batches]
    shared = sorted(raw[0].keys() & raw[-1].keys())
    common = {}
    for key, data in (('before', raw[0]), ('refined', raw[-1])):
        common[key] = motion([dict(data[k], accel_rad_s2=data[k]['accel_rad_s2']
                                   if all(r[k]['accel_rad_s2'] is not None for r in (raw[0], raw[-1])) else None)
                              for k in shared])
    new = [b['racket'] for a, b in zip(old, final) if mode(a) != 'stereo' and mode(b) == 'stereo']
    return dict(original_views=dict(matches), original_pair_rejections=dict(rejected),
                retained_stereo=sum(mode(f) == 'stereo' for f in old), added_stereo=len(new),
                added_alignment=residuals(new), same_intervals=common,
                stages={key: summarize(batch, data) for key, batch, data in zip(STAGES, batches, raw)})


def run(paths):
    groups = [[load(p) for p in triple] for triple in paths]
    clips = []
    for triple in groups:
        check(triple)
        a, b, c = triple
        lookup = [{f['frame_id']: mode(f) for f in x['frames']} for x in triple]
        contacts = {str(k): [m[k] for m in lookup] for e in a['meta']['events']
                    if (k := e.get('contact_frame')) in lookup[0] and not e.get('is_shadow_swing')}
        clips.append(dict(hashes=a['meta']['hashes'], source_size=a['meta']['size'],
                          builds=[x['meta']['build'] for x in triple], contacts=contacts,
                          supplement=c['meta']['racket_supplement'], **compare([triple])))
    return dict(schema='tennis.motion-3d-comparison.v1', clips=clips, total=compare(groups))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='核对三档复盘的输入证据、覆盖、连续性及回投误差')
    parser.add_argument('--group', nargs=3, action='append', required=True, metavar=('BEFORE', 'REUSE', 'REFINED'))
    print(json.dumps(run(parser.parse_args().group), ensure_ascii=False, allow_nan=False, indent=2))
