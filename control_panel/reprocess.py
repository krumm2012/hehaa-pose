"""Bind an independent pipeline replay to its reviewed recording without promoting it."""
from copy import deepcopy
from pathlib import Path

from astra_evidence import cases_for, digest, geometry_key, read_session
from astra_review import _project, _publish, _version, reassess, snapshot
from manual_review_workflow import _atomic_json, _sha256_json


def _layout(manifest):
    roi = manifest['capture']['roi']
    return {k: roi.get(k) for k in ('stream_id', 'frame_size', 'points', 'mirror_view',
                                    'front_view', 'exclusion_polygons')}


def compare_locked(source, replay, *, send_frames=False, transport=None, progress=lambda _: None):
    """Only carry corrections onto identical anchors, video, source clock and visible crop."""
    source, replay = Path(source).resolve(), Path(replay).resolve()
    if source == replay or replay.parent.name != 'reprocess' or source.parent.parent != replay.parent.parent:
        raise ValueError('请选择同一分析目录下独立的 reprocess 重跑结果')
    paths, original, _, before, old_times, old_video = read_session(source)
    version = _version(paths)
    prior = snapshot(source, original)
    if not prior or paths['state'].exists() or paths['annotations'].exists():
        raise ValueError('仅支持已完成逐拍修订、尚未转入整段核查的场次')
    target, doc, records, manifest, times, video = read_session(replay)
    expected = _version(target)
    if (digest(video) != digest(old_video) or digest(video) != prior['video_sha256']
            or times != old_times or _layout(before) != _layout(manifest)):
        raise ValueError('视频、源帧时间或机位裁剪不一致，未带入修订')
    cases = cases_for(doc, records, times)
    def identity(c):
        return c['case'], c['source_event_id'], c['original'], c['stroke']
    if [identity(c) for c in cases] != [identity(r['case']) for r in prior['items']]:
        raise ValueError('检测边界或拍次已变化，需要先核对事件对应关系')
    if any((r.get('human') or {}).get('action') != 'correct' for r in prior['items']):
        raise ValueError('仅可沿用明确的人工修订，未确认的候选需要单独复核')
    origin = dict(session_id=source.name, revision_id=prior['revision_id'])
    state = snapshot(replay, doc)
    if state is None:
        items = []
        for old, case in zip(prior['items'], cases):
            item = {k: deepcopy(old[k]) for k in ('human','status','calibration','coaching','audit','priority')}
            item.update(case=case, advice_active=False)
            items.append(item)
        state = dict(schema=prior['schema'], session_id=replay.name, source_event_sha256=_sha256_json(doc),
                     frame_sha256=digest(target['frames']), video_sha256=prior['video_sha256'],
                     geometry=geometry_key(manifest), items=items, calls=[], accuracy_validated=False,
                     inherited_from=origin)
        _project(state, doc, records)
        if _version(paths) != version:
            raise ValueError('来源修订已变化')
        state = _publish(target, state, expected)
    if state.get('inherited_from') != origin:
        raise ValueError('重跑目录已绑定其他来源或修订')
    if send_frames and any(i['human']['decision']['verdict']=='valid' and not i.get('reassessment')
                           for i in state['items']):
        def stage(name):
            if _version(paths) != version:
                raise ValueError('来源修订已变化，停止重评')
            progress(name)
        state = reassess(replay, state['revision_id'], stage, transport)
    if _version(paths) != version:
        raise ValueError('来源修订已变化，不关联本次重跑')
    _atomic_json(replay / 'comparison.json', dict(origin, replay_id=replay.name,
                                                 replay_revision_id=state['revision_id']))
    return state


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--send-frames', action='store_true', help='发送裁剪动作帧及数值到 OpenAI 并按量计费')
    args = parser.parse_args()
    result = compare_locked(args.source, args.replay, send_frames=args.send_frames, progress=print)
    print('对照已保存', len(result['events']), '拍，已调用', len(result['calls']), '次')
