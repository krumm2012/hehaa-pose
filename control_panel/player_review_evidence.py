"""Evidence shared by player history review providers and the saved report."""

from statistics import median

from coach_rule_contract import OBSERVABLE_2D_THRESHOLDS
from metric_contracts import VERSION as METRIC_CONTRACT_VERSION
from observation_policy import finite_number

EVIDENCE_VERSION = 'tennis.player-review-evidence.v2'
# Require a consistent coordinate/method for each metric. Listed proxies still
# need explicit coaching eligibility, which current contracts often withhold.
REVIEW_METRICS = {
    'shoulder_turn_change': ('肩部连线的像面角度变化', 'deg_2d', 'image_plane_change', 180.),
    'hip_shoulder_separation': ('肩髋线夹角的像面投影', 'image_plane_deg', 'image_plane_proxy_only', 180.),
    'arm_extension': ('触球窗口持拍侧肘夹角', 'deg_2d', 'contact_window_2d', 180.),
    'preparation_knee_flexion': ('准备期屈膝角的像面观测', 'deg_2d', 'image_plane_joint_angle', 180.),
    'contact_lateral_distance': ('球与躯干中心的像面横向间距', 'body_width', 'image_plane_lateral_only', None),
    'weight_transfer': ('起始至触球的像面躯干中心位移', 'body_width', 'screen_body_center_displacement', None),
    'balance_drift': ('触球至回位的像面躯干中心位移', 'body_width', 'screen_body_center_displacement', None),
    'takeback_depth': ('镜面手腕横向偏移比', 'ratio', 'dual_view_mirror_projection', None),
    'stance': ('足部连线的像面倾角', 'deg_2d', 'observable_2d', 90.),
    'racket_max_speed': ('球拍框中心的像面峰值速度', 'px/s', 'image_box_center_speed', None),
}
DISPLAY_UNITS = {'deg_2d': '°', 'image_plane_deg': '°', 'body_width': '体宽', 'ratio': '×', 'px/s': 'px/s'}


def _object(value):
    return value if isinstance(value, dict) else {}


def _qualified_metric(swing, key):
    row = _object(_object(swing.get('metric_evidence')).get(key))
    if row.get('coach_eligible') is not True or row.get('display_eligible') is False:
        return None
    _, unit, method, maximum = REVIEW_METRICS[key]
    value = finite_number(row.get('value'))
    if (row.get('unit') != unit or row.get('observability') != method or value is None
            or value < 0 or (maximum is not None and value > maximum)):
        return None
    contract = _object(row.get('contract'))
    window = _object(contract.get('window_evidence'))
    if (contract.get('version') != METRIC_CONTRACT_VERSION or contract.get('metric_id') != key
            or contract.get('unit') != unit or contract.get('missing_reasons') != []
            or contract.get('coaching_exclusion_reason') is not None
            or window.get('source_time_qualified') is not True or window.get('basis') != 'media_pts'):
        return None
    start, contact, end = (swing.get(field) for field in ('start_frame', 'contact_frame', 'end_frame'))
    if (swing.get('contact_status') != 'confirmed' or any(type(x) is not int for x in (start, contact, end))
            or not 0 <= start <= contact <= end):
        return None
    if key in ('arm_extension', 'contact_lateral_distance'):
        if _object(window.get('requested_window')).get('anchor_frame_id') != contact:
            return None
    frames = contract.get('source_frames')
    selected_frames = window.get('source_frame_ids')
    sample_count = row.get('sample_count')
    if (not isinstance(frames, list) or not frames or not isinstance(selected_frames, list)
            or any(type(frame) is not int or not start <= frame <= end or frame not in selected_frames for frame in frames)
            or type(sample_count) is not int or sample_count <= 0):
        return None
    return {
        'value': value, 'source_frames': sorted(set(frames)), 'observation_count': sample_count,
        'view': 'mirror_image' if key == 'takeback_depth' else
                'source_image' if key == 'racket_max_speed' else 'front_image',
    }


def _metric_summary(key, rows, total_swings, stroke_side):
    label, unit, _, _ = REVIEW_METRICS[key]
    values = [row['metrics'][key]['value'] for row in rows]
    n = len(values)
    split = n // 2
    halves = None
    if n >= 4 and all(row['chronology_known'] for row in rows):
        halves = {
            'earlier_count': split,
            'later_count': n - split,
            'earlier_median': round(median(values[:split]), 2),
            'later_median': round(median(values[split:]), 2),
        }
    result = {
        'label': label,
        'unit': unit,
        'sample_count': n,
        'total_swings': total_swings,
        'median': round(median(values), 2) if n else None,
        'minimum': round(min(values), 2) if n else None,
        'maximum': round(max(values), 2) if n else None,
        'reference_labels': [row['reference_label'] for row in rows],
        'chronological_halves': halves,
    }
    if key == 'arm_extension' and stroke_side == 'forehand' and n:
        threshold = OBSERVABLE_2D_THRESHOLDS['min_arm_extension_deg']
        below = [row['reference_label'] for row, value in zip(rows, values) if value < threshold]
        result['screening_reference'] = {
            'value': threshold, 'basis': 'unvalidated_2d_review_reference', 'comparison': 'below',
            'below_count': len(below), 'reference_labels': below,
        }
    return result


def has_review_observation(swing):
    """Use the same evidence gate for the profile preview and provider call."""
    return any(_qualified_metric(swing, key) is not None for key in REVIEW_METRICS)


def build_player_review_evidence(swings, stroke_side):
    """Build an anonymous packet and a private map back to the effective swings."""
    by_session = {session: index for index, session in enumerate(dict.fromkeys(swing['session_id'] for swing in swings))}

    def time_order(swing):
        timestamp = finite_number(swing.get('timestamp'))
        frame = swing.get('contact_frame')
        return (timestamp is None, timestamp or 0.0, by_session[swing['session_id']],
                frame if type(frame) is int else float('inf'))

    ordered = sorted(swings, key=time_order)
    references = {}
    measured = []
    for index, swing in enumerate(ordered, 1):
        label = f'S{index:04d}'
        observations = {}
        for key in REVIEW_METRICS:
            metric = _qualified_metric(swing, key)
            if metric is not None:
                observations[key] = metric
        if not observations:
            continue
        references[label] = swing
        measured.append({
            'reference_label': label,
            'contact_frame': swing['contact_frame'],
            'chronology_known': finite_number(swing.get('timestamp')) is not None,
            'metrics': observations,
        })
    total = len(ordered)
    metrics = {
        key: _metric_summary(key, [row for row in measured if key in row['metrics']], total, stroke_side)
        for key in REVIEW_METRICS
    }
    return ({
        'evidence_version': EVIDENCE_VERSION,
        'stroke_side': stroke_side,
        'total_swings': total,
        'session_count': len(by_session),
        'swings_with_qualified_metrics': len(measured),
        'swings_without_confirmed_contact': sum(row.get('contact_status') != 'confirmed' for row in ordered),
        'metrics': metrics,
        'per_swing_sequence': measured,
    }, references)


def _label_and_unit(metric):
    return metric['label'], DISPLAY_UNITS[metric['unit']]


REVIEW_CHECKS = {
    'shoulder_turn_change': '回看同一视角的肩部两端标记，从引拍开始到触球核对画面是否连续。',
    'hip_shoulder_separation': '回看同一视角的肩线和髋线，核对两组端点是否清楚。',
    'arm_extension': '逐帧查看触球附近的肩、肘和腕，核对触球帧与肘角取样窗口。',
    'preparation_knee_flexion': '对照准备段的髋、膝、踝，核对两拍采样的准备阶段是否一致。',
    'contact_lateral_distance': '逐帧查看触球附近的球与躯干中心，核对两者是否同时可见。',
    'weight_transfer': '回看起始和触球窗口，核对画面里的躯干中心是否可见。',
    'balance_drift': '回看触球和回位窗口，核对躯干中心及回位帧的位置。',
    'takeback_depth': '回看镜面的腕点与肩部，核对横向偏移是否在相同视角下取得。',
    'stance': '回看触球附近的双脚踝，核对足部连线涉及的源帧。',
    'racket_max_speed': '回看峰值附近的连续原帧，核对球拍检测框是否稳定。',
}


def render_player_review(evidence, selection=None):
    n = evidence['swings_with_qualified_metrics']
    total = evidence['total_swings']
    lines = [f'历史复盘 · {evidence["session_count"]} 场 · {n}/{total} 拍有至少一项合格观测。']
    if not n:
        lines.append('当前证据不足。可先回看触球锚点与原始观测，再生成 AI 历史复盘。')
    else:
        lines.append('各项观测的样本数不同。数值反映画面内的测量，解读时需回看原片。')
        for metric in evidence['metrics'].values():
            count = metric['sample_count']
            if not count:
                continue
            label, unit = _label_and_unit(metric)
            text = f'• {label} {count}/{total} 拍，中位 {metric["median"]:g} {unit}'
            halves = metric['chronological_halves']
            if halves:
                text += (f'。按该指标的可评拍数分半，较早 {halves["earlier_count"]} 拍中位 '
                         f'{halves["earlier_median"]:g} {unit}，较晚 {halves["later_count"]} 拍中位 '
                         f'{halves["later_median"]:g} {unit}')
            screening = metric.get('screening_reference')
            if screening:
                text += f'。低于二维复核参考 {screening["value"]:g}° 的记录占 {screening["below_count"]}/{count} 拍'
            lines.append(text + '。')
        if total > n and evidence['swings_without_confirmed_contact']:
            lines.append(f'{evidence["swings_without_confirmed_contact"]} 拍触球锚点有待确认。')
    if n:
        missing = [metric['label'] for metric in evidence['metrics'].values() if not metric['sample_count']]
        if missing:
            lines.append(f'缺少合格观测（0/{total} 拍） · ' + '、'.join(missing) + '。')
    if selection and selection['metric_id'] != 'abstain':
        key = selection['metric_id']
        label, unit = _label_and_unit(evidence['metrics'][key])
        samples = {row['reference_label']: row for row in evidence['per_swing_sequence']}
        return_lines = []
        for ref in selection['reference_labels']:
            row = samples[ref]
            metric = row['metrics'][key]
            frames = '、'.join(str(frame) for frame in metric['source_frames'])
            return_lines.append(f'{ref} {metric["value"]:g} {unit}（源帧 {frames}）')
        lines.append(f'AI 建议复核「{label}」 · ' + '，'.join(return_lines) + '。')
        lines.append(REVIEW_CHECKS[key])
        if selection['next_step'] == 'repeat_under_matching_conditions':
            lines.append('下一场复测时沿用同一机位、击球侧和喂球条件，记录该项可评拍数及一个不同的样本。')
    elif selection:
        lines.append('本次 AI 总评未指定复核重点。')
    return '\n'.join(lines)
