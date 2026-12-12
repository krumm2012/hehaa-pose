"""Code-owned approval for independently validated automatic teaching rules.

Observation eligibility, a model confidence, historical labels, and manual
scores cannot approve an automatic rule. Keep capture/review guidance available.
"""
from observation_policy import finite_number

POLICY_VERSION = 'automatic_coach_v2_validated_rules_only'
EXCLUSION_REASON = 'automatic_technique_rule_not_independently_validated'
VALIDATED_TECHNIQUE_RULES = frozenset()
DIAGNOSTICS_VERSION = 'observable_2d_dual_view_v2_reference_only'

OBSERVABLE_2D_TECHNIQUE_RULES = frozenset({
    'contact_too_close',
    'limited_arm_extension',
    'limited_knee_flexion',
    'limited_brush_drop',
    'limited_shoulder_turn',
    'disconnected_kinetic_chain',
    'insufficient_whip_release',
})

OBSERVABLE_2D_THRESHOLDS = {
    'min_arm_extension_deg': 135.0,
    'min_brush_angle_deg': 14.0,
    'min_drop_depth_ratio': 0.25,
    'min_contact_lateral_bw': 0.55,
    'min_shoulder_spine_delta': 0.20,
    'min_dual_view_turn_span_deg': 25.0,
    'min_whip_amplification_ratio': 2.20,
}


def technique_rule_approved(rule_id, enable_2d_observable=False):
    if enable_2d_observable and rule_id in OBSERVABLE_2D_TECHNIQUE_RULES:
        return True
    return rule_id in VALIDATED_TECHNIQUE_RULES


def automatic_coach_policy(enable_2d_observable=False):
    active = OBSERVABLE_2D_TECHNIQUE_RULES if enable_2d_observable else VALIDATED_TECHNIQUE_RULES
    return {'policy_version': 'observable_2d_dual_view_v1' if enable_2d_observable else POLICY_VERSION,
            'validated_rule_ids': sorted(active),
            'approval_source': 'dual_view_2d_observable_contract' if enable_2d_observable else 'code_owned_independent_validation',
            'exclusion_reason': None if enable_2d_observable else EXCLUSION_REASON,
            'accuracy_validated': False}


def _observation(summary, key, maximum=None):
    value = finite_number(summary.get(key))
    if value is None or value < 0 or (maximum is not None and value > maximum):
        return None
    return value


def _label(value, spec, unit):
    return f'{value:{spec}}{unit}' if value is not None else '—'


def evaluate_2d_observable_diagnostics(summary):
    """Compare available 2D observations with review references."""
    t = OBSERVABLE_2D_THRESHOLDS
    rules = []

    def add(rule_id, title, observations, value, target, within_reference, note):
        available = sum(observation is not None for observation in observations)
        if available == 0:
            return
        complete = available == len(observations)
        if not complete:
            status = 'insufficient_evidence'
        else:
            status = 'within_reference' if within_reference else 'review_reference'
        rules.append({
            'rule_id': rule_id,
            'title': title,
            'status': status,
            'value': value,
            'target': target,
            'cue': note if complete else '仅有部分观测，可补看缺失项',
        })

    elbow = _observation(summary, 'contact_elbow_deg', 180)
    add('limited_arm_extension', '触球锚点附近的像面肘夹角', [elbow], _label(elbow, '.1f', '°'),
        f"≥{t['min_arm_extension_deg']:.0f}°",
        elbow is not None and elbow >= t['min_arm_extension_deg'], '结合原片查看肘、腕和肩是否清晰')

    brush = _observation(summary, 'brush_angle_deg', 90)
    drop = _observation(summary, 'drop_depth_ratio')
    add('limited_brush_drop', '七点甜区像面轨迹倾角与上升比', [brush, drop],
        f"{_label(brush, '.1f', '°')} / {_label(drop, '.2f', '×')}",
        f"≥{t['min_brush_angle_deg']:.0f}° 或 ≥{t['min_drop_depth_ratio']:.2f}×",
        (brush is not None and brush >= t['min_brush_angle_deg'])
        or (drop is not None and drop >= t['min_drop_depth_ratio']),
        '回看甜区轨迹与触球锚点')

    lateral = _observation(summary, 'contact_lateral_bw')
    add('contact_too_close', '甜区与躯干中心的像面横向间距', [lateral], _label(lateral, '.2f', '×'),
        f"≥{t['min_contact_lateral_bw']:.2f}×",
        lateral is not None and lateral >= t['min_contact_lateral_bw'], '从相同视角复核横向间距')

    shoulder_delta = _observation(summary, 'shoulder_spine_contraction_delta')
    turn_span = _observation(summary, 'dual_view_turn_span_deg', 90)
    add('limited_shoulder_turn', '肩宽/躯干长比与双视角肩宽角代理', [shoulder_delta, turn_span],
        f"Δρ={_label(shoulder_delta, '.2f', '')} / Δθ={_label(turn_span, '.1f', '°')}",
        f"Δρ≥{t['min_shoulder_spine_delta']:.2f} 或 Δθ≥{t['min_dual_view_turn_span_deg']:.0f}°",
        (shoulder_delta is not None and shoulder_delta >= t['min_shoulder_spine_delta'])
        or (turn_span is not None and turn_span >= t['min_dual_view_turn_span_deg']),
        '回看正面与镜面中肩部关键点')

    ratio = _observation(summary, 'whip_amplification_ratio')
    sequence = summary.get('wrist_to_racket_sequential')
    sequence = sequence if type(sequence) is bool else None
    sequence_label = {True: '腕峰未晚于甜区峰一帧以上', False: '腕峰晚于甜区峰一帧以上', None: '—'}
    add('insufficient_whip_release', '甜区与手腕的像面峰速比及峰序', [ratio, sequence],
        f"{_label(ratio, '.2f', '×')} / {sequence_label[sequence]}",
        f"≥{t['min_whip_amplification_ratio']:.1f}×，且腕峰未晚于甜区峰一帧以上",
        ratio is not None and ratio >= t['min_whip_amplification_ratio'] and sequence is True,
        '检查速度曲线覆盖和峰值位置')

    complete = [rule for rule in rules if rule['status'] != 'insufficient_evidence']
    outside = [rule for rule in complete if rule['status'] == 'review_reference']
    total_rules = 5
    if not rules:
        status, cue = 'insufficient_evidence', '本拍证据不足'
    elif len(complete) < total_rules:
        status, cue = 'partial_evidence', f'本拍 {len(complete)}/{total_rules} 项参考有完整观测'
    elif outside:
        status, cue = 'review_reference', f'{len(outside)} 项偏离二维参考线，可回看原片'
    else:
        status, cue = 'within_reference', '所列观测值均在二维参考范围内'
    return {
        'policy_version': DIAGNOSTICS_VERSION,
        'approved_rule_count': len(VALIDATED_TECHNIQUE_RULES),
        'configured_rule_count': total_rules,
        'observed_rule_count': len(rules),
        'complete_rule_count': len(complete),
        'evaluated_rules': rules,
        'primary_cue': cue,
        'overall_status': status,
        'accuracy_validated': False,
    }
