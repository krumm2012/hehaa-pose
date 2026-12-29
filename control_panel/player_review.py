"""Generate the player history review from qualified, source-bound measurements."""

import json
import os
import urllib.error

import yaml

from control_panel.db_store import normalize_stroke_side
from control_panel.player_review_evidence import (
    REVIEW_METRICS, build_player_review_evidence, render_player_review,
)
from control_panel.settings import load_local_environment_variable

ASTRA_MODEL = 'gpt-6.3-astra'
SIDE_LABELS = {
    'forehand': '正手',
    'backhand': '反手合计',
    'single_handed_backhand': '反手·未标双反',
    'two_handed_backhand': '双反',
}
PROVIDERS = {
    'deepseek': ('DeepSeek', 'https://api.deepseek.com', 'deepseek-flash'),
    'gemini': ('Google Gemini', 'https://generativelanguage.googleapis.com/v1beta/openai/', 'gemini-2.5-flash'),
    'openai': ('OpenAI', 'https://api.openai.com/v1', 'o3-mini'),
}
PROVIDER_ALIASES = {'google': 'gemini', 'gpt': 'openai', 'claude': 'openai'}
NEXT_STEPS = ('review_frames', 'repeat_under_matching_conditions')
SELECTION_SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['metric_id', 'reference_labels', 'next_step'],
    'properties': {
        'metric_id': {'type': 'string', 'enum': ['abstain', *REVIEW_METRICS]},
        'reference_labels': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 3},
        'next_step': {'type': 'string', 'enum': ['abstain', *NEXT_STEPS]},
    },
}
REVIEW_INSTRUCTIONS = (
    '从提供的网球历史复盘证据中选择至多一个值得优先回看或在相同条件下复测的指标。'
    '样本数以每项指标的 sample_count 为准。仅从该指标的 reference_labels 中选择 1 至 3 个真实标签，'
    '优先选能说明观测差异、有对照片段价值的样本。'
    '画面角度和位移仅为该视角的观测，拍框像素速度无法说明球速、落点或球质。'
    '较早与较晚样本的变化无法判断疲劳、技术优劣或因果。135° 是正手二维复核参考线。'
    '证据不足或选不到合适样本时，两个枚举字段均用 abstain，reference_labels 用空数组。'
    '只返回 JSON 对象，字段 metric_id、reference_labels、next_step。'
    'next_step 可用 review_frames、repeat_under_matching_conditions 或 abstain。'
)


def _selection_from_result(result, evidence):
    if not isinstance(result, dict) or result.keys() != SELECTION_SCHEMA['properties'].keys():
        raise RuntimeError('模型返回的复核选择格式无效')
    key, labels, step = result['metric_id'], result['reference_labels'], result['next_step']
    if key == 'abstain' and labels == [] and step == 'abstain':
        return result
    if not isinstance(key, str) or key not in REVIEW_METRICS or step not in NEXT_STEPS:
        raise RuntimeError('模型选用了无效复核指标或下一步')
    if (not isinstance(labels, list) or not 1 <= len(labels) <= 3
            or any(not isinstance(label, str) for label in labels)
            or len(set(labels)) != len(labels)
            or not set(labels).issubset(evidence['metrics'][key]['reference_labels'])):
        raise RuntimeError('模型选用了缺少合格观测的拍次')
    return result


def _requested_provider(payload):
    model = str(payload.get('model') or '').strip()
    provider = str(payload.get('provider') or '').strip().lower()
    provider = PROVIDER_ALIASES.get(provider, provider)
    model_id = model.lower()
    inferred = next((key for prefixes, key in (
        (('gpt-', 'o1', 'o3', 'o4', 'claude-'), 'openai'),
        (('gemini-',), 'gemini'),
        (('deepseek-',), 'deepseek'),
    ) if model_id.startswith(prefixes)), None)
    if provider and (provider not in PROVIDERS or (inferred and provider != inferred)):
        raise ValueError('所选模型与服务商不匹配')
    return provider or inferred or 'deepseek', model


def _chat_selection(api_key, url, model, provider_label, evidence):
    from deepseek_realtime_coach import UrllibDeepSeekTransport

    model_id = model.lower()
    openai_reasoning = model_id.startswith(('o1', 'o3', 'o4', 'gpt-5', 'gpt-6'))
    reasoning = openai_reasoning or 'reasoner' in model_id
    request = {
        'model': model,
        'messages': [
            {'role': 'developer' if openai_reasoning else 'system', 'content': REVIEW_INSTRUCTIONS},
            {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False, allow_nan=False, separators=(',', ':'))},
        ],
        'max_completion_tokens' if openai_reasoning else 'max_tokens': 3000 if reasoning else 1000,
    }
    try:
        response = UrllibDeepSeekTransport().complete(
            base_url=url, api_key=api_key, payload=request, timeout=65.0 if reasoning else 35.0,
        )
        text = response['choices'][0]['message']['content'].strip()
        if text.startswith('```json\n') and text.endswith('\n```'):
            text = text[8:-4]
        return json.loads(text), str(response.get('model') or model)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'{provider_label} {model} 请求失败 (HTTP {exc.code})') from exc
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        raise RuntimeError(f'{provider_label} {model} 返回的复核选择格式无效') from exc
    except Exception as exc:
        raise RuntimeError(f'{provider_label} {model} 请求异常（{type(exc).__name__}）') from exc


def _provider_selection(controller, provider, requested_model, evidence):
    provider_label, default_url, default_model = PROVIDERS[provider]
    env_path = controller.workspace / '.env.local'
    cfg = {}
    if requested_model.lower() != ASTRA_MODEL:
        config = yaml.safe_load(controller.config_path.read_text(encoding='utf-8')) or {}
        cfg = (config.get('realtime_swing') or {}).get(provider) or {}
    prefix = provider.upper()
    model_env = str(cfg.get('model_env') or f'{prefix}_MODEL')
    if not requested_model:
        load_local_environment_variable(env_path, model_env)
    model = (requested_model or os.environ.get(model_env) or cfg.get('model') or default_model).strip()

    if model.lower() == ASTRA_MODEL and provider == 'openai':
        from astra_transport import responses

        load_local_environment_variable(env_path, 'OPENAI_API_KEY')
        result, metadata = responses(REVIEW_INSTRUCTIONS, evidence, SELECTION_SCHEMA)
        return result, metadata.get('model') or ASTRA_MODEL, {
            **metadata, 'requested_model': ASTRA_MODEL, 'protocol': 'responses',
        }

    api_key_env = str(cfg.get('api_key_env') or f'{prefix}_API_KEY')
    base_url_env = str(cfg.get('base_url_env') or f'{prefix}_BASE_URL')
    load_local_environment_variable(env_path, api_key_env)
    load_local_environment_variable(env_path, base_url_env)
    key = (os.environ.get(api_key_env) or '').strip()
    if not key:
        raise RuntimeError(f'未配置 {api_key_env} 环境变量，无法调用 {provider_label}')
    url = (os.environ.get(base_url_env) or cfg.get('base_url') or default_url).strip()
    result, used_model = _chat_selection(key, url, model, provider_label, evidence)
    return result, used_model, {'requested_model': model, 'protocol': 'chat_completions'}


def generate_player_global_review(self, payload):
    player_id = str(payload.get('player_id') or '').strip() or None
    days_raw = payload.get('days')
    days = int(days_raw) if days_raw not in (None, '', 'all') else None
    dedup = payload.get('dedup', True)
    if isinstance(dedup, str):
        dedup = dedup.strip().lower() not in ('0', 'false', 'no', 'off')
    dedup = bool(dedup)
    provider, requested_model = _requested_provider(payload)

    profile = self.get_player_global_profile(player_id=player_id, days=days, dedup=dedup)
    side = str(payload.get('stroke_side') or '').strip().lower()
    if not side:
        fh, bh = profile.get('forehand') or {}, profile.get('backhand') or {}
        side = 'forehand' if fh.get('total_swings', 0) or not bh.get('total_swings', 0) else 'backhand'
    side = normalize_stroke_side(side)
    swings = (profile.get(side) or {}).get('swings') or []
    if not swings:
        raise ValueError(f'当前范围内暂无该学员的{SIDE_LABELS[side]}挥拍记录')

    evidence, refs_by_label = build_player_review_evidence(swings, side)
    common = {
        'player': profile.get('player'), 'stroke_side': side, 'days': days,
        'evidence_version': evidence['evidence_version'], 'evidence_packet': evidence,
    }
    if not refs_by_label:
        return {
            **common, 'review_status': 'insufficient_evidence',
            'review_text': render_player_review(evidence),
        }

    result, used_model, model_call = _provider_selection(self, provider, requested_model, evidence)
    selection = _selection_from_result(result, evidence)
    selected_refs = {label: refs_by_label[label] for label in selection['reference_labels']}
    labels_by_key = {(sw['session_id'], sw['event_id']): label for label, sw in selected_refs.items()}
    swing_refs = [
        {**ref, 'reference_label': labels_by_key[(ref['session_id'], ref['event_id'])]}
        for ref in self.training_history.review_references(list(selected_refs.values()))
    ]
    evidence_reference_index = {
        label: {'session_id': sw['session_id'], 'event_id': sw['event_id']}
        for label, sw in refs_by_label.items()
    }
    event_revisions = {swing['session_id']: swing.get('event_revision_id') for swing in swings}
    session_ids = list(event_revisions)
    video_paths = list(dict.fromkeys(
        video for row in self.training_history.catalogue.records() if row['session_id'] in event_revisions
        if (video := row['links'].get('analysis_video') or row['links'].get('source_video'))
    ))
    review_text = render_player_review(evidence, selection)
    saved = self._session_store.save_coach_review(
        player_id=(profile.get('player') or {}).get('player_id') or player_id or 'default',
        stroke_side=side, provider=provider, model=used_model, review_text=review_text,
        session_ids=session_ids, video_paths=video_paths,
        evidence_packet={
            **evidence, 'swing_refs': swing_refs, 'evidence_reference_index': evidence_reference_index,
            'model_selection': selection, 'model_call': model_call,
        },
        event_revisions=event_revisions, days_scope=str(days) if days is not None else 'all', dedup=int(dedup),
    )
    return {
        **common, 'review_id': saved.get('review_id'), 'review_status': 'generated',
        'provider': provider, 'model': used_model, 'generated_at': saved.get('created_at'),
        'review_text': review_text, 'session_ids': session_ids, 'video_paths': video_paths,
        'swing_refs': swing_refs,
    }
