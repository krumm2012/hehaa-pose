"""Single-provider, non-storing Responses API transport for bounded review tasks."""
import hashlib
import json
import os
import time
from pathlib import Path
from urllib import error, request

from control_panel.settings import load_local_environment_variable

MODEL = 'gpt-6.3-astra'
ENDPOINT = 'https://api.openai.com/v1/responses'


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def configured():
    load_local_environment_variable(Path(__file__).resolve().parent / '.env.local', 'OPENAI_API_KEY')
    return bool(os.environ.get('OPENAI_API_KEY', '').strip())


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Astra 返回了重复字段')
        result[name] = value
    return result


def request_body(instructions, facts, schema, images):
    content = [{'type': 'input_text', 'text': json.dumps(facts, ensure_ascii=False, allow_nan=False)}]
    for label, encoded in images:
        content.extend([{'type': 'input_text', 'text': label},
                        {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + encoded, 'detail': 'high'}])
    payload = {'model': MODEL, 'store': False, 'instructions': instructions,
               'reasoning': {'effort': 'medium'},
               'input': [{'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': 'tennis_review',
                                   'schema': schema, 'strict': True}}}
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')


def responses(instructions: str, facts: dict, schema: dict, images=(), timeout=150):
    """Images are (label, jpeg_base64) pairs. Never log payloads or provider error bodies."""
    if not configured():
        raise RuntimeError('请在本机配置 OPENAI_API_KEY，再启动 Astra 复核')
    body = request_body(instructions, facts, schema, images)
    req = request.Request(ENDPOINT, data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY'].strip()})
    started = time.monotonic()
    try:
        with request.build_opener(_NoRedirect).open(req, timeout=timeout) as stream:
            result = json.load(stream)
    except error.HTTPError as exc:
        raise RuntimeError(f'Astra 请求失败（HTTP {exc.code}），原有评估已保留') from None
    except (OSError, ValueError, error.URLError):
        raise RuntimeError('Astra 连接超时或响应无效，原有评估已保留') from None
    model = result.get('model') or ''
    if result.get('status') != 'completed' or not (model == MODEL or model.startswith(MODEL + '-')):
        raise RuntimeError('Astra 未完成或模型不匹配')
    parts = [c for msg in result.get('output', []) if msg.get('type') == 'message'
             for c in msg.get('content', [])]
    if len(parts) != 1 or parts[0].get('type') != 'output_text':
        raise RuntimeError('Astra 未返回结构化结果')
    parsed = json.loads(parts[0]['text'], object_pairs_hook=_unique)
    usage = result.get('usage') or {}
    meta = {'model': model, 'response_id': result.get('id'), 'request_sha256': hashlib.sha256(body).hexdigest(),
            'elapsed_s': round(time.monotonic() - started, 2),
            'input_tokens': usage.get('input_tokens'), 'output_tokens': usage.get('output_tokens'),
            'cached_tokens': (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)}
    return parsed, meta
