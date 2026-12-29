"""Portable report for a local camera timeline, with relative snapshot links."""
from datetime import datetime, timezone, timedelta
from html import escape


def text(value):
    return escape(str(value or '—'))


def date(value):
    if not value:
        return '未知'
    try:
        dt=datetime.fromisoformat(value.replace('Z','+00:00'))
        if dt.tzinfo:
            return dt.astimezone(timezone(timedelta(hours=8))).isoformat(' ').split('+')[0]
    except ValueError:
        pass
    return text(value)


def link(key):
    if not key:
        return '—'
    return f'<a href="versions/{text(key)}.json" title="{text(key)}">{text(key[:12])} ↗</a>'


def table(labels,rows):
    head=''.join(f'<th>{label}</th>' for label in labels)
    body=''.join('<tr>'+''.join(f'<td>{cell}</td>' for cell in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


STATUS = dict(candidate='时间匹配 · 待核画面',history_conflict='与历史快照不一致',
              no_period='无已确认时段',crosses_change='跨越变更 · 分段核对',after_impact='撞击后待重标',
              size_mismatch='画幅不符',stream_conflict='同片机位冲突',time_conflict='同片时间冲突',
              clock_discontinuity='画面时钟跳变',missing_start_or_end='首尾时间不足',
              unreliable_pts='媒体时间异常',incomplete_decode='解码不完整',manifest_clock_conflict='清单时间冲突')


def render(data):
    rows=data['videos']
    events=data['changes']
    videos=[]
    for r in rows:
        digest=r['video_sha256']
        source=f"{text(r['video'])}<small title='{digest}'>原片 {digest[:12]}</small>"
        clock=f"{date(r.get('start'))}<br>{date(r.get('end'))}<small>{text(r.get('basis'))}</small>"
        applied=link(r.get('applied'))+f"<small>七点 {link(r.get('profile_sha256'))}</small>"
        run=f"{date(r.get('analysis_started'))}<small>{text(r.get('session_id'))}</small>" if r.get('applied') else '未提供清单'
        state=text(STATUS.get(r['status'],r['status']))
        choice=link(r.get('candidate'))
        if r.get('candidate'):
            choice+=('<small>仅七点参数</small>' if r['candidate_schema'].endswith('reference.v1')
                     else '<small>完整机位快照</small>')
        videos.append([source,clock,run,applied,choice,'<b>'+state+'</b>'])
    history=[[date(e['at']), '撞击或疑似移动' if e['kind']=='impact' else '确认机位',
              date(e.get('effective_until') or e.get('until')) if e.get('effective_until') or e.get('until') else '—',link(e.get('version')),text(e['evidence'])]
             for e in events]
    profile=[[text(p['source']),link(p['version']),text(p['schema'])] for p in data['registered']]
    title=text(data['stream'])+' · 离线录像标定追溯'
    generated=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{font:15px/1.6 system-ui;color:#123635;background:#f3f6f5;margin:4%}}h1{{font-size:26px}}
small{{display:block;color:#60736f}}h2{{font-size:18px;margin-top:2em}}a{{color:#006956}}b{{color:#975115}}
.scroll{{overflow:auto;background:white;border-radius:10px}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;border-bottom:1px solid #dde5e3;padding:14px;vertical-align:top;white-space:nowrap}}
th{{background:#184c47;color:white}}p{{max-width:90ch}}</style>
<h1>{title}</h1><p>北京时间 · 生成于 {generated} · {len(set(r['video_sha256'] for r in rows))} 份原片，{len(rows)} 条追溯记录</p>
<p>拍摄范围含起点、不含终点，末帧时间向上包到下一秒。实际快照来自历史清单，时间候选还需核对固定地标。点击摘要可查看归档 JSON。</p>
<h2>录像与标定</h2>{table(['原片','拍摄时间范围','分析开始 / 会话','实际快照','时间候选','复核状态'],videos)}
<h2>机位变更</h2>{table(['开始','事件','生效截止 / 不确定期末','版本','依据'],history) if events else '<p>没有已确认的生效时间。分析时间不会用作标定起点。</p>'}
<h2>已登记校准文件</h2>{table(['文件名','归档','类型'],profile) if profile else '<p>暂无单独登记的文件。</p>'}
</html>"""
