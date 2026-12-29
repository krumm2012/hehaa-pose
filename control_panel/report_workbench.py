"""Bridge completed local reports without rewriting the original evidence bundle."""
from html import escape
from urllib.parse import parse_qs, quote, urlsplit

from manual_review_workflow import discover_session_paths, _load_json


def report_session(controller, artifact, mode=''):
    """Redirect completed sessions only. Explicit archive views also support legacy reports."""
    root = controller.workspace / 'data/analysis_results/control_panel'
    directory = artifact.parent
    if (directory.parent != root or not (controller.workspace / 'astra.html').is_file()
            or not (artifact.name.endswith('_swing_report.html') or
                    (mode in ('snapshot', 'editor') and artifact.name in ('final_report.html', 'report.html')))):
        return None
    try:
        paths = discover_session_paths(directory)
        if paths['report'] != artifact:
            return None
        if mode in ('snapshot', 'editor') or (directory / 'astra_current.json').exists() or paths['state'].exists():
            return directory.name
        manifests = list(directory.glob('*_evidence_manifest.json'))
        if len(manifests) == 1:
            doc = _load_json(manifests[0])
            if doc.get('status') == 'completed' and doc['session']['session_id'] == directory.name:
                return directory.name
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def workbench_url(sid):
    return '/astra?session_id=' + quote(sid, safe='')


def report_mode(path):
    return parse_qs(urlsplit(path).query).get('view', [''])[0]


def archive_view(html, sid, mode):
    link = '<a href="' + workbench_url(sid) + '" target="_top">← 返回训练复盘</a>'
    if mode == 'editor':
        title = '整段核查与正式评分 · 影片和技术图表为原始检测记录'
        # The embedded renderer starts its initial GET before the deferred editor runs.
        # Await that exact request so a slow response cannot replace a newer draft.
        html = html.replace('loadManualReviewState();',
                            'window.workbenchReviewReady = loadManualReviewState();', 1)
        extension = ('<link rel="stylesheet" href="/static/css/review_navigation.css">'
                     '<script defer src="/static/js/review_navigation.js"></script>'
                     '<script defer src="/static/js/review_import.js" data-session="' +
                     escape(sid, quote=True) + '"></script>')
        style = ('header,.live-mirror-depth-card,#live-coach-feed,.session-dashboard,.session-monitor,.stream-card,#live-mirror-depth-card{display:none!important}')
    else:
        title = '原始分析快照 · 只读 · 未包含后续修订'
        extension = """<meta http-equiv="Content-Security-Policy" content="script-src 'none'; form-action 'none'">"""
        style = ('#annotation-workspace,#manual-review-workflow,.annotation-box,.refresh-controls,'
                 '.back-to-workbench,#live-coach-feed{display:none!important}')
    banner = ('<div class="report-origin">' + link + '<strong>' + title + '</strong></div>')
    css = ('<style>' + style + '.report-origin{display:flex;gap:16px;flex-wrap:wrap;padding:14px 20px;'
           'background:#132736;color:#fff;font:14px/1.6 system-ui}.report-origin a{color:#8de7ce}</style>')
    return html.replace('</head>', extension + css + '</head>', 1).replace('<body>', '<body>' + banner, 1)
