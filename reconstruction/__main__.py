"""python -m reconstruction MANIFEST --out NEW_DIRECTORY"""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import tempfile

from . import DEFAULT_POSE_MODE, POSE_MODES

ROOT = Path(__file__).resolve().parents[1]


def _default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(type(value).__name__)


def dumps(data):
    return json.dumps(data, default=_default, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def export(report, output):
    """Publish atomically into a new directory. No writes inside the evidence bundle."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('请为报告选择新的输出目录')
    static = ROOT/'static'
    html = (static/'motion_3d.html').read_text(encoding='utf-8')
    css = (static/'css/motion_3d.css').read_text(encoding='utf-8')
    html = html.replace('<link rel="stylesheet" href="/static/css/motion_3d.css">', '<style>'+css+'</style>')
    for name in ('motion_scene', 'motion_source', 'motion_timeline', 'motion_3d'):
        js = (static/'js'/f'{name}.js').read_text(encoding='utf-8')
        html = html.replace(f'<script src="/static/js/{name}.js" defer></script>', '<script>'+js+'</script>')
    html = html.replace('<!--DATA-->', '<script type="application/json" id="bundle">'+
                        dumps(report).replace('<', '\\u003c')+'</script>')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        publish = Path(tmp)/'report'
        publish.mkdir()
        (publish/'index.html').write_text(html, encoding='utf-8')
        (publish/'reconstruction.json').write_text(dumps({k:v for k,v in report.items() if k!='images'}), encoding='utf-8')
        (publish/'summary.json').write_text(dumps(report['meta']), encoding='utf-8')
        publish.rename(output)


def main():
    parser = argparse.ArgumentParser(description='只读回放会话证据，生成离线三维复盘。')
    parser.add_argument('manifest', type=Path, help='证据清单 JSON 或会话目录')
    parser.add_argument('--length-m', type=float, default=.6858, help='球拍全长，默认假设 27 英寸')
    parser.add_argument('--refine-racket', action='store_true', help='只对缺少双目球拍的合格原片帧追加离线球拍检测')
    parser.add_argument('--pose-review', choices=POSE_MODES, default=DEFAULT_POSE_MODE,
                        help='仅用记录、M 复核、M 和 X 精修、持拍臂复核与稳迹（默认）')
    parser.add_argument('--page', type=int, help='只生成指定页（从 0 开始，每页 360 条观测）')
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument('--out', type=Path, help='新的输出目录')
    dest.add_argument('--panel', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.nice(10)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    import cv2
    from .replay import build
    cv2.setNumThreads(1)
    try:
        if args.out:
            base = args.manifest if args.manifest.is_dir() else args.manifest.parent
            if base.resolve() in args.out.resolve().parents:
                raise ValueError('报告须输出到原会话目录之外')
        # Core ML can log model loading to stdout. Keep the panel's response
        # a single JSON document even on the first cold load.
        with redirect_stdout(sys.stderr):
            report = build(args.manifest, args.length_m, page=args.page, panel_root=ROOT if args.panel else None,
                           refine_racket=args.refine_racket, pose_review=args.pose_review)
        if args.panel:
            sys.stdout.buffer.write(dumps(report).encode('utf-8'))
        else:
            export(report, args.out)
            print(args.out/'index.html')
            print(dumps(report['meta']['summary']))
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        if args.panel:
            print(str(exc) if type(exc) is ValueError else '无法核验该场次的录像或观测', file=sys.stderr)
        else:
            print('复盘失败：', exc, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
