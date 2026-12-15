"""Offline camera history. A time match is a review candidate, never a deployment."""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import sys
import tempfile

import cv2

if not Path('camera_geometry.py').is_file():
    raise SystemExit('Run from the Tennis Analyzer repository root')
sys.path.insert(0, str(Path.cwd()))
from camera_geometry import SCHEMA, geometry_sha256, geometry_stream_id
from control_panel.recording_time import COURT_TZ, RecordingClock, VERSION, read_osd

ROOT = Path('data/camera_timeline')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp(value):
    check(isinstance(value, str) and re.fullmatch(
        r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)', value),
        'use ISO 8601 with seconds and UTC offset')
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(COURT_TZ)


def iso(value):
    return value.astimezone(COURT_TZ).isoformat()


def epoch(seconds):
    return iso(datetime.fromtimestamp(seconds, timezone.utc))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def archive(folder, key, obj):
    """Expose complete files atomically. Reimport of the same record is idempotent."""
    path = ROOT / folder / (key + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False,encoding='utf-8') as f:
        tmp = Path(f.name)
        try:
            json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp,path)
            except FileExistsError:
                check(load(path)==obj, 'conflicting stored snapshot')
        finally:
            tmp.unlink()


def log(record):
    key = geometry_sha256(record)
    path = ROOT/'records'/(key+'.json')
    if not path.exists():
        archive('records',key,dict(record=record,logged_at=iso(datetime.now(timezone.utc))))
    check(load(path)['record']==record,'record digest mismatch')
    return key


def records():
    out = []
    for p in sorted((ROOT/'records').glob('*.json')):
        doc = load(p)
        check(geometry_sha256(doc['record'])==p.stem,'modified history '+p.name)
        out.append(dict(doc['record'],id=p.stem,logged_at=doc['logged_at']))
    return out


def validate_version(g, stream):
    check(g['stream_id']==stream,'wrong stream')
    if g.get('schema')==SCHEMA:
        check(g['status']=='resolved','unresolved camera')
        key = geometry_sha256({k:v for k,v in g.items() if k!='sha256'})
        check(g['sha256']==key,'geometry digest mismatch')
        size = g['frame_size']
        lens = g.get('swing_camera')
        if lens is not None:
            check(lens['stream_id']==stream and lens['image_size']==size,'embedded profile mismatch')
    else:
        check(g.get('schema')=='tennis.camera-geometry-reference.v1', 'expected applied geometry or camera profile')
        from swing_camera import projection
        check(projection(g)['eligible'],'camera profile failed reprojection gate')
        key, size, lens = geometry_sha256(g), g['image_size'], g
    check(len(size)==2 and all(type(i) is int and i>0 for i in size),'invalid image size')
    return dict(version=key, stream=stream, size=size, schema=g['schema'],
                profile_sha256=geometry_sha256(lens) if lens else None)


def store_version(g, stream):
    info = validate_version(g,stream)
    if g.get('swing_camera'):
        archive('versions',info['profile_sha256'],g['swing_camera'])
    archive('versions',info['version'],g)
    return info


def lookup(key, stream):
    check(re.fullmatch('[a-f0-9]{64}',key),'use a full version SHA-256')
    info = validate_version(load(ROOT/'versions'/(key+'.json')),stream)
    check(info['version']==key,'modified version file')
    return info


def probe(path):
    """Use the indexed camera clock convention. Bound the last frame by its OSD second."""
    cap = cv2.VideoCapture(str(path))
    clock = RecordingClock()
    first = last = prev_pts = None
    reason = None
    count = reads = 0
    try:
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = list(frame.shape[1::-1])
            if count == 0:
                original = size
            check(size==original,'frame size changed during video')
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000.
            if not math.isfinite(pts) or pts<0 or (prev_pts is not None and pts<=prev_pts):
                reason = 'unreliable_pts'
            prev_pts = pts
            clock.observe(pts,frame)
            dt = read_osd(frame)
            tail = int(dt.timestamp()) if dt else None
            if tail is not None:
                if first is None:
                    first = tail, pts
                if (last is not None and tail<last) or abs((tail-first[0])-(pts-first[1]))>=1:
                    reason = 'clock_discontinuity'
                last = tail
                reads += 1
            count += 1
    finally:
        cap.release()
    check(count>0,'no video frames')
    result = clock.result()
    if not math.isfinite(expected) or int(expected)!=count:
        reason = 'incomplete_decode'
    if not result or tail is None:
        reason = reason or 'missing_start_or_end'
    if result and tail is not None and tail<result[0]:
        reason = 'clock_discontinuity'
    info = dict(size=original,frames=count,osd_reads=reads,issue=reason)
    if first:
        info.update(first_osd=epoch(first[0]),last_osd=epoch(last))
    if reason=='missing_start_or_end':
        info['pts_span_seconds']=prev_pts-clock.start
    if not reason:
        info.update(start=epoch(result[0]),end=epoch(tail+1),basis=result[1],
                    clock_version=VERSION,samples=result[2])
    return info


def trace(path, stream, manifest=None, manual=None):
    check(path.is_file(),'video not found')
    before = path.stat()
    digest = file_sha(path)
    meta = dict(kind='video',stream=stream,video=path.name,video_sha256=digest)
    if manifest is not None:
        raw_manifest = manifest.read_bytes()
        doc = json.loads(raw_manifest)
        session, capture = doc['session'],doc['capture']
        check(doc.get('schema_version')=='tennis.replay-evidence-bundle.v1' and
              doc['status']=='completed' and capture['source_kind']=='video_file',
              'need a completed original-file evidence bundle')
        hashes = [a['sha256'] for a in doc['artifacts'] if a['role']=='source_video']
        check(hashes==[digest] and session['stream_id']==stream,'video or stream differs from manifest')
        g = session['camera_geometry']
        info = validate_version(g,stream)
        check(capture['resolution']==info['size'],'manifest resolution mismatch')
    span = probe(path)
    after = path.stat()
    check((before.st_ino,before.st_size,before.st_mtime_ns)==
          (after.st_ino,after.st_size,after.st_mtime_ns),'source changed during inspection')
    if manifest is not None:
        check(span['size']==info['size'],'original resolution differs from snapshot')
        clock = capture.get('recording_clock') or {}
        if span.get('start') and clock.get('recorded_at') is not None:
            if (clock.get('version')!=VERSION or clock.get('basis') not in ('osd','osd_inferred')
                    or type(clock.get('samples')) is not int or not 5<=clock['samples']<=24
                    or type(clock['recorded_at']) is not int or epoch(clock['recorded_at'])!=span['start']):
                span['issue']='manifest_clock_conflict'
        meta.update(applied=info['version'],profile_sha256=info['profile_sha256'],
                    session_id=session['session_id'],manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
                    analysis_started=session.get('started_at'),
                    ground_calibration_id=(session.get('ground_calibration') or {}).get('calibration_id'))
    if manual:
        start,end,evidence = manual
        check(span['issue']=='missing_start_or_end','manual bounds require missing OSD and complete decoding')
        check(timestamp(start)<timestamp(end) and evidence.strip(),'invalid manual evidence')
        check((timestamp(end)-timestamp(start)).total_seconds() > span['pts_span_seconds'],
              'manual interval shorter than media span')
        if span.get('first_osd'):
            check(timestamp(start)<=timestamp(span['first_osd']) and timestamp(end)>=timestamp(span['last_osd'])+timedelta(seconds=1),
                  'manual bounds conflict with observed OSD')
        if manifest is not None and clock.get('recorded_at') is not None:
            moment=timestamp(epoch(clock['recorded_at']))
            check(timestamp(start)<=moment<timestamp(end),'manual bounds conflict with archive')
        span.update(start=iso(timestamp(start)),end=iso(timestamp(end)),basis='manual',
                    evidence=evidence,issue=None)
    if manifest is not None:
        store_version(g,stream)
    return log(dict(meta,**span))


def changes(rows,stream):
    removed = {r['target'] for r in rows if r['kind']=='void' and r['stream']==stream}
    active = sorted([dict(r) for r in rows if r['kind'] in ('confirm','impact') and
                     r['stream']==stream and r.get('id') not in removed],key=lambda r:timestamp(r['at']))
    for i,r in enumerate(active):
        if r['kind']=='confirm':
            lookup(r['version'],stream)
        if i:
            last = active[i-1]
            check(timestamp(last['at'])<timestamp(r['at']),'ambiguous simultaneous changes')
            if last.get('until') and timestamp(r['at'])<timestamp(last['until']):
                check(last['kind']=='confirm' and r['kind']=='impact',
                      'overlap with a bounded period, resolve evidence before confirming')
    for index,e in enumerate(active):
        if e['kind']=='confirm':
            end=e.get('until')
            if index+1<len(active):
                following=active[index+1]['at']
                if not end or timestamp(following)<timestamp(end):
                    end=following
            e['effective_until']=end
    return active


def resolve(row,events):
    if row.get('applied'):
        lookup(row['applied'],row['stream'])
    if row.get('profile_sha256'):
        profile=load(ROOT/'versions'/(row['profile_sha256']+'.json'))
        check(geometry_sha256(profile)==row['profile_sha256'],'changed archived camera profile')
    if row.get('issue'):
        return dict(status=row['issue'])
    start,end=timestamp(row['start']),timestamp(row['end'])
    active = None
    for event in events:
        at = timestamp(event['at'])
        if start < at < end:
            return dict(status='crosses_change',boundary=event['at'])
        if at<=start:
            active=event
    if active is None:
        return dict(status='no_period')
    if active['kind']=='impact':
        return dict(status='after_impact',boundary=active['at'])
    if active.get('until'):
        until=timestamp(active['until'])
        if until<=start:
            return dict(status='no_period')
        if end>until:
            return dict(status='crosses_change',boundary=active['until'])
    version=lookup(active['version'],row['stream'])
    if version['size']!=row['size']:
        return dict(status='size_mismatch')
    status='candidate'
    if row.get('applied'):
        comparable=row['applied'] if version['schema']==SCHEMA else row.get('profile_sha256')
        if comparable!=active['version']:
            status='history_conflict'
    return dict(status=status,candidate=active['version'],candidate_schema=version['schema'],
                confirmation_id=active['id'])


def report(stream, selected=None):
    rows=records()
    events=changes(rows,stream)
    clips=[]
    spans={}
    streams={}
    for r in rows:
        if r['kind']=='video':
            key=r['video_sha256']
            streams.setdefault(key,set()).add(r['stream'])
            if not r.get('issue'):
                spans.setdefault(key,set()).add((r['start'],r['end']))
    for row in rows:
        if row['kind']!='video' or row['stream']!=stream:
            continue
        if selected is not None and row['id'] not in selected:
            continue
        resolved=resolve(row,events)
        if len(streams[row['video_sha256']])>1:
            resolved=dict(status='stream_conflict')
        elif len(spans.get(row['video_sha256'],()))>1:
            resolved=dict(status='time_conflict')
        clips.append(dict(row,**resolved))
    clips.sort(key=lambda r:(r.get('start',''),r['video'],r.get('analysis_started') or ''))
    versions=[r for r in rows if r['stream']==stream and r['kind']=='register']
    for r in versions:
        lookup(r['version'],stream)
    return dict(stream=stream,registered=versions,timezone='Asia/Shanghai',bounds='[start,end)',changes=events,
                videos=clips,automatic_application=False)


def main():
    global ROOT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--store',type=Path,default=ROOT)
    ap.add_argument('--stream',required=True)
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('register').add_argument('file',type=Path)
    scan=sub.add_parser('trace')
    scan.add_argument('videos',nargs='+',type=Path)
    scan.add_argument('--manifest',type=Path)
    scan.add_argument('--manual',nargs=3,metavar=('START','END','EVIDENCE'))
    for action in ('impact','confirm','void'):
        command=sub.add_parser(action)
        command.add_argument('--evidence',required=True)
        if action=='void':
            command.add_argument('--target',required=True)
        else:
            command.add_argument('--at',required=True)
            command.add_argument('--until')
            if action=='confirm':
                command.add_argument('--version',required=True)
    show=sub.add_parser('show')
    show.add_argument('--sha256')
    show.add_argument('--version',help='filter by applied snapshot, camera profile or time candidate')
    show.add_argument('--html',action='store_true',help='refresh local HTML report in the timeline store')
    args=ap.parse_args()
    ROOT=args.store
    stream=geometry_stream_id(args.stream)
    check(stream,'missing stream')
    action=args.action
    if action=='register':
        info=store_version(load(args.file),stream)
        log(dict(kind='register',source=args.file.name,**info))
        return info
    if action=='trace':
        check(len(args.videos)==1 or not (args.manual or args.manifest),'one original per manifest or manual span')
        ids={trace(p,stream,args.manifest,args.manual) for p in args.videos}
        return report(stream,ids)
    if action=='show':
        result=report(stream)
        if args.html:
            check(not (args.sha256 or args.version),'HTML report always includes the whole stream')
            from timeline_report import render
            ROOT.mkdir(parents=True,exist_ok=True)
            report_path=ROOT/('report-'+stream+'.html')
            with tempfile.NamedTemporaryFile(mode='w',dir=ROOT,delete=False,encoding='utf-8') as f:
                f.write(render(result))
            os.replace(f.name,report_path)
            result['html']=str(report_path)
        if args.version:
            lookup(args.version,stream)
            result['videos']=[r for r in result['videos'] if args.version in
                              (r.get('applied'),r.get('profile_sha256'),r.get('candidate'))]
        if args.sha256:
            check(re.fullmatch('[a-f0-9]{64}',args.sha256),'use the full video SHA-256')
            result['videos']=[r for r in result['videos'] if r['video_sha256']==args.sha256]
        return result
    check(args.evidence.strip(),'provide evidence')
    record=dict(stream=stream,kind=action,evidence=args.evidence)
    rows=records()
    if action=='void':
        check(any(r['id']==args.target for r in changes(rows,stream)),'unknown active event')
        record.update(target=args.target)
    else:
        record.update(at=iso(timestamp(args.at)))
        if args.until:
            check(timestamp(args.until)>timestamp(args.at),'empty validity period')
            record.update(until=iso(timestamp(args.until)))
        if action=='confirm':
            lookup(args.version,stream)
            record.update(version=args.version)
    if any(r['id']==geometry_sha256(record) for r in rows):
        check(not any(r.get('target')==geometry_sha256(record) for r in rows),
              'this event was voided, supply updated evidence for a new entry')
    else:
        changes(rows+[record],stream)
    return dict(record,id=log(record))


if __name__=='__main__':
    try:
        print(json.dumps(main(),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,IndexError,OSError,cv2.error,ArithmeticError) as exc:
        print('timeline:',exc,file=sys.stderr)
        sys.exit(2)
