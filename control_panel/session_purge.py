"""Preview and permanently remove one managed analysis, keeping its upload by default."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
from urllib.parse import unquote

from control_panel.db_common import _SESSION_ID_SAFE_PATTERN
from control_panel.duplicate_cleanup import _protected
from control_panel.settings import VIDEO_SUFFIXES
from manual_review_workflow import _REVIEW_LOCK


def _inventory(directory):
    stamps = []
    size = count = 0

    def failed(error):
        raise error

    for parent, dirs, files in os.walk(directory, onerror=failed):
        for name in [*dirs, *files]:
            path = Path(parent) / name
            info = path.lstat()
            if not (stat.S_ISREG(info.st_mode) or (stat.S_ISDIR(info.st_mode) and not path.is_mount())):
                raise ValueError("场次含链接、挂载点或特殊文件，无法安全删除")
            stamps.append((str(path.relative_to(directory)), info.st_ino, info.st_size,
                           info.st_mtime_ns, info.st_ctime_ns))
            if stat.S_ISREG(info.st_mode):
                count += 1
                size += info.st_size
    return sorted(stamps), count, size


def _upload(root, directory, row, records, conn, active):
    """Only a separately uploaded original, identified by both path and digest, is optional."""
    raw = row['source_path'] or ''
    upload = root / 'data/control_uploads' / Path(raw).name
    if not raw or '://' in raw:
        return None, '没有可单独删除的本机上传原片'
    if (root / raw).resolve().is_relative_to(directory):
        raise ValueError('原片位于分析目录内，请先单独备份并核对来源')
    if (upload != root / raw or upload.resolve() != upload or not upload.is_file()
            or not re.fullmatch('[a-f0-9]{32}', upload.stem) or upload.suffix not in VIDEO_SUFFIXES
            or not re.fullmatch('[a-f0-9]{64}', row['source_sha256'] or '')):
        return None, '原片不在托管区或缺少摘要，保留原片'
    if active:
        return None, '有分析任务正在准备或运行，保留原片'
    sid = row['session_id']
    for other, value in conn.execute('SELECT session_id,source_path FROM sessions UNION ALL '
                                     'SELECT session_id,source_path FROM duplicate_archives'):
        if value and other != sid and Path(value).name.casefold() == upload.name.casefold():
            return None, '其他场次或归档也在使用这份原片，已保护'
    if any(r['session_id'] != sid and r['links'].get('source_video','').casefold().endswith('/'+upload.name)
           for r in records):
        return None, '其他训练记录也在使用这份原片，已保护'
    manifests = list(directory.glob('*_evidence_manifest.json'))
    if len(manifests) != 1:
        return None, '缺少唯一的原片凭据，保留原片'
    doc = json.loads(manifests[0].read_text(encoding='utf-8'))
    refs = [a for a in (doc.get('artifacts') or []) if isinstance(a, dict) and a.get('role') == 'source_video']
    if (len(refs) != 1 or (directory / refs[0].get('path','')).resolve() != upload
            or refs[0].get('sha256') != row['source_sha256']):
        return None, '原片路径或摘要与分析时不符，保留原片'
    return upload, ''


def _plan(store, sid, owner, conn, active):
    root = store.workspace.resolve()
    directory = root / 'data/analysis_results/control_panel' / sid
    row = conn.execute('SELECT * FROM sessions WHERE session_id=?', (sid,)).fetchone()
    if not row or row['player_id'] != owner:
        raise ValueError('训练记录不存在或归属已变化，请刷新')
    if (not directory.is_dir() or directory.resolve() != directory or directory.is_mount()
            or root / (row['session_dir'] or '') != directory):
        raise ValueError('只能删除本机控制台单独生成的场次目录')
    records = store.history.catalogue.records()
    entry = next((r for r in records if r['session_id'] == sid), None)
    if not entry or entry['file_status'] != 'available' or entry['needs_reindex']:
        raise ValueError('场次文件发生变化或存在冲突，请重新扫描后再试')
    for record in records:
        link = record['links'].get('source_video')
        if link and (root / unquote(link.removeprefix('/artifacts/'))).resolve().is_relative_to(directory):
            raise ValueError('目录含原片，无法单独删除分析文件')
    if sid in _protected(conn):
        versions = dict(conn.execute(
            "SELECT kind, COUNT(*) FROM training_versions "
            "WHERE session_id=? AND kind!='raw' GROUP BY kind", (sid,)))
        if versions:
            names = {'draft': '复核草稿', 'manual': '人工复核版本'}
            counts = [f'{versions[k]} 个{label}' for k, label in names.items() if k in versions]
            others = sum(n for kind, n in versions.items() if kind not in names)
            if others:
                counts.append(f'{others} 个其他复核版本')
            raise ValueError('本场有' + '、'.join(counts) + '。为保留复核资料，无法永久删除。')
        raise ValueError('本场关联头像、复核版本、教练报告或复测，已保护。请先核对相关记录。')
    for foreign in conn.execute('SELECT session_dir, source_path FROM sessions WHERE session_id<>?', (sid,)):
        if any(v and '://' not in v and (root / v).resolve().is_relative_to(directory) for v in foreign):
            raise ValueError('其他训练仍引用本场目录，无法删除')
    stamps, count, size = _inventory(directory)
    events = list(directory.glob('*_swing_events.json'))
    if len(events) != 1 or any('manual_review' in name or 'manual_annotations' in name
                               or name.startswith(('astra_current', 'astra_revisions')) for name, *_ in stamps):
        raise ValueError('本场存在复核资料或场次文件不完整，已保护')
    session = json.loads(events[0].read_text(encoding='utf-8')).get('session') or {}
    source = session.get('source')
    if session.get('session_id', sid) != sid or (source and '://' not in source and
            any((base / source).resolve().is_relative_to(directory) for base in (root, directory))):
        raise ValueError('无法将分析文件和原片安全分离')
    upload, reason = _upload(root, directory, row, records, conn, active)
    info = upload.stat() if upload else None
    identity = [sid, owner, row['source_path'], row['source_sha256'], directory.stat().st_ino,
                stamps, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) if info else None]
    preview = dict(revision=sha256(json.dumps(identity).encode()).hexdigest(), files=count, bytes=size,
                   source_allowed=bool(upload), source_bytes=info.st_size if info else 0,
                   source_reason=reason, event_count=entry['event_count'])
    return preview, directory, upload, row['source_sha256'], stamps


def _remove(conn, sid, directory, upload, digest, stamps):
    # Move first, then revalidate the actual objects before committing the cascade.
    # The private staging directory is outside all history scan roots.
    stage = Path(tempfile.mkdtemp(prefix='.purge-', dir=directory.parent.parent.parent))
    moved = []
    try:
        for src, dest in ((directory, stage / 'analysis'), (upload, stage / 'upload')):
            if src:
                src.rename(dest)
                moved.append((src, dest))
        analysis = stage / 'analysis'
        if analysis.is_symlink() or not analysis.is_dir() or _inventory(analysis)[0] != stamps:
            raise ValueError('分析文件已变化，请重新核对')
        if upload:
            original = stage / 'upload'
            if original.is_symlink() or not original.is_file():
                raise ValueError('上传原片已变化，请重新核对')
            h = sha256()
            with original.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError('上传原片内容已变化，未删除任何文件')
        conn.execute('DELETE FROM astra_jobs WHERE session_id=?', (sid,))
        conn.execute('DELETE FROM sessions WHERE session_id=?', (sid,))
        conn.commit()
    except Exception:
        conn.rollback()
        for src, dest in reversed(moved):
            dest.rename(src)
        stage.rmdir()
        raise
    result = dict(deleted_count=1, source_deleted=bool(upload))
    try:
        shutil.rmtree(stage)
    except OSError:
        result.update(source_deleted=False, warning='记录已移除，暂存文件未完全清除，请检查 data/' + stage.name)
    return result


def purge_session(controller, payload, *, preview):
    sid, owner = payload.get('session_id'), payload.get('expected_player_id')
    if not isinstance(sid, str) or not _SESSION_ID_SAFE_PATTERN.fullmatch(sid) or not owner:
        raise ValueError('请指定单条训练记录和当前学员')
    store, center = controller._session_store, controller.review_center
    with controller._lock, center.lock, _REVIEW_LOCK, store.ledger.lock, store.db._lock:
        if sid in controller._busy_review_ids():
            raise ValueError('本场正在分析、准备或复核，请等待任务结束')
        with closing(store.db._connect()) as conn, conn:
            if not preview:
                conn.execute('BEGIN IMMEDIATE')
            plan, directory, upload, digest, stamps = _plan(store, sid, owner, conn, controller._active_history_ids())
            if preview:
                return plan
            if payload.get('revision') != plan['revision'] or payload.get('confirmation') != '彻底删除':
                raise ValueError('删除确认无效或文件已变化，请重新打开确认框')
            remove_source = payload.get('remove_source', False)
            if not isinstance(remove_source, bool) or (remove_source and not upload):
                raise ValueError(plan['source_reason'] or '原片选项无效')
            try:
                result = _remove(conn, sid, directory, upload if remove_source else None, digest, stamps)
            except sqlite3.Error as exc:
                raise ValueError('数据库写入失败，已恢复本场文件') from exc
        if controller._artifacts.get('session_id') == sid:
            controller._artifacts.clear()
        center.jobs.pop(sid, None)
        with center._media_lock:
            center._media.pop(sid, None)
        with store._cache_lock:
            store._session_meta_cache.pop(sid, None)
            store._session_events_cache.clear()
            store.ledger.cache.pop(sid, None)
    controller._notify_change()
    return result
