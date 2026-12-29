"""Rebuild a scoped duplicate preview under the publication and ownership locks before moving files."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from control_panel.db_common import _SESSION_ID_SAFE_PATTERN, _VIDEO_SUFFIXES
from control_panel.video_context import local_source
from manual_review_workflow import _REVIEW_LOCK


def _protected(conn):
    protected = {r[0] for r in conn.execute("""
        SELECT session_id FROM player_history_avatars
        UNION SELECT session_id FROM training_versions WHERE kind != 'raw'
        UNION SELECT session_id FROM training_swings WHERE signed_score IS NOT NULL
        UNION SELECT session_id FROM coach_plans
        UNION SELECT target FROM coach_retests WHERE target IS NOT NULL
    """)}
    try:
        for ids, evidence in conn.execute("SELECT session_ids_json, evidence_json FROM coach_reviews"):
            protected.update(json.loads(ids))
            protected.update(r["session_id"] for r in json.loads(evidence).get("swing_refs", []))
        for (detail,) in conn.execute("SELECT detail FROM training_swings WHERE detail LIKE '%training%'"):
            task = json.loads(detail).get("training") or {}
            protected.update(result["session_id"] for result in task.get("results", []))
    except (TypeError, ValueError, AttributeError, KeyError):
        raise ValueError("无法核对教练评估或复测引用，请先修复训练记录") from None
    return protected


def _stamp(path):
    st = path.stat()
    return (path.name, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _check_run(store, row, visible, protected):
    sid = row["session_id"]
    directory = store.ledger.root / "control_panel" / sid
    if (not _SESSION_ID_SAFE_PATTERN.fullmatch(sid) or sid not in visible or directory.is_symlink()
            or not directory.is_dir() or Path(row.get("session_dir") or directory) != directory):
        return "场次文件不可用", None
    if visible[sid].get("index_status", "ready") != "ready":
        return "场次索引尚未同步", None
    source = local_source(store.workspace, row.get("source_path"))
    if (not source or not re.fullmatch("[0-9a-f]{64}", row["source_sha256"]) or
            visible[sid]["source_sha256"] != row["source_sha256"]):
        return "原片摘要无法核对", None
    files = sorted(directory.glob("*_swing_events.json"))
    if len(files) != 1 or files[0].is_symlink():
        return "场次记录不完整", None
    stamps = [_stamp(source), _stamp(files[0])]
    for pattern in ("*_evidence_manifest.json", "*_manual*.json", "astra_current.json",
                    "manual_review_revisions/*.json", "astra_revisions/*.json"):
        stamps.extend(_stamp(p) for p in sorted(directory.glob(pattern)))
    if (sid in protected or row.get("event_revision_id") or any(
            "manual" in item[0] or "astra" in item[0] for item in stamps[2:])):
        return "包含复核、头像、评估或复测引用", stamps
    return "", stamps


def preview(store, player_id, visible, busy=()):
    by_id = {s["session_id"]:s for s in visible}
    owners, names = defaultdict(set), defaultdict(list)
    with closing(store.db._connect()) as conn:
        protected = _protected(conn)
        for sid, owner, sha, name in conn.execute("SELECT session_id, player_id, source_sha256, source_name FROM sessions"):
            if sha:
                owners[sha].add(owner)
            if name and "://" not in name and Path(name).suffix.lower() in _VIDEO_SUFFIXES:
                names[Path(name).name.lower()].append((sid, owner, sha))
    scope = {s["session_id"] for s in visible if not player_id or s["player_id"] == player_id}
    conflict = {s["session_id"] for s in visible if s["session_id"] in scope and len(owners.get(s.get("source_sha256"), ())) > 1}
    same_name = {sid for group in names.values() if len(group)>1 and any(not r[2] for r in group)
                 for sid, _, _ in group if sid in scope}
    data = store.db.list_duplicate_sessions(player_id, exclude_session_ids=store.history.hidden_session_ids())
    data.update(ownership_conflicts=sorted(conflict), unverified_names=sorted(same_name), recommended_cleanup_ids=[])
    snapshot = []
    for group in data["groups"]:
        members = [group["canonical"], *group["duplicates"]]
        for r in members:
            reason, stamps = _check_run(store, r, by_id, protected)
            if r["session_id"] in conflict:
                reason = "同一原片涉及多名学员，请先核对归属"
            if r["session_id"] in busy:
                reason = "分析或复核任务尚未结束"
            elif r["session_id"] == store._artifacts.get("session_id"):
                reason = "控制台当前场次"
            r["protected_reason"] = reason
            snapshot.append((r["session_id"], r["player_id"], r["source_sha256"], r.get("event_revision_id"),
                             group["canonical"]["session_id"], reason, stamps))
        for row in group["duplicates"]:
            if not row["protected_reason"] and group["canonical"]["protected_reason"]:
                row["protected_reason"] = "请先核对保留场次的状态与引用"
            if not row["protected_reason"]:
                data["recommended_cleanup_ids"].append(row["session_id"])
    data["preview_id"] = hashlib.sha256(json.dumps([player_id,snapshot], sort_keys=True).encode()).hexdigest()
    return data


def _verify_original(store, row):
    source = local_source(store.workspace, row["source_path"])
    if not source:
        raise ValueError("原片不可用，请重新扫描")
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != row["source_sha256"]:
        raise ValueError("原片内容已变化，请重新扫描")


def cleanup(store, ids, mode, player_id, preview_id, busy=()):
    if mode not in ("archive","delete") or not isinstance(ids, list) or not ids or not all(
            isinstance(s, str) and _SESSION_ID_SAFE_PATTERN.fullmatch(s) for s in ids):
        raise ValueError("请选择合法的重复场次")
    if not preview_id:
        raise ValueError("请先重新扫描重复录像")
    ids = list(dict.fromkeys(ids))
    root = store.ledger.root
    base, archive = root / "control_panel", root / "control_panel_duplicates_archive"
    if base.is_symlink() or archive.is_symlink():
        raise ValueError("训练目录无效")
    with store._state_lock, _REVIEW_LOCK, store.ledger.lock, store.db._lock:
        visible = store.list_sessions()
        active = store._artifacts.get("session_id")
        if active in ids:
            raise ValueError("不能清理当前场次")
        with closing(store.db._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            data = preview(store, player_id, visible, busy)
            if preview_id != data["preview_id"] or not set(ids).issubset(data["recommended_cleanup_ids"]):
                raise ValueError("归属、原片或复核状态已变化，或包含受保护场次，请重新扫描")
            for group in data["groups"]:
                selected = [r for r in group["duplicates"] if r["session_id"] in ids]
                if selected:
                    for r in [group["canonical"], *selected]:
                        _verify_original(store, r)
            if preview(store, player_id, visible, busy)["preview_id"] != preview_id:
                raise ValueError("核对期间记录已有更新，请重新扫描")
            stage = archive if mode == "archive" else root / (".cleanup-" + uuid.uuid4().hex)
            stage.mkdir(exist_ok=True)
            moved = []
            try:
                for sid in ids:
                    src, dst = base/sid, stage/sid
                    if dst.exists() or dst.is_symlink():
                        raise ValueError("已有同名归档，请先核对历史记录")
                    if mode == "archive":
                        conn.execute("""INSERT OR REPLACE INTO duplicate_archives
                            SELECT session_id,player_id,source_sha256,source_path FROM sessions WHERE session_id=?""", (sid,))
                    src.rename(dst)
                    moved.append((src,dst))
                    conn.execute("DELETE FROM sessions WHERE session_id=?", (sid,))
                conn.commit()
            except Exception:
                conn.rollback()
                for src,dst in reversed(moved):
                    dst.rename(src)
                raise
        if mode == "delete":
            shutil.rmtree(stage)
        with store._cache_lock:
            for sid in ids:
                store._session_meta_cache.pop(sid, None)
                store.ledger.cache.pop(sid, None)
            store._session_events_cache.clear()
        return dict(ok=True, mode=mode, cleaned_count=len(ids), db_deleted=len(ids),
                    cleaned_session_ids=ids, archive_dir=str(archive) if mode == "archive" else None)
