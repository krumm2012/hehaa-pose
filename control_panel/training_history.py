"""Join SQLite training sessions to their on-disk evidence."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

from control_panel.db_store import (
    DEFAULT_PLAYER_ID,
    DEFAULT_PLAYER_NAME,
    SessionDatabase,
    _SESSION_ID_SAFE_PATTERN,
    _utc_now_iso,
    classify_stroke_category,
)
from session_evidence_bundle import EVIDENCE_BUNDLE_SCHEMA_VERSION
from control_panel.recording_time import apply_clocks


_EVENT_SUFFIX = "_swing_events.json"
_MANIFEST_SUFFIX = "_evidence_manifest.json"
_LEGACY_EVENT_NAMES = {"events.json", "final_events.json"}
_STROKES = ("forehand", "single_handed_backhand", "two_handed_backhand", "other")
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_SESSION_FIELDS = ("session_id", "source", "stream_id", "stream_label", "started_at", "started_at_unix_ns")


@dataclass(frozen=True)
class _Snapshot:
    version: Tuple[int, int, int, int, int]
    session: Dict[str, Any]
    event_count: int
    strokes: Dict[str, int]
    preview_paths: Tuple[str, ...]
    valid_event_ids: bool


@dataclass(frozen=True)
class _SessionFiles:
    events_path: Path
    snapshot: _Snapshot
    session: Dict[str, Any]
    manifest_path: Optional[Path]
    manifest: Dict[str, Any]
    archived: bool

    @property
    def directory(self) -> Path:
        return (self.manifest_path or self.events_path).parent

    @property
    def signature(self) -> Tuple[int, int]:
        return self.snapshot.version[:2]


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _session_id(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and _SESSION_ID_SAFE_PATTERN.fullmatch(value) else None


def _file_version(path: Path) -> Tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, RecursionError, ValueError):
        return None


def _event_list(document: Any) -> Optional[List[Dict[str, Any]]]:
    events = document if isinstance(document, list) else _mapping(document).get("events")
    return events if isinstance(events, list) and all(isinstance(event, dict) for event in events) else None


@lru_cache(maxsize=128)
def _read_snapshot(path: Path, version: Tuple[int, int, int, int, int]) -> Optional[_Snapshot]:
    document = _load_json(path)
    events = _event_list(document)
    if events is None or _file_version(path) != version:
        return None
    metadata = _mapping(_mapping(document).get("session"))
    session = {}
    for key in _SESSION_FIELDS:
        value = metadata.get(key)
        if type(value) is int or (isinstance(value, str) and len(value) <= 4096):
            session[key] = value
    if metadata.get("session_id") is not None and "session_id" not in session:
        session["session_id"] = ""
    ids = set()
    strokes = dict.fromkeys(_STROKES, 0)
    previews = []
    for event in events:
        event_id = event.get("event_id")
        if type(event_id) is int and -(2 ** 63) <= event_id < 2 ** 63:
            ids.add(event_id)
        if not event.get("is_shadow_swing"):
            strokes[classify_stroke_category(event.get("stroke_type"))] += 1
        preview = event.get("impact_freeze_path")
        if len(previews) < 16 and isinstance(preview, str) and 0 < len(preview) <= 4096:
            previews.append(preview)
    return _Snapshot(version, session, len(events), strokes, tuple(previews), len(ids) == len(events))


def _safe_file(raw: Any, directory: Path, boundary: Path, suffixes: set[str]) -> Optional[Path]:
    if not isinstance(raw, (str, Path)) or not raw:
        return None
    try:
        path = (directory / raw).resolve()
        if boundary in path.parents and path.suffix.lower() in suffixes and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _artifact_entries(document: Dict[str, Any], role: str) -> List[Dict[str, Any]]:
    entries = document.get("artifacts")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("role") == role]


def _manifest_event_path(path: Path, document: Dict[str, Any]) -> Optional[Path]:
    entries = _artifact_entries(document, "event_snapshot")
    if len(entries) == 1:
        return _safe_file(entries[0].get("path"), path.parent, path.parent, {".json"})
    if entries:
        return None
    if path.name.endswith(_MANIFEST_SUFFIX):
        names = (path.name[:-len(_MANIFEST_SUFFIX)] + _EVENT_SUFFIX,)
    else:
        names = tuple(_LEGACY_EVENT_NAMES)
    matches = {target for name in names if (target := _safe_file(name, path.parent, path.parent, {".json"}))}
    return matches.pop() if len(matches) == 1 else None


def _capture_timestamp(session_id: str, files: _SessionFiles, row: Dict[str, Any]) -> float:
    try:
        ns = int(files.session.get("started_at_unix_ns") or 0)
        if ns > 0:
            stamp = ns / 1_000_000_000
            datetime.fromtimestamp(stamp, timezone.utc)
            return stamp
        if files.session.get("started_at"):
            parsed = datetime.fromisoformat(files.session["started_at"].replace("Z", "+00:00"))
            return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
        match = re.search(r"_(\d{8}T\d{6}Z)_", session_id)
        if match:
            return datetime.strptime(match[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (AttributeError, OSError, OverflowError, TypeError, ValueError):
        pass
    return float(row.get("timestamp") or files.signature[0] / 1_000_000_000)


def _display_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _source_label(raw: Any) -> Optional[str]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    value = raw.strip()
    if "://" in value:
        return "实时流"
    return Path(value.replace("\\", "/")).name or None


class TrainingHistory:
    def __init__(self, workspace: Path, db: SessionDatabase):
        self.workspace = workspace.resolve()
        self.results = (self.workspace / "data" / "analysis_results").resolve()
        self.db = db

    def _database_rows(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, int]]]:
        with self.db._lock, closing(self.db._connect()) as conn:
            conn.execute("BEGIN")
            rows = {
                row["session_id"]: dict(row)
                for row in conn.execute(
                    "SELECT s.*, p.display_name AS player_name FROM sessions s "
                    "LEFT JOIN players p ON s.player_id = p.player_id"
                )
            }
            apply_clocks(conn, rows.values(), project=True)
            strokes = defaultdict(lambda: dict.fromkeys(_STROKES, 0))
            for row in conn.execute(
                "SELECT session_id, stroke_type, COUNT(*) AS count FROM swing_events "
                "WHERE is_shadow_swing = 0 GROUP BY session_id, stroke_type"
            ):
                strokes[row["session_id"]][classify_stroke_category(row["stroke_type"])] += row["count"]
        return rows, strokes

    def _stored_directory(self, raw: Optional[str]) -> Optional[Path]:
        if not raw:
            return None
        try:
            directory = (self.workspace / raw).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        return directory if directory == self.results or self.results in directory.parents else None

    def _file_records(self, rows: Dict[str, Dict[str, Any]]) -> Dict[str, Optional[_SessionFiles]]:
        if self.workspace not in self.results.parents:
            return {}
        stored_ids = defaultdict(list)
        for sid, row in rows.items():
            directory = self._stored_directory(row.get("session_dir"))
            if directory is not None and _session_id(sid):
                stored_ids[directory].append(sid)

        paths = set()
        manifests = defaultdict(list)
        for parent, dirs, names in os.walk(self.results, followlinks=False):
            directory = Path(parent)
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            for name in names:
                if name.startswith("."):
                    continue
                if name in _LEGACY_EVENT_NAMES or name.endswith(_EVENT_SUFFIX):
                    path = _safe_file(name, directory, directory, {".json"})
                    if path:
                        paths.add(path)
                elif name == "evidence_manifest.json" or name.endswith(_MANIFEST_SUFFIX):
                    path = _safe_file(name, directory, directory, {".json"})
                    if not path:
                        continue
                    manifest = _mapping(_load_json(path))
                    if manifest.get("schema_version") != EVIDENCE_BUNDLE_SCHEMA_VERSION:
                        continue
                    target = _manifest_event_path(path, manifest)
                    if target:
                        paths.add(target)
                        manifests[target].append((path, manifest))

        snapshots_by_dir = defaultdict(set)
        for path in paths:
            snapshots_by_dir[path.parent].add(path)

        files_by_id = {}
        for path in sorted(paths):
            try:
                snapshot = _read_snapshot(path, _file_version(path))
            except OSError:
                continue
            if snapshot is None:
                continue
            path_manifests = manifests[path]
            manifest_path, manifest = path_manifests[0] if path_manifests else (None, {})
            claims = [snapshot.session.get("session_id")]
            for _, bundle in path_manifests:
                claims.extend((_mapping(bundle.get("session")).get("session_id"), bundle.get("bundle_id")))
            explicit_ids = {_session_id(claim) for claim in claims if claim is not None}
            invalid_identity = None in explicit_ids
            explicit_ids.discard(None)
            directory = (manifest_path or path).parent
            archived = self.results / "control_panel_duplicates_archive" in path.parents
            if not explicit_ids:
                relative = path.relative_to(self.workspace).as_posix()
                sid = f"legacy_{sha256(relative.encode('utf-8')).hexdigest()[:24]}"
                standard = directory.parent in (
                    self.results / "control_panel", self.results / "control_panel_duplicates_archive",
                )
                previous_ids = stored_ids[directory]
                peers = snapshots_by_dir[path.parent]
                if sid not in rows and len(peers) == 1:
                    if standard and _session_id(directory.name):
                        sid = directory.name
                    elif len(previous_ids) == 1:
                        previous = rows[previous_ids[0]]
                        if snapshot.version[:2] == (previous["json_mtime_ns"], previous["json_size"]):
                            sid = previous_ids[0]
                if standard and path.name in _LEGACY_EVENT_NAMES and any(
                    other.name.endswith(_EVENT_SUFFIX) for other in peers
                ):
                    continue
                explicit_ids.add(sid)

            if invalid_identity or len(explicit_ids) != 1 or len(path_manifests) > 1 or not snapshot.valid_event_ids:
                for sid in explicit_ids:
                    files_by_id[sid] = None
                continue
            sid = explicit_ids.pop()
            if sid in files_by_id:
                files_by_id[sid] = None
                continue
            files_by_id[sid] = _SessionFiles(
                path, snapshot, {**snapshot.session, **_mapping(manifest.get("session"))},
                manifest_path, manifest, archived,
            )
        return files_by_id

    def _role_file(self, files: _SessionFiles, role: str, suffixes: set[str]) -> Optional[Path]:
        entries = _artifact_entries(files.manifest, role)
        if len(entries) != 1:
            return None
        boundary = self.workspace if role == "source_video" else files.directory
        return _safe_file(entries[0].get("path"), files.directory, boundary, suffixes)

    def _source_file(self, files: _SessionFiles, row: Dict[str, Any]) -> Optional[Path]:
        path = self._role_file(files, "source_video", _VIDEO_SUFFIXES)
        if path:
            return path
        capture = _mapping(files.manifest.get("capture"))
        for raw in (capture.get("source"), files.session.get("source"), row.get("source_path")):
            if not isinstance(raw, str) or "://" in raw:
                continue
            for base in (self.workspace, files.directory):
                path = _safe_file(raw, base, self.workspace, _VIDEO_SUFFIXES)
                if path:
                    return path
        return None

    def _source_name(
        self, files: Optional[_SessionFiles], row: Dict[str, Any], source_file: Optional[Path],
    ) -> Optional[str]:
        if source_file:
            return source_file.name
        if not files:
            return _source_label(row.get("source_name") or row.get("source_path"))
        capture = _mapping(files.manifest.get("capture"))
        return _source_label(
            files.session.get("stream_label") or capture.get("source")
            or files.session.get("source") or row.get("source_name") or row.get("source_path")
        )

    def _url(self, path: Path) -> str:
        return "/artifacts/" + quote(path.relative_to(self.workspace).as_posix())

    def _links(self, files: _SessionFiles, source_file: Optional[Path]) -> Tuple[Dict[str, str], Optional[str]]:
        name = files.events_path.name
        if name.endswith(_EVENT_SUFFIX):
            prefix = name[:-len(_EVENT_SUFFIX)]
        else:
            prefix = "" if name == "events.json" else files.events_path.stem.removesuffix("_events")
        report = self._role_file(files, "report", {".html"})
        if not report:
            names = (f"{prefix}_swing_report.html", f"{prefix}_report.html") if prefix else ("report.html",)
            for candidate in names:
                report = _safe_file(candidate, files.directory, files.directory, {".html"})
                if report:
                    break
        video = self._role_file(files, "annotated_video", _VIDEO_SUFFIXES)
        if not video and prefix:
            for candidate in (f"{prefix}_live.mp4", f"{prefix}.mp4"):
                video = _safe_file(candidate, files.directory, files.directory, _VIDEO_SUFFIXES)
                if video:
                    break
        preview = self._role_file(files, "roi_preview", _IMAGE_SUFFIXES)
        if not preview and prefix:
            preview = _safe_file(f"{prefix}_swing_report_roi_preview.jpg", files.directory, files.directory, _IMAGE_SUFFIXES)
        if not preview:
            for path in files.snapshot.preview_paths:
                preview = _safe_file(path, files.events_path.parent, files.directory, _IMAGE_SUFFIXES)
                if preview:
                    break
        paths = {
            "events": files.events_path, "manifest": files.manifest_path, "report": report,
            "analysis_video": video, "source_video": source_file,
        }
        return {role: self._url(path) for role, path in paths.items() if path}, self._url(preview) if preview else None

    def records(self) -> List[Dict[str, Any]]:
        rows, stroke_counts = self._database_rows()
        files_by_id = self._file_records(rows)
        result = []
        for sid in rows.keys() | files_by_id.keys():
            row = rows.get(sid, {})
            files = files_by_id.get(sid)
            strokes = dict.fromkeys(_STROKES, 0)
            if row:
                strokes.update(stroke_counts.get(sid, {}))
                timestamp, display_time, event_count = row["timestamp"], row["display_time"], row["event_count"]
            elif files:
                strokes.update(files.snapshot.strokes)
                timestamp = _capture_timestamp(sid, files, row)
                display_time, event_count = _display_time(timestamp), files.snapshot.event_count
            else:
                timestamp, display_time, event_count = 0.0, "", 0

            source_file = self._source_file(files, row) if files else None
            links, preview_url = self._links(files, source_file) if files else ({}, None)
            if files:
                status = "archived" if files.archived else "available"
            else:
                status = "conflict" if sid in files_by_id else "missing"
            deletion_snapshot = None
            if (row and files and status == "available" and event_count == files.snapshot.event_count
                    and not preview_url and not ({"source_video", "analysis_video"} & links.keys())):
                identity = (files.events_path.relative_to(self.workspace).as_posix(), files.snapshot.version)
                deletion_snapshot = sha256(repr(identity).encode()).hexdigest()
            result.append({
                "session_id": sid,
                "player_id": row.get("player_id") or DEFAULT_PLAYER_ID,
                "player_name": row.get("player_name") or DEFAULT_PLAYER_NAME,
                "timestamp": float(timestamp),
                "time_basis": row.get("time_basis", "analysis"),
                "display_time": display_time,
                "source_name": self._source_name(files, row, source_file),
                "event_count": event_count,
                "registered": bool(row),
                "file_status": status,
                "deletion_snapshot": deletion_snapshot,
                "needs_reindex": bool(files and not files.archived and (
                    not row or files.signature != (row["json_mtime_ns"], row["json_size"])
                    or files.directory != self._stored_directory(row.get("session_dir"))
                )),
                "strokes": strokes,
                "links": links,
                "preview_url": preview_url,
            })
        return sorted(result, key=lambda entry: (entry["timestamp"], entry["session_id"]), reverse=True)

    def record(self, session_id: str) -> Optional[Dict[str, Any]]:
        return next((entry for entry in self.records() if entry["session_id"] == session_id), None)

    def event_paths(self, session_ids: Iterable[str]) -> Dict[str, Path]:
        selected = {sid for sid in session_ids if _session_id(sid)}
        if not selected:
            return {}
        rows, _ = self._database_rows()
        return {
            sid: files.events_path
            for sid, files in self._file_records(rows).items()
            if sid in selected and files
        }

    def event_path(self, session_id: str) -> Optional[Path]:
        return self.event_paths((session_id,)).get(session_id)

    def _index_snapshot(self, sid: str, files: _SessionFiles) -> str:
        # The same lock covers upserts from the live SessionStore.
        with self.db._lock, closing(self.db._connect()) as conn:
            if _file_version(files.events_path) != files.snapshot.version:
                return "errors"
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
            previous = dict(row) if row else {}
            if row and files.signature == (row["json_mtime_ns"], row["json_size"]):
                if files.directory == self._stored_directory(row["session_dir"]):
                    return "unchanged"
                with conn:
                    conn.execute(
                        "UPDATE sessions SET session_dir = ?, updated_at = ? WHERE session_id = ?",
                        (str(files.directory), _utc_now_iso(), sid),
                    )
                return "updated"

            events = _event_list(_load_json(files.events_path))
            if events is None or _file_version(files.events_path) != files.snapshot.version:
                return "errors"
            timestamp = _capture_timestamp(sid, files, previous)
            source = self._source_file(files, previous)
            capture = _mapping(files.manifest.get("capture"))
            source_entries = _artifact_entries(files.manifest, "source_video")
            source_digest = None
            if source and len(source_entries) == 1 and source == self._role_file(files, "source_video", _VIDEO_SUFFIXES):
                source_digest = source_entries[0].get("sha256")
            archive = conn.execute("SELECT * FROM duplicate_archives WHERE session_id=?", (sid,)).fetchone()
            if archive:
                source_digest = archive["source_sha256"]
            self.db.upsert_session(
                session_id=sid,
                player_id=archive["player_id"] if archive else None,
                display_time=_display_time(timestamp),
                timestamp=timestamp,
                events=events,
                source_name=self._source_name(files, previous, source),
                source_path=archive["source_path"] if archive else str(source) if source else None,
                source_sha256=source_digest if isinstance(source_digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", source_digest) else None,
                stream_id=files.session.get("stream_id") if isinstance(files.session.get("stream_id"), str) else None,
                processing_mode=capture.get("processing_mode") if isinstance(capture.get("processing_mode"), str) else None,
                json_mtime_ns=files.signature[0],
                json_size=files.signature[1],
                session_dir=str(files.directory),
            )
            if archive:
                with conn:
                    conn.execute("DELETE FROM duplicate_archives WHERE session_id=?", (sid,))
        return "updated" if row else "added"

    def restore_archive(self, session_id: str) -> None:
        if not _session_id(session_id):
            raise ValueError("训练记录 ID 无效")
        active_root = self.results / "control_panel"
        archive_root = self.results / "control_panel_duplicates_archive"
        destination = active_root / session_id
        with self.db._lock:
            rows, _ = self._database_rows()
            files = self._file_records(rows).get(session_id)
            if files is None or active_root.is_symlink():
                raise ValueError("归档训练不存在或文件存在冲突")
            source = files.directory
            restored = files
            if files.archived:
                if (source.parent != archive_root or archive_root.is_symlink()
                        or destination.exists() or destination.is_symlink()):
                    raise ValueError("归档目录无效，或恢复位置已存在同名目录")
                restored = replace(
                    files,
                    events_path=destination / files.events_path.relative_to(source),
                    manifest_path=destination / files.manifest_path.relative_to(source) if files.manifest_path else None,
                    archived=False,
                )
                active_root.mkdir(exist_ok=True)
                source.rename(destination)
            elif source != destination:
                raise ValueError("该记录不在归档区，请重新扫描")
            try:
                if self._index_snapshot(session_id, restored) == "errors":
                    raise ValueError("训练文件在恢复期间发生变化")
            except (OSError, OverflowError, TypeError, ValueError, sqlite3.Error) as exc:
                if files.archived:
                    destination.rename(source)
                    raise ValueError("入库失败，训练已退回归档。") from exc
                raise ValueError("训练未能完成入库，请重新扫描。") from exc

    def reindex(self, exclude_session_id: Optional[str] = None) -> Dict[str, int]:
        rows, _ = self._database_rows()
        files_by_id = self._file_records(rows)
        outcome = dict.fromkeys(
            ("added", "updated", "unchanged", "errors", "skipped_active", "archived", "conflicts", "missing"), 0,
        )
        outcome["missing"] = len(rows.keys() - files_by_id.keys())
        for sid, files in files_by_id.items():
            if sid == exclude_session_id:
                key = "skipped_active"
            elif files is None:
                key = "conflicts"
            elif files.archived:
                key = "archived"
            else:
                try:
                    key = self._index_snapshot(sid, files)
                except (OSError, OverflowError, TypeError, ValueError, sqlite3.Error):
                    key = "errors"
            outcome[key] += 1
        return outcome
