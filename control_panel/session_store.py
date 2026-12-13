"""Session discovery, event caching, artifact resolution, and manual review storage."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote

from analysis_metric_delivery import normalize_swing_event_for_delivery
from control_panel.db_store import (
    DEFAULT_PLAYER_ID,
    DEFAULT_PLAYER_NAME,
    _SESSION_ID_SAFE_PATTERN,
    _group_duplicate_sessions,
    normalize_stroke_side,
    SessionDatabase,
)
from control_panel.effective_events import effective_review_signature, load_effective_event_revision
from control_panel.player_history import PlayerHistoryWorkflow
from control_panel.training_history import _event_list
from control_panel.training_ledger import TrainingLedger
from control_panel.training_policy import eligible_for_training, training_status
from control_panel import duplicate_cleanup
from control_panel.recording_time import apply_clocks, clock_key, index_clock
from control_panel.video_context import local_source
from control_panel.settings import _session_capture_time
from control_panel.trajectory_refiner import SessionTrajectoryCache, refine_swing_trajectory
from manual_review_workflow import (
    discover_session_paths,
    load_review_state,
    process_manual_review,
)
from swing_session_summary import build_session_coaching_summary


LOG = logging.getLogger(__name__)


class SessionStore:
    """Manages historical session listing, event caching, and artifact paths."""

    def __init__(
        self,
        workspace: Path,
        state_lock: threading.RLock,
        artifacts_provider: Callable[[], Dict[str, str]],
    ):
        self.workspace = workspace
        self._state_lock = state_lock
        self._artifacts_provider = artifacts_provider
        self._cache_lock = threading.Lock()
        self._session_events_cache: Dict[str, Tuple[tuple, Dict[str, Any]]] = {}
        self._session_meta_cache: Dict[str, Dict[str, Any]] = {}
        self._file_hash_cache: Dict[Tuple[str, int, int, int, int, int], str] = {}
        self._trajectory_cache = SessionTrajectoryCache()
        self.db = SessionDatabase(self.workspace / "data" / "tennis_sessions.db")
        self.history = PlayerHistoryWorkflow(self.workspace, self.db)
        self.ledger = TrainingLedger(self.db, self.workspace)

    def _source_signature(self, raw_source: str):
        """Include replacement and in-place edits even if the manifest did not change."""
        src_str = str(raw_source or "").strip()
        if not src_str or "://" in src_str:
            return None
        candidate = Path(src_str)
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        if not candidate.is_file():
            fallback = self.workspace / "data" / "control_uploads" / Path(src_str).name
            if fallback.is_file():
                candidate = fallback
            else:
                return None
        try:
            resolved = candidate.resolve()
            st = resolved.stat()
        except OSError:
            return None
        return (str(resolved), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)

    def _file_sha256(self, raw_source: str) -> Optional[str]:
        """Compute cached SHA-256 of a local video source if it exists on disk."""
        cache_key = self._source_signature(raw_source)
        if cache_key is None:
            return None
        with self._cache_lock:
            cached = self._file_hash_cache.get(cache_key)
        if cached:
            return cached
        digest = hashlib.sha256()
        try:
            with open(cache_key[0], "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            return None
        hex_digest = digest.hexdigest()
        with self._cache_lock:
            self._file_hash_cache[cache_key] = hex_digest
        return hex_digest

    def _extract_manifest_source_meta(
        self,
        manifest_files: List[Path],
    ) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str], Optional[dict]]:
        """Extract source identity and the optional reader clock from a session manifest."""
        source_name: Optional[str] = None
        source_path: Optional[str] = None
        source_sha256: Optional[str] = None
        stream_id_val: Optional[str] = None
        processing_mode_val: Optional[str] = None
        if not manifest_files:
            return (None,) * 6
        try:
            with open(manifest_files[0], "r", encoding="utf-8") as f:
                m_data = json.load(f)
        except Exception:
            return (None,) * 6

        if not isinstance(m_data, dict):
            return (None,) * 6
        cap = m_data.get("capture") if isinstance(m_data.get("capture"), dict) else {}
        capture_clock = cap.get("recording_clock")
        sess_m = m_data.get("session") if isinstance(m_data.get("session"), dict) else {}
        src = cap.get("source") or sess_m.get("source")
        if src:
            src_str = str(src).strip()
            if "://" in src_str:
                source_name = src_str
            else:
                source_name = Path(src_str).name
                source_path = src_str
                source_sha256 = self._file_sha256(src_str)
        if not source_sha256:
            gc_bind = (sess_m.get("ground_calibration") or {}).get("binding") or {}
            gc_app_bind = (m_data.get("ground_calibration_application") or {}).get("input_binding") or {}
            for bind in (gc_bind, gc_app_bind):
                if isinstance(bind, dict) and bind.get("kind") == "video_sha256" and bind.get("source_id"):
                    source_sha256 = str(bind["source_id"]).strip().lower()
                    break
        stream_id_val = sess_m.get("stream_id")
        processing_mode_val = cap.get("processing_mode")
        return source_name, source_path, source_sha256, stream_id_val, processing_mode_val, capture_clock

    @property
    def _artifacts(self) -> Dict[str, str]:
        return self._artifacts_provider()

    def artifact_path(self, request_path: str) -> Path:
        relative = unquote(request_path).lstrip("/")
        candidate = (self.workspace / relative).resolve()
        if self.workspace not in candidate.parents:
            raise ValueError("非法文件路径")
        return candidate

    def live_preview_path(self) -> Optional[Path]:
        value = self._artifacts.get("preview_path")
        if not value:
            return None
        return self.artifact_path(value)

    def manual_review_paths(
        self,
        report_path: Optional[str] = None,
    ) -> Dict[str, Path]:
        if report_path:
            report = self.artifact_path(report_path)
            if report.suffix.lower() != ".html":
                raise ValueError("人工校准报告路径无效")
            paths = discover_session_paths(report.parent)
            if paths["report"].resolve() != report.resolve():
                raise ValueError("人工校准报告与会话不匹配")
            return paths
        with self._state_lock:
            session_dir = self._artifacts.get("session_dir")
        if not session_dir:
            raise RuntimeError("当前没有可供人工校准的分析会话")
        return discover_session_paths(self.artifact_path(session_dir))

    def manual_review_state(
        self,
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return load_review_state(self.manual_review_paths(report_path), include_edit_version=True)

    def session_events(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        with self._state_lock:
            active_session_id = self._artifacts.get("session_id")
            event_json_rel = self._artifacts.get("event_json")
            session_dir_rel = self._artifacts.get("session_dir")

        target_file = None
        session_dir = None
        target_session_id = session_id or active_session_id
        read_only_history = False

        if session_id:
            if not _SESSION_ID_SAFE_PATTERN.fullmatch(session_id):
                raise ValueError("无效的训练记录 ID")
            clean_id = session_id
            if active_session_id and clean_id == active_session_id and event_json_rel:
                candidate = self.workspace / event_json_rel
                if candidate.exists():
                    target_file = candidate
                    session_dir = (self.workspace / session_dir_rel) if session_dir_rel else candidate.parent
                    target_session_id = active_session_id
            if target_file is None:
                target_file = self.history.catalogue.event_path(clean_id)
                if target_file is not None:
                    session_dir = target_file.parent
                    standard_dir = self.workspace / "data" / "analysis_results" / "control_panel" / clean_id
                    read_only_history = session_dir != standard_dir.resolve()
        else:
            if event_json_rel:
                candidate = self.workspace / event_json_rel
                if candidate.exists():
                    target_file = candidate
                    session_dir = (self.workspace / session_dir_rel) if session_dir_rel else candidate.parent
                    target_session_id = active_session_id

            # A newly started session may not have published its first swing yet.
            if target_file is None and not active_session_id:
                base_dir = self.workspace / "data" / "analysis_results" / "control_panel"
                if base_dir.exists():
                    sessions = sorted(
                        [d for d in base_dir.iterdir() if d.is_dir() and not d.name.startswith(".")],
                        key=_session_capture_time,
                        reverse=True,
                    )
                    for s in sessions:
                        json_candidates = list(s.glob("*_swing_events.json"))
                        if json_candidates:
                            target_file = json_candidates[0]
                            session_dir = s
                            target_session_id = s.name
                            break

        if target_file is None or not target_file.exists():
            return self._empty_feed(target_session_id)

        resolved_sid = target_session_id or (session_dir.name if session_dir else None)
        try:
            st = target_file.stat()
            file_sig = (int(st.st_mtime_ns), int(st.st_size))
            file_ctime = st.st_ctime_ns
        except OSError:
            file_sig = file_ctime = None

        review_sig = effective_review_signature(target_file)
        cache_sig = (file_sig, file_ctime, review_sig)
        cache_key = f"{target_file}::{resolved_sid or ''}"
        if file_sig is not None:
            with self._cache_lock:
                cached = self._session_events_cache.get(cache_key)
                if cached is not None and cached[0] == cache_sig:
                    return dict(cached[1])

        try:
            with target_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError):
            return self._empty_feed(target_session_id)
        raw_events = _event_list(data)
        if raw_events is None:
            return self._empty_feed(target_session_id)
        revision = load_effective_event_revision(target_file, signature=review_sig)
        effective_events = revision["events"] if revision is not None else raw_events
        processed_events = []
        for ev in effective_events:
            event_item = dict(ev) if revision is not None else normalize_swing_event_for_delivery(ev)
            clip_rel = ev.get("clip_path")
            if clip_rel and session_dir:
                clip_path = (session_dir / clip_rel) if not Path(clip_rel).is_absolute() else Path(clip_rel)
                if clip_path.exists():
                    try:
                        event_item["clip_url"] = f"/artifacts/{quote(str(clip_path.resolve().relative_to(self.workspace)))}"
                    except ValueError:
                        pass
            
            freeze_rel = ev.get("impact_freeze_path")
            if freeze_rel and session_dir:
                freeze_path = (session_dir / freeze_rel) if not Path(freeze_rel).is_absolute() else Path(freeze_rel)
                if freeze_path.exists():
                    try:
                        event_item["impact_freeze_url"] = f"/artifacts/{quote(str(freeze_path.resolve().relative_to(self.workspace)))}"
                    except ValueError:
                        pass

            processed_events.append(event_item)

        summary = build_session_coaching_summary(processed_events)
        result = {
            "session_id": resolved_sid,
            "events": processed_events,
            "total_events": len(processed_events),
            "event_revision_id": revision["revision_id"] if revision is not None else None,
            "event_revision_source": revision["revision_source"] if revision is not None else "raw",
            "summary": summary,
        }
        if file_sig is not None:
            # The version belongs to this rendered snapshot, including late advice and revisions.
            result["feed_version"] = uuid.uuid4().hex
            with self._cache_lock:
                if len(self._session_events_cache) >= 32:
                    self._session_events_cache.pop(next(iter(self._session_events_cache)))
                self._session_events_cache[cache_key] = (cache_sig, result)
            if resolved_sid and not read_only_history:
                try:
                    ts = _session_capture_time(session_dir) if session_dir else target_file.stat().st_mtime
                    disp = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
                    self.db.upsert_session(
                        session_id=resolved_sid,
                        display_time=disp,
                        timestamp=ts,
                        events=raw_events,
                        json_mtime_ns=file_sig[0],
                        json_size=file_sig[1],
                        session_dir=str(session_dir) if session_dir else None,
                    )
                except Exception:
                    pass
        return dict(result)

    @staticmethod
    def _empty_feed(session_id):
        return {
            "session_id": session_id,
            "events": [],
            "total_events": 0,
            "summary": build_session_coaching_summary([]),
        }

    def session_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        events_res = self.session_events(session_id=session_id)
        return {
            "session_id": events_res.get("session_id"),
            "summary": events_res.get("summary") or {},
        }

    def list_sessions(self, *, include_deleted: bool = False) -> List[Dict[str, Any]]:
        base_dir = self.workspace / "data" / "analysis_results" / "control_panel"
        if not base_dir.exists():
            return []
        with self._state_lock:
            active_session_id = self._artifacts.get("session_id")

        db_sigs = self.db.get_session_signatures()
        db_source_status = self.db.get_session_source_status()
        sessions = []
        seen_names = set()
        for d in base_dir.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            seen_names.add(d.name)
            events_files = list(d.glob("*_swing_events.json"))
            manifest_files = list(d.glob("*_evidence_manifest.json"))

            ev_sig = ev_ctime = None
            if events_files:
                try:
                    ev_st = events_files[0].stat()
                    ev_sig = (int(ev_st.st_mtime_ns), int(ev_st.st_size))
                    ev_ctime = ev_st.st_ctime_ns
                except OSError:
                    ev_sig = None

            mf_sig = None
            if manifest_files:
                try:
                    mf_st = manifest_files[0].stat()
                    mf_sig = (int(mf_st.st_mtime_ns), int(mf_st.st_size))
                except OSError:
                    mf_sig = None

            review_sig = effective_review_signature(events_files[0]) if events_files else None
            status = training_status(d)
            meta_sig = (ev_sig, ev_ctime, mf_sig, review_sig, status)
            with self._cache_lock:
                cached_meta = self._session_meta_cache.get(d.name)
            if (cached_meta is not None and cached_meta.get("sig") == meta_sig
                    and db_sigs.get(d.name) == ev_sig
                    and cached_meta["media_sig"] == self._source_signature(cached_meta["source_path"])):
                entry = dict(cached_meta["data"])
                entry["is_active"] = (d.name == active_session_id)
                sessions.append(entry)
                continue

            ev_list: Optional[List[Dict[str, Any]]] = None
            event_count = 0
            if events_files:
                try:
                    with open(events_files[0], "r", encoding="utf-8") as f:
                        ev_data = json.load(f)
                    ev_list = _event_list(ev_data)
                    if ev_list is not None:
                        event_count = len(ev_list)
                except (OSError, ValueError, RecursionError):
                    pass

            (
                source_name,
                source_path,
                source_sha256,
                stream_id_val,
                processing_mode_val,
                capture_clock,
            ) = self._extract_manifest_source_meta(manifest_files)
            if not source_path and not source_name and ev_list is not None and isinstance(ev_data, dict):
                session = ev_data.get("session")
                raw_source = session.get("source") if isinstance(session, dict) else None
                original = local_source(self.workspace, raw_source)
                if original and raw_source and "://" not in str(raw_source):
                    source_name, source_path = original.name, str(original)
                    source_sha256 = self._file_sha256(source_path)
            # Retain the identity and cached OSD after the original is archived.
            stored = db_source_status.get(d.name) or {}
            if not source_sha256 and source_path and source_path == stored.get("source_path"):
                source_sha256 = stored.get("source_sha256")

            m = re.search(r"_(\d{8}T\d{6}Z)_", d.name)
            display_time = ""
            ts = d.stat().st_mtime
            if m:
                try:
                    dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                    display_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                    ts = dt.timestamp()
                except ValueError:
                    pass
            if not display_time:
                display_time = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

            index_status = "ready" if ev_list is not None and ev_sig is not None else "unavailable"
            if index_status == "ready" and db_sigs.get(d.name) != ev_sig:
                try:
                    self.db.upsert_session(
                        session_id=d.name,
                        display_time=display_time,
                        timestamp=ts,
                        events=ev_list,
                        source_name=source_name,
                        source_path=source_path,
                        source_sha256=source_sha256,
                        stream_id=stream_id_val,
                        processing_mode=processing_mode_val,
                        json_mtime_ns=ev_sig[0],
                        json_size=ev_sig[1],
                        session_dir=str(d),
                    )
                except (sqlite3.Error, TypeError, ValueError) as exc:
                    LOG.warning("Session index deferred: %s (%s)", d.name, type(exc).__name__)
                    index_status = "deferred"
            elif index_status == "ready" and d.name in db_source_status and (source_sha256 or source_name or source_path):
                cur_meta = db_source_status[d.name]
                need_backfill = (
                    (source_sha256 and not cur_meta.get("source_sha256"))
                    or (source_name and not cur_meta.get("source_name"))
                    or (source_path and not cur_meta.get("source_path"))
                )
                if need_backfill:
                    try:
                        self.db.update_session_source_meta(
                            d.name,
                            source_name=source_name,
                            source_path=source_path,
                            source_sha256=source_sha256,
                        )
                    except sqlite3.Error as exc:
                        LOG.warning("Session source index deferred: %s (%s)", d.name, type(exc).__name__)
                        index_status = "deferred"

            revision = None
            if events_files and ev_list is not None:
                revision = load_effective_event_revision(events_files[0], signature=review_sig)
                if revision is not None:
                    event_count = len(revision["events"])

            meta_data = {
                "training_status": status,
                "index_status": index_status,
                "event_revision_source": revision["revision_source"] if revision else "raw",
                "session_id": d.name,
                "display_time": display_time,
                "timestamp": ts,
                "event_count": event_count,
                "source_name": source_name,
                "source_sha256": source_sha256,
            }
            original = local_source(self.workspace, source_path) if source_path else None
            if original and (not source_sha256 or self._file_sha256(str(original)) != source_sha256):
                original = None
            if index_status == "ready" and (original or capture_clock):
                index_clock(self.db, clock_key(meta_data), path=original, capture=capture_clock)
            media_sig = self._source_signature(source_path)
            if index_status == "ready":
                with self._cache_lock:
                    self._session_meta_cache[d.name] = {
                        "sig": meta_sig, "media_sig": media_sig, "source_path": source_path, "data": meta_data,
                    }

            entry = dict(meta_data)
            entry["is_active"] = (d.name == active_session_id)
            sessions.append(entry)

        player_map = self.db.get_session_player_map()
        for entry in sessions:
            p_info = player_map.get(entry["session_id"])
            entry["player_id"] = p_info["player_id"] if p_info else DEFAULT_PLAYER_ID
            entry["player_name"] = p_info["player_name"] if p_info else DEFAULT_PLAYER_NAME
            entry["view_mode"] = p_info.get("view_mode", "single_view") if p_info else "single_view"

        if not include_deleted:
            hidden_sessions = self.history.hidden_session_ids()
            sessions = [entry for entry in sessions if entry["session_id"] not in hidden_sessions]
        _, dedup_summary = _group_duplicate_sessions([row for row in sessions if eligible_for_training(row)])
        kept_map = dedup_summary["kept_duplicates_map"]
        hidden_set = set(dedup_summary["hidden_session_ids"])
        for entry in sessions:
            sid = entry["session_id"]
            dup_siblings = kept_map.get(sid)
            if dup_siblings:
                entry["duplicate_count"] = len(dup_siblings)
                entry["source_group_size"] = 1 + len(dup_siblings)
                entry["is_duplicate"] = False
            elif sid in hidden_set:
                entry["duplicate_count"] = 0
                entry["source_group_size"] = 1
                entry["is_duplicate"] = True
            else:
                entry["duplicate_count"] = 0
                entry["source_group_size"] = 1
                entry["is_duplicate"] = False

        with self._cache_lock:
            stale_keys = [k for k in self._session_meta_cache if k not in seen_names]
            for k in stale_keys:
                del self._session_meta_cache[k]

        with self.db._lock, closing(self.db._connect()) as conn:
            apply_clocks(conn, sessions)
        sessions.sort(key=lambda s: s["timestamp"], reverse=True)
        self.ledger.sync(sessions)
        return sessions

    def growth(self, player_id, session_id=None):
        return self.ledger.timeline(player_id, self.list_sessions(), session_id)

    def list_players(self) -> List[Dict[str, Any]]:
        counts = self.ledger.recording_counts(self.list_sessions())
        return [dict(p, training_count=counts.get(p["player_id"], 0))
                for p in self.db.list_players(exclude_session_ids=self.history.hidden_session_ids())]

    def create_or_update_player(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.db.create_or_update_player(
            display_name=payload.get("display_name") or "",
            player_id=payload.get("player_id"),
            dominant_hand=payload.get("dominant_hand") or "right",
            notes=payload.get("notes") or "",
        )

    def assign_session_player(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.db.assign_session_player(
            session_id=str(payload.get("session_id") or ""),
            player_id=str(payload.get("player_id") or DEFAULT_PLAYER_ID),
            expected_player_id=payload.get("expected_player_id"),
        )

    def assign_sessions_player_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_ids = payload.get("session_ids")
        if not isinstance(session_ids, list):
            raise ValueError("session_ids 必须是列表")
        return self.db.assign_sessions_player_batch(
            session_ids=[str(x) for x in session_ids],
            player_id=str(payload.get("player_id") or DEFAULT_PLAYER_ID),
        )

    def compare_player_sessions(
        self,
        player_id: Optional[str] = None,
        stroke_type: Optional[str] = None,
        *,
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        return self.db.compare_player_sessions(
            player_id=player_id or DEFAULT_PLAYER_ID,
            stroke_type=stroke_type, days=days, dedup=dedup,
            exclude_session_ids=self._analysis_exclusions(),
        )

    def get_player_global_profile(
        self,
        player_id: Optional[str] = None,
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        return self.db.get_player_global_profile(
            player_id=player_id or DEFAULT_PLAYER_ID,
            days=days,
            dedup=dedup,
            exclude_session_ids=self._analysis_exclusions(),
        )

    def _analysis_exclusions(self):
        rows = self.list_sessions(include_deleted=True)
        unindexed = {row["session_id"] for row in rows if row["index_status"] != "ready"}
        return self.history.hidden_session_ids() | unindexed

    def _resolve_session_dir(self, session_id: str, stored_dir: Optional[str] = None) -> Path:
        if stored_dir:
            p = Path(stored_dir)
            if p.exists():
                return p
        return self.workspace / "data" / "analysis_results" / "control_panel" / session_id

    def get_swing_trajectory(self, session_id: str, event_id: int) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid or not _SESSION_ID_SAFE_PATTERN.match(sid):
            raise ValueError(f"非法 session_id: {sid}")
        sessions = self.list_sessions(include_deleted=True)
        if any(row["session_id"] == sid and row["index_status"] != "ready" for row in sessions):
            raise ValueError("场次索引不可用，请核对分析文件后刷新")
        rec = self.db.get_swing_event_record(sid, int(event_id))
        if rec is None:
            raise FileNotFoundError(f"未找到挥拍记录: {sid} #{event_id}")
        s_dir = self._resolve_session_dir(sid, rec.get("session_dir"))
        frames_idx = self._trajectory_cache.load_frames_index(s_dir)
        return refine_swing_trajectory(
            rec,
            frames_idx,
            dominant_hand=str(rec.get("dominant_hand") or "right"),
            include_series=True,
        )

    def get_player_trajectory_summary(
        self,
        player_id: Optional[str] = None,
        stroke_side: str = "forehand",
        days: Optional[int] = None,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        side_key = normalize_stroke_side(stroke_side or "forehand")
        profile = self.get_player_global_profile(player_id=player_id, days=days, dedup=dedup)
        dom_hand = str((profile.get("player") or {}).get("dominant_hand") or "right")
        swings = (profile.get(side_key) or {}).get("swings") or []
        frames_by_sid: Dict[str, Dict[int, Dict[str, Any]]] = {}
        items: List[Dict[str, Any]] = []
        tier_counts = {"A": 0, "B": 0, "C": 0}
        requested: Dict[str, set] = {}
        for sw in swings:
            requested.setdefault(sw["session_id"], set()).add(sw["event_id"])
        records = self.db.get_swing_event_records(requested)
        for sw in swings:
            sid = str(sw["session_id"])
            eid = int(sw["event_id"])
            rec = records.get((sid, eid))
            if rec is None:
                continue
            payload = json.loads(rec["payload_json"])
            if payload.get("event_revision_id") != sw.get("event_revision_id"):
                continue
            rec["payload"] = payload
            if sid not in frames_by_sid:
                s_dir = self._resolve_session_dir(sid, rec.get("session_dir"))
                frames_by_sid[sid] = self._trajectory_cache.load_frames_index(s_dir)
            diag = refine_swing_trajectory(
                rec,
                frames_by_sid[sid],
                dominant_hand=dom_hand,
                include_series=False,
            )
            t_key = diag.get("tier") or "B"
            if t_key in tier_counts:
                tier_counts[t_key] += 1
            items.append(diag)
        return {
            "player": profile.get("player"),
            "stroke_side": side_key,
            "count": len(items),
            "tier_counts": tier_counts,
            "swings": items,
        }

    def list_duplicate_sessions(self, player_id=None, busy=()):
        visible = self.list_sessions()
        with self.db._lock:
            return duplicate_cleanup.preview(self, player_id, visible, busy)

    def cleanup_duplicate_sessions(self, session_ids, mode="archive", *, player_id=None, preview_id=None, busy=()):
        return duplicate_cleanup.cleanup(self, session_ids, mode, player_id, preview_id, busy)

    def evaluate_manual_review(
        self,
        payload: Dict[str, Any],
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return process_manual_review(
            self.manual_review_paths(report_path),
            payload,
        )

    def save_coach_review(self, **kwargs) -> Dict[str, Any]:
        return self.db.save_coach_review(**kwargs)

    def get_latest_coach_review(self, player_id: str, stroke_side: str = "forehand") -> Optional[Dict[str, Any]]:
        return self.db.get_latest_coach_review(player_id, stroke_side)

    def list_coach_reviews(self, player_id: str, stroke_side: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        return self.db.list_coach_reviews(player_id, stroke_side, limit)


