"""SQLite persistence for tennis sessions, players, swing events, and cross-session comparison.

Pure helpers live in db_common / db_analytics and are re-exported here for compatibility."""

from __future__ import annotations

import json
import sqlite3
import statistics
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Tuple
from analysis_metric_delivery import normalize_swing_event_for_delivery
from control_panel.db_common import (
    _GLOBAL_METRIC_SPECS,
    DEFAULT_PLAYER_ID,
    DEFAULT_PLAYER_NAME,
    MAX_PLAUSIBLE_RACKET_SPEED_PX_S,
    _BACKHAND_SUBTYPES,
    _EXACT_COMPARE_LABELS,
    _PLAYER_ID_MAX_LENGTH,
    _PLAYER_ID_PATTERN,
    _SESSION_ID_SAFE_PATTERN,
    _STROKE_CATEGORY_BY_LABEL,
    _VIDEO_SUFFIXES,
    _classify_stroke_side,
    _compute_iqr,
    _compute_quantiles,
    _review_swing_refs,
    _safe_float,
    _safe_int,
    _stroke_sql_clause,
    classify_stroke_category,
    normalize_stroke_side,
)
from control_panel.effective_events import event_reference, find_reviewed_event_path, load_effective_event_revision
from control_panel.db_analytics import (
    _analyze_side_patterns,
    _compute_fatigue_split,
    _compute_personal_attribution,
    _extract_payload_media_urls,
    _extract_swing_warnings,
    _sanitize_racket_speeds,
    _select_video_presets,
)


def _visible_sessions_clause(excluded: Collection[str]) -> Tuple[str, Tuple[str, ...]]:
    ids = tuple(excluded)
    if not ids:
        return "", ()
    placeholders = ", ".join("?" for _ in ids)
    return f" AND s.session_id NOT IN ({placeholders})", ids

def _session_dedup_key(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (dedup_key, match_by, human_label) for local video sessions; None for live streams."""
    sha = str(row.get("source_sha256") or "").strip().lower()
    src_name = str(row.get("source_name") or "").strip()
    if sha:
        label = Path(src_name).name if src_name else f"sha256:{sha[:12]}"
        return f"sha256:{sha}", "source_sha256", label
    lower_src = src_name.lower()
    if src_name and "://" not in lower_src and Path(src_name).suffix.lower() in _VIDEO_SUFFIXES:
        base = Path(src_name).name
        return f"name:{base.lower()}", "source_name", base
    return None, None, None

def _canonical_session_rank(row: Dict[str, Any]) -> Tuple[int, int, int, int, float]:
    """Prefer a published review, then dual view, event counts and recency."""
    is_dual = 1 if (row.get("is_dual_view") or str(row.get("view_mode") or "") == "dual_view") else 0
    matched = int(row.get("forehand_count") or 0) + int(row.get("backhand_count") or 0)
    ev_cnt = int(row.get("event_count") or 0)
    ts = float(row.get("timestamp") or 0.0)
    reviewed = {"manual": 2, "ai": 1}.get(row.get("event_revision_source"), 0)
    return (reviewed, is_dual, max(matched, ev_cnt), ev_cnt, ts)

def _group_duplicate_sessions(
    rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Group sessions that share the same source video and choose one canonical session per group."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_key: Dict[str, Tuple[str, str]] = {}
    order_keys: List[str] = []

    for idx, row in enumerate(rows):
        dkey, match_by, label = _session_dedup_key(row)
        if not dkey:
            dkey = f"unique:{row.get('session_id') or idx}"
            match_by = "unique"
            label = str(row.get("source_name") or row.get("session_id") or "")
        if dkey not in buckets:
            buckets[dkey] = []
            meta_by_key[dkey] = (match_by or "unique", label or "")
            order_keys.append(dkey)
        buckets[dkey].append(row)

    kept_ids = set()
    kept_duplicates_map: Dict[str, List[str]] = {}
    duplicate_groups: List[Dict[str, Any]] = []
    hidden_ids: List[str] = []

    for dkey in order_keys:
        grp = buckets[dkey]
        if len(grp) <= 1:
            kept_ids.add(str(grp[0]["session_id"]))
            continue
        sorted_grp = sorted(grp, key=_canonical_session_rank, reverse=True)
        canonical = sorted_grp[0]
        dups = sorted_grp[1:]
        c_sid = str(canonical["session_id"])
        kept_ids.add(c_sid)
        dup_sids = [str(d["session_id"]) for d in dups]
        kept_duplicates_map[c_sid] = dup_sids
        hidden_ids.extend(dup_sids)
        match_by, label = meta_by_key[dkey]
        source_names = sorted({str(x.get("source_name") or "").strip() for x in grp if str(x.get("source_name") or "").strip()})
        duplicate_groups.append(
            {
                "dedup_key": dkey,
                "match_by": match_by,
                "label": label,
                "source_sha256": canonical.get("source_sha256"),
                "source_names": source_names,
                "total_count": len(grp),
                "canonical": canonical,
                "duplicates": dups,
            }
        )

    kept_rows = [r for r in rows if str(r["session_id"]) in kept_ids]
    summary = {
        "raw_session_count": len(rows),
        "unique_session_count": len(kept_rows),
        "duplicate_session_count": len(hidden_ids),
        "duplicate_group_count": len(duplicate_groups),
        "hidden_session_ids": hidden_ids,
        "kept_duplicates_map": kept_duplicates_map,
        "groups": duplicate_groups,
    }
    return kept_rows, summary


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _swing_counts(normalized_events):
    forehand_count = sum(
        1 for ev in normalized_events
        if not ev.get("is_shadow_swing") and str(ev.get("stroke_type") or "").lower() == "forehand"
    )
    backhand_count = sum(
        1 for ev in normalized_events
        if not ev.get("is_shadow_swing") and "backhand" in str(ev.get("stroke_type") or "").lower()
    )
    shadow_count = sum(1 for ev in normalized_events if ev.get("is_shadow_swing"))
    return forehand_count, backhand_count, shadow_count


def _insert_swing_rows(conn, session_id, resolved_pid, normalized_events,
                       event_table="swing_events", metric_table="swing_metrics"):
    event_rows = []
    metric_rows = []
    for idx, ev in enumerate(normalized_events):
        eid = _safe_int(ev.get("event_id"))
        if eid is None:
            eid = idx + 1
        stroke = str(ev.get("stroke_type") or "Swing")
        ext = ev.get("extended_biomechanics") or {}
        speed = ext.get("racket_head_speed") or {}
        brush = ext.get("brush_angle") or {}
        leg = ext.get("leg_drive") or {}
        seq = ev.get("kinematic_sequence") or {}
        clean_contact_spd, clean_max_spd = _sanitize_racket_speeds(
            speed.get("contact_px_s"),
            speed.get("max_px_s"),
        )

        event_rows.append(
            (
                session_id,
                eid,
                resolved_pid,
                stroke,
                1 if ev.get("is_shadow_swing") else 0,
                _safe_float(ev.get("swing_score")),
                str(ev.get("swing_grade") or "REVIEW_REQUIRED"),
                _safe_int(ev.get("start_frame")),
                _safe_int(ev.get("end_frame")),
                _safe_int(ev.get("contact_frame")),
                clean_contact_spd,
                clean_max_spd,
                _safe_float(brush.get("low_to_high_angle_deg")),
                _safe_float(brush.get("drop_depth_ratio")),
                _safe_float(leg.get("drive_px")),
                str(seq.get("sequence_quality") or ""),
                _safe_float(seq.get("latency_hip_to_shoulder_ms")),
                json.dumps(ev, ensure_ascii=False, separators=(",", ":")),
            )
        )

        for m in ev.get("analysis_metrics") or []:
            m_key = str(m.get("key") or "").strip()
            if not m_key:
                continue
            val = m.get("value")
            val_num = _safe_float(val)
            if m_key in ("racket_max_speed", "racket_head_speed") and val_num is not None:
                if val_num <= 0 or val_num > MAX_PLAUSIBLE_RACKET_SPEED_PX_S:
                    val_num = clean_contact_spd if m_key == "racket_max_speed" else None
                    if val_num is None:
                        continue
            val_text = str(val) if val_num is None and val is not None else None
            metric_rows.append(
                (
                    session_id,
                    eid,
                    resolved_pid,
                    stroke,
                    m_key,
                    str(m.get("label") or m_key),
                    val_num,
                    val_text,
                    str(m.get("unit") or ""),
                    _safe_float(m.get("confidence")),
                    1 if m.get("coach_eligible") else 0,
                )
            )

    if event_rows:
        conn.executemany(
            f"""
            INSERT OR REPLACE INTO {event_table} (
                session_id, event_id, player_id, stroke_type, is_shadow_swing,
                swing_score, swing_grade, start_frame, end_frame, contact_frame,
                racket_speed_px_s, racket_max_speed_px_s, brush_angle_deg,
                drop_depth_ratio, leg_drive_px, sequence_quality,
                hip_to_shoulder_ms, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            event_rows,
        )
    if metric_rows:
        conn.executemany(
            f"""
            INSERT OR REPLACE INTO {metric_table} (
                session_id, event_id, player_id, stroke_type, metric_key,
                metric_label, value_num, value_text, unit, confidence, coach_eligible
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            metric_rows,
        )


class SessionDatabase:
    """Thread-safe SQLite store for session traceability and player comparisons."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS players (
                    player_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    dominant_hand TEXT NOT NULL DEFAULT 'right',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    player_id TEXT NOT NULL DEFAULT 'default',
                    display_time TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    source_name TEXT,
                    source_path TEXT,
                    source_sha256 TEXT,
                    stream_id TEXT,
                    processing_mode TEXT,
                    event_count INTEGER NOT NULL DEFAULT 0,
                    forehand_count INTEGER NOT NULL DEFAULT 0,
                    backhand_count INTEGER NOT NULL DEFAULT 0,
                    shadow_count INTEGER NOT NULL DEFAULT 0,
                    json_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    json_size INTEGER NOT NULL DEFAULT 0,
                    session_dir TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (player_id) REFERENCES players(player_id)
                );

                CREATE TABLE IF NOT EXISTS swing_events (
                    session_id TEXT NOT NULL,
                    event_id INTEGER NOT NULL,
                    player_id TEXT NOT NULL DEFAULT 'default',
                    stroke_type TEXT,
                    is_shadow_swing INTEGER NOT NULL DEFAULT 0,
                    swing_score REAL,
                    swing_grade TEXT,
                    start_frame INTEGER,
                    end_frame INTEGER,
                    contact_frame INTEGER,
                    racket_speed_px_s REAL,
                    racket_max_speed_px_s REAL,
                    brush_angle_deg REAL,
                    drop_depth_ratio REAL,
                    leg_drive_px REAL,
                    sequence_quality TEXT,
                    hip_to_shoulder_ms REAL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, event_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS swing_metrics (
                    session_id TEXT NOT NULL,
                    event_id INTEGER NOT NULL,
                    player_id TEXT NOT NULL DEFAULT 'default',
                    stroke_type TEXT,
                    metric_key TEXT NOT NULL,
                    metric_label TEXT,
                    value_num REAL,
                    value_text TEXT,
                    unit TEXT,
                    confidence REAL,
                    coach_eligible INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, event_id, metric_key),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS coach_reviews (
                    review_id TEXT PRIMARY KEY,
                    player_id TEXT NOT NULL,
                    stroke_side TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    review_text TEXT NOT NULL,
                    session_ids_json TEXT,
                    video_paths_json TEXT,
                    evidence_json TEXT,
                    event_revisions_json TEXT,
                    days_scope TEXT,
                    dedup INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (player_id) REFERENCES players(player_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_player_ts
                    ON sessions(player_id, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_events_player_stroke
                    ON swing_events(player_id, stroke_type, is_shadow_swing);
                CREATE INDEX IF NOT EXISTS idx_metrics_player_key
                    ON swing_metrics(player_id, metric_key, stroke_type);
                CREATE INDEX IF NOT EXISTS idx_reviews_player_side_ts
                    ON coach_reviews(player_id, stroke_side, timestamp DESC);
                """
            )
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "source_path" not in existing_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN source_path TEXT")
            if "source_sha256" not in existing_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN source_sha256 TEXT")
            review_cols = {row["name"] for row in conn.execute("PRAGMA table_info(coach_reviews)")}
            if "event_revisions_json" not in review_cols:
                conn.execute("ALTER TABLE coach_reviews ADD COLUMN event_revisions_json TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_sha256 ON sessions(source_sha256)"
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO players (player_id, display_name, dominant_hand, notes, created_at)
                VALUES (?, ?, 'right', '', ?)
                """,
                (DEFAULT_PLAYER_ID, DEFAULT_PLAYER_NAME, _utc_now_iso()),
            )
            # Clean up any historical bbox-jump speed spikes (> 5000 px/s)
            conn.execute(
                """
                UPDATE swing_events
                SET racket_max_speed_px_s = CASE
                    WHEN racket_speed_px_s IS NOT NULL AND racket_speed_px_s <= ? THEN racket_speed_px_s
                    ELSE NULL
                END
                WHERE racket_max_speed_px_s > ?
                """,
                (MAX_PLAUSIBLE_RACKET_SPEED_PX_S, MAX_PLAUSIBLE_RACKET_SPEED_PX_S),
            )
            conn.execute(
                """
                UPDATE swing_events
                SET racket_speed_px_s = NULL
                WHERE racket_speed_px_s > ?
                """,
                (MAX_PLAUSIBLE_RACKET_SPEED_PX_S,),
            )
            conn.execute(
                """
                DELETE FROM swing_metrics
                WHERE metric_key IN ('racket_max_speed', 'racket_head_speed')
                  AND value_num > ?
                """,
                (MAX_PLAUSIBLE_RACKET_SPEED_PX_S,),
            )

    def list_players(self, *, exclude_session_ids: Collection[str] = ()) -> List[Dict[str, Any]]:
        visibility, params = _visible_sessions_clause(exclude_session_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT p.player_id, p.display_name, p.dominant_hand, p.notes, p.created_at,
                       COUNT(s.session_id) AS session_count
                FROM players p
                LEFT JOIN sessions s ON s.player_id = p.player_id{visibility}
                GROUP BY p.player_id
                ORDER BY CASE WHEN p.player_id = 'default' THEN 0 ELSE 1 END, p.display_name ASC
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def create_or_update_player(
        self,
        display_name: str,
        player_id: Optional[str] = None,
        dominant_hand: str = "right",
        notes: str = "",
    ) -> Dict[str, Any]:
        name = str(display_name or "").strip()
        if not name:
            raise ValueError("球员姓名不能为空")
        hand = str(dominant_hand or "right").strip().lower()
        if hand not in ("right", "left"):
            hand = "right"
        if player_id:
            pid = _PLAYER_ID_PATTERN.sub("_", str(player_id).strip()).strip("_")[:_PLAYER_ID_MAX_LENGTH]
        else:
            suffix = uuid.uuid4().hex
            slug_length = _PLAYER_ID_MAX_LENGTH - len(suffix) - 1
            slug = _PLAYER_ID_PATTERN.sub("_", name).strip("_")[:slug_length] or "player"
            pid = f"{slug}_{suffix}"
        if not pid:
            raise ValueError("无效的球员 ID")

        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO players (player_id, display_name, dominant_hand, notes, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(player_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    dominant_hand = excluded.dominant_hand,
                    notes = excluded.notes
                """,
                (pid, name, hand, str(notes or "").strip(), now),
            )
            row = conn.execute(
                "SELECT player_id, display_name, dominant_hand, notes, created_at FROM players WHERE player_id = ?",
                (pid,),
            ).fetchone()
            return dict(row)

    def assign_session_player(
        self,
        session_id: str,
        player_id: str,
        *,
        expected_player_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        if not sid:
            raise ValueError("session_id 不能为空")
        params = [pid, _utc_now_iso(), sid]
        owner_clause = ""
        if expected_player_id is not None:
            expected_pid = str(expected_player_id).strip()
            if not expected_pid:
                raise ValueError("expected_player_id 不能为空")
            owner_clause = " AND player_id = ?"
            params.append(expected_pid)

        with self._lock, self._connect() as conn:
            player = conn.execute(
                "SELECT player_id, display_name FROM players WHERE player_id = ?",
                (pid,),
            ).fetchone()
            if player is None:
                raise ValueError(f"未找到球员: {pid}")

            updated = conn.execute(
                f"UPDATE sessions SET player_id = ?, updated_at = ? WHERE session_id = ?{owner_clause}",
                params,
            ).rowcount
            if updated:
                conn.execute("UPDATE swing_events SET player_id = ? WHERE session_id = ?", (pid, sid))
                conn.execute("UPDATE swing_metrics SET player_id = ? WHERE session_id = ?", (pid, sid))
            elif expected_player_id is None:
                # Create lightweight placeholder row so pre-binding works before first swing arrives.
                now = datetime.now()
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, player_id, display_time, timestamp, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, pid, now.strftime("%Y-%m-%d %H:%M:%S"), now.timestamp(), _utc_now_iso()),
                )
            else:
                session = conn.execute(
                    "SELECT player_id FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if session is None:
                    raise ValueError(f"未找到训练会话: {sid}")
                if session["player_id"] != pid:
                    raise ValueError("会话归属已变更，请刷新后重试")

            return {
                "session_id": sid,
                "player_id": pid,
                "player_name": player["display_name"],
            }

    def assign_sessions_player_batch(
        self,
        session_ids: List[str],
        player_id: str,
    ) -> Dict[str, Any]:
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        clean_ids: List[str] = []
        seen = set()
        for raw_sid in session_ids or []:
            sid = str(raw_sid or "").strip()
            if sid and sid not in seen:
                seen.add(sid)
                clean_ids.append(sid)
        if not clean_ids:
            raise ValueError("请至少选择一个会话")

        now = _utc_now_iso()
        now_dt = datetime.now()
        with self._lock, self._connect() as conn:
            player = conn.execute(
                "SELECT player_id, display_name FROM players WHERE player_id = ?",
                (pid,),
            ).fetchone()
            if player is None:
                raise ValueError(f"未找到球员: {pid}")

            for sid in clean_ids:
                sess = conn.execute(
                    "SELECT session_id FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if sess is None:
                    conn.execute(
                        """
                        INSERT INTO sessions (
                            session_id, player_id, display_time, timestamp, updated_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (sid, pid, now_dt.strftime("%Y-%m-%d %H:%M:%S"), now_dt.timestamp(), now),
                    )
                else:
                    conn.execute(
                        "UPDATE sessions SET player_id = ?, updated_at = ? WHERE session_id = ?",
                        (pid, now, sid),
                    )
                    conn.execute("UPDATE swing_events SET player_id = ? WHERE session_id = ?", (pid, sid))
                    conn.execute("UPDATE swing_metrics SET player_id = ? WHERE session_id = ?", (pid, sid))

            return {
                "updated_count": len(clean_ids),
                "session_ids": clean_ids,
                "player_id": pid,
                "player_name": player["display_name"],
            }

    def get_session_signatures(self) -> Dict[str, Tuple[int, int]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT session_id, json_mtime_ns, json_size FROM sessions").fetchall()
            return {r["session_id"]: (int(r["json_mtime_ns"]), int(r["json_size"])) for r in rows}

    def get_session_source_status(self) -> Dict[str, Dict[str, Optional[str]]]:
        """Return stored source metadata per session so unchanged sessions can be backfilled."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, source_name, source_path, source_sha256 FROM sessions"
            ).fetchall()
            return {
                str(r["session_id"]): {
                    "source_name": r["source_name"],
                    "source_path": r["source_path"],
                    "source_sha256": r["source_sha256"],
                }
                for r in rows
            }

    def update_session_source_meta(
        self,
        session_id: str,
        *,
        source_name: Optional[str] = None,
        source_path: Optional[str] = None,
        source_sha256: Optional[str] = None,
    ) -> None:
        """Backfill source metadata without rewriting swing events."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET source_name = COALESCE(?, source_name),
                    source_path = COALESCE(?, source_path),
                    source_sha256 = COALESCE(?, source_sha256),
                    updated_at = ?
                WHERE session_id = ?
                """,
                (source_name, source_path, source_sha256, _utc_now_iso(), session_id),
            )

    def list_duplicate_sessions(
        self, player_id: Optional[str] = None, *, exclude_session_ids: Collection[str] = (),
    ) -> Dict[str, Any]:
        """Group sessions representing the same source video and identify canonical vs duplicate runs."""
        pid = str(player_id).strip() if player_id else None
        visibility, excluded = _visible_sessions_clause(exclude_session_ids)
        where = ("s.player_id = ?" if pid else "1") + visibility
        params = ((pid,) if pid else ()) + excluded
        with self._lock, self._connect() as conn:
            _, metrics, revisions = self._effective_tables(conn, where, params)
            sql = f"""
                SELECT s.session_id, s.player_id, COALESCE(p.display_name, s.player_id) AS player_name,
                       s.display_time, s.timestamp, s.source_name, s.source_path, s.source_sha256,
                       s.stream_id, s.processing_mode, s.event_count, s.forehand_count,
                       s.backhand_count, s.shadow_count, s.session_dir,
                       EXISTS(
                           SELECT 1 FROM {metrics} m
                           WHERE m.session_id = s.session_id
                             AND m.metric_key IN ('takeback_depth', 'scapular_retraction')
                             AND m.value_num IS NOT NULL
                       ) AS is_dual_view
                FROM sessions s
                LEFT JOIN players p ON p.player_id = s.player_id
                WHERE {where} ORDER BY s.timestamp DESC
            """
            rows = [dict(r) | revisions.get(r["session_id"], {}) for r in conn.execute(sql, params)]
            for r in rows:
                r["is_dual_view"] = bool(r.get("is_dual_view"))
                r["view_mode"] = "dual_view" if r["is_dual_view"] else "single_view"

        kept_rows, summary = _group_duplicate_sessions(rows)
        return {
            "player_id": pid,
            "raw_session_count": summary["raw_session_count"],
            "unique_session_count": summary["unique_session_count"],
            "duplicate_session_count": summary["duplicate_session_count"],
            "duplicate_group_count": summary["duplicate_group_count"],
            "groups": summary["groups"],
            "kept_session_ids": [str(r["session_id"]) for r in kept_rows],
            "recommended_cleanup_ids": summary["hidden_session_ids"],
        }

    def delete_sessions_from_db(self, session_ids: List[str]) -> int:
        """Remove deleted/archived sessions and their dependent rows from SQLite."""
        cleaned = [str(s).strip() for s in session_ids if str(s or "").strip()]
        if not cleaned:
            return 0
        placeholders = ",".join("?" for _ in cleaned)
        with self._lock, self._connect() as conn:
            conn.execute(f"DELETE FROM swing_metrics WHERE session_id IN ({placeholders})", cleaned)
            conn.execute(f"DELETE FROM swing_events WHERE session_id IN ({placeholders})", cleaned)
            cur = conn.execute(f"DELETE FROM sessions WHERE session_id IN ({placeholders})", cleaned)
            return int(cur.rowcount or 0)

    def _session_revisions(self, conn, where, params):
        root = self.db_path.resolve().parent.parent / "data" / "analysis_results" / "control_panel"
        revisions = {}
        for row in conn.execute(f"SELECT session_id, player_id, session_dir FROM sessions s WHERE {where}", params):
            sid = row["session_id"]
            if not _SESSION_ID_SAFE_PATTERN.fullmatch(sid):
                continue
            directory = Path(row["session_dir"]) if row["session_dir"] else root / sid
            path = find_reviewed_event_path(directory)
            review = load_effective_event_revision(path) if path is not None else None
            if review is not None:
                revisions[sid] = (row["player_id"], review)
        return revisions

    def _effective_tables(self, conn, where, params):
        revisions = self._session_revisions(conn, where, params)
        if not revisions:
            return "swing_events", "swing_metrics", {}
        # This read connection sees a snapshot of each publication. Original
        # events remain indexed in the main database for provenance and reindex.
        conn.execute("CREATE TEMP TABLE revised_sessions (session_id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO revised_sessions VALUES (?)", [(sid,) for sid in revisions])
        for relation in ("swing_events", "swing_metrics"):
            conn.execute(f"CREATE TEMP TABLE revised_{relation} AS SELECT * FROM main.{relation} WHERE 0")
            conn.execute(f"""
                CREATE TEMP VIEW effective_{relation} AS
                SELECT * FROM main.{relation} AS raw
                WHERE NOT EXISTS (SELECT 1 FROM revised_sessions r WHERE r.session_id = raw.session_id)
                UNION ALL
                SELECT * FROM revised_{relation}
            """)
        session_meta = {}
        for sid, (pid, review) in revisions.items():
            events = review["events"]
            _insert_swing_rows(conn, sid, pid, events, "revised_swing_events", "revised_swing_metrics")
            forehand, backhand, shadow = _swing_counts(events)
            session_meta[sid] = {
                "event_count": len(events), "forehand_count": forehand, "backhand_count": backhand,
                "shadow_count": shadow, "event_revision_id": review["revision_id"],
                "event_revision_source": review["revision_source"],
            }
        return "effective_swing_events", "effective_swing_metrics", session_meta

    def get_swing_event_record(self, session_id: str, event_id: int) -> Optional[Dict[str, Any]]:
        """Fetch one effective swing with its session directory and dominant hand."""
        sid = str(session_id or "").strip()
        if not sid:
            return None
        return self.get_swing_event_records({sid: {int(event_id)}}).get((sid, int(event_id)))

    def get_swing_event_records(self, requested):
        if not requested:
            return {}
        session_ids = tuple(requested)
        placeholders = ",".join("?" for _ in session_ids)
        with self._lock, self._connect() as conn:
            event_table, _, _ = self._effective_tables(conn, f"session_id IN ({placeholders})", session_ids)
            rows = conn.execute(
                f"""
                SELECT e.session_id, e.event_id, e.stroke_type, e.start_frame, e.end_frame,
                       e.contact_frame, e.racket_speed_px_s, e.racket_max_speed_px_s,
                       e.payload_json, s.display_time, s.session_dir,
                       COALESCE(p.dominant_hand, 'right') AS dominant_hand
                FROM {event_table} e
                JOIN sessions s ON s.session_id = e.session_id
                LEFT JOIN players p ON p.player_id = s.player_id
                WHERE e.session_id IN ({placeholders})
                """,
                session_ids,
            )
            return {(row["session_id"], row["event_id"]): dict(row) for row in rows
                    if row["event_id"] in requested[row["session_id"]]}

    def get_session_player_map(self) -> Dict[str, Dict[str, str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.player_id, p.display_name AS player_name,
                       EXISTS(
                           SELECT 1 FROM swing_metrics m
                           WHERE m.session_id = s.session_id
                             AND m.metric_key IN ('takeback_depth', 'scapular_retraction')
                       ) AS is_dual_view
                FROM sessions s
                LEFT JOIN players p ON p.player_id = s.player_id
                """
            ).fetchall()
            return {
                r["session_id"]: {
                    "player_id": r["player_id"] or DEFAULT_PLAYER_ID,
                    "player_name": r["player_name"] or DEFAULT_PLAYER_NAME,
                    "view_mode": "dual_view" if r["is_dual_view"] else "single_view",
                }
                for r in rows
            }

    def upsert_session(
        self,
        *,
        session_id: str,
        display_time: str,
        timestamp: float,
        events: List[Dict[str, Any]],
        source_name: Optional[str] = None,
        source_path: Optional[str] = None,
        source_sha256: Optional[str] = None,
        stream_id: Optional[str] = None,
        processing_mode: Optional[str] = None,
        json_mtime_ns: int = 0,
        json_size: int = 0,
        session_dir: Optional[str] = None,
        player_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            return
        normalized_events = [normalize_swing_event_for_delivery(ev) for ev in (events or [])]
        forehand_count, backhand_count, shadow_count = _swing_counts(normalized_events)
        now = _utc_now_iso()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT player_id, json_mtime_ns, json_size FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if (
                existing is not None
                and json_mtime_ns > 0
                and int(existing["json_mtime_ns"]) == int(json_mtime_ns)
                and int(existing["json_size"]) == int(json_size)
                and player_id is None
            ):
                return

            resolved_pid = player_id or (existing["player_id"] if existing is not None else DEFAULT_PLAYER_ID)
            # Ensure referenced player exists
            conn.execute(
                "INSERT OR IGNORE INTO players (player_id, display_name, dominant_hand, notes, created_at) VALUES (?, ?, 'right', '', ?)",
                (resolved_pid, resolved_pid if resolved_pid != DEFAULT_PLAYER_ID else DEFAULT_PLAYER_NAME, now),
            )

            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, player_id, display_time, timestamp, source_name,
                    source_path, source_sha256,
                    stream_id, processing_mode, event_count, forehand_count,
                    backhand_count, shadow_count, json_mtime_ns, json_size,
                    session_dir, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    player_id = excluded.player_id,
                    display_time = excluded.display_time,
                    timestamp = excluded.timestamp,
                    source_name = COALESCE(excluded.source_name, sessions.source_name),
                    source_path = COALESCE(excluded.source_path, sessions.source_path),
                    source_sha256 = COALESCE(excluded.source_sha256, sessions.source_sha256),
                    stream_id = COALESCE(excluded.stream_id, sessions.stream_id),
                    processing_mode = COALESCE(excluded.processing_mode, sessions.processing_mode),
                    event_count = excluded.event_count,
                    forehand_count = excluded.forehand_count,
                    backhand_count = excluded.backhand_count,
                    shadow_count = excluded.shadow_count,
                    json_mtime_ns = excluded.json_mtime_ns,
                    json_size = excluded.json_size,
                    session_dir = COALESCE(excluded.session_dir, sessions.session_dir),
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    resolved_pid,
                    display_time,
                    float(timestamp),
                    source_name,
                    source_path,
                    source_sha256,
                    stream_id,
                    processing_mode,
                    len(normalized_events),
                    forehand_count,
                    backhand_count,
                    shadow_count,
                    int(json_mtime_ns),
                    int(json_size),
                    session_dir,
                    now,
                ),
            )

            conn.execute("DELETE FROM swing_events WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM swing_metrics WHERE session_id = ?", (session_id,))

            _insert_swing_rows(conn, session_id, resolved_pid, normalized_events)

    def compare_player_sessions(
        self,
        player_id: str = DEFAULT_PLAYER_ID,
        stroke_type: Optional[str] = None,
        limit: int = 20,
        *,
        exclude_session_ids: Collection[str] = (),
    ) -> Dict[str, Any]:
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        stroke_filter = str(stroke_type or "").strip()
        if stroke_filter.lower() in ("", "all"):
            stroke_filter = ""

        stroke_clause, stroke_params = _stroke_sql_clause(stroke_filter, "e.stroke_type")
        visibility, excluded = _visible_sessions_clause(exclude_session_ids)
        with self._lock, self._connect() as conn:
            player_row = conn.execute(
                "SELECT player_id, display_name, dominant_hand FROM players WHERE player_id = ?",
                (pid,),
            ).fetchone()
            if player_row is None:
                raise ValueError(f"未找到球员: {pid}")

            event_table, metric_table, revisions = self._effective_tables(
                conn, "player_id = ?" + visibility, (pid, *excluded)
            )
            session_clause = ""
            session_params = [pid, *excluded]
            metric_join = ""
            metric_clause, _ = _stroke_sql_clause(stroke_filter, "m.stroke_type")
            if stroke_filter.lower() in _EXACT_COMPARE_LABELS:
                session_clause = f"""
                    AND EXISTS (
                        SELECT 1 FROM {event_table} e
                        WHERE e.session_id = s.session_id AND e.is_shadow_swing = 0{stroke_clause}
                    )
                """
                session_params.extend(stroke_params)
                metric_join = f"JOIN {event_table} e ON e.session_id = m.session_id AND e.event_id = m.event_id"
                metric_clause = f" AND e.is_shadow_swing = 0{stroke_clause}"

            session_rows = []
            for row in conn.execute(
                f"""
                SELECT session_id, display_time, timestamp, source_name,
                       event_count, forehand_count, backhand_count, shadow_count, session_dir
                FROM sessions s
                WHERE player_id = ?{visibility}{session_clause}
                ORDER BY timestamp ASC
                """,
                session_params,
            ):
                session = dict(row) | revisions.get(row["session_id"], {})
                if session["event_count"] > 0:
                    session_rows.append(session)

            if len(session_rows) > limit:
                session_rows = session_rows[-limit:]

            workspace_root = self.db_path.resolve().parent.parent
            series = []
            for s in session_rows:
                sid = s["session_id"]
                s_dir = Path(s["session_dir"]) if s["session_dir"] else (
                    workspace_root / "data" / "analysis_results" / "control_panel" / sid
                )
                params: List[Any] = [sid, *stroke_params]

                ev_rows = conn.execute(
                    f"""
                    SELECT event_id, stroke_type, is_shadow_swing, swing_score,
                           start_frame, end_frame, contact_frame,
                           racket_speed_px_s, racket_max_speed_px_s,
                           brush_angle_deg, leg_drive_px, sequence_quality, payload_json
                    FROM {event_table} e
                    WHERE session_id = ? AND is_shadow_swing = 0{stroke_clause}
                    ORDER BY start_frame ASC, event_id ASC
                    """,
                    params,
                ).fetchall()

                speeds = [r["racket_speed_px_s"] for r in ev_rows if r["racket_speed_px_s"] is not None]
                max_speeds = [r["racket_max_speed_px_s"] for r in ev_rows if r["racket_max_speed_px_s"] is not None]
                brushes = [r["brush_angle_deg"] for r in ev_rows if r["brush_angle_deg"] is not None]
                legs = [r["leg_drive_px"] for r in ev_rows if r["leg_drive_px"] is not None]
                scores = [r["swing_score"] for r in ev_rows if r["swing_score"] is not None]
                seq_total = sum(1 for r in ev_rows if r["sequence_quality"])
                seq_good = sum(
                    1 for r in ev_rows if r["sequence_quality"] in ("OPTIMAL", "ACCEPTABLE")
                )

                # Extract per-swing media URLs, key metrics, and coach warnings
                swings_summary = []
                warning_counter: Dict[str, int] = {}
                for r in ev_rows:
                    try:
                        payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
                    except Exception:
                        payload = {}
                    clip_url, freeze_url = _extract_payload_media_urls(payload, s_dir, workspace_root)

                    ev_metrics = {
                        m["key"]: m.get("value")
                        for m in (payload.get("analysis_metrics") or [])
                        if isinstance(m, dict) and m.get("key")
                    }
                    advice_msgs, effective_warnings = _extract_swing_warnings(payload, ev_metrics)
                    for msg in effective_warnings:
                        warning_counter[msg] = warning_counter.get(msg, 0) + 1

                    clean_c, clean_m = _sanitize_racket_speeds(
                        r["racket_speed_px_s"],
                        r["racket_max_speed_px_s"] or ev_metrics.get("racket_max_speed"),
                    )
                    swings_summary.append(
                        {
                            "event_id": r["event_id"],
                            "stroke_type": r["stroke_type"],
                            "start_frame": r["start_frame"],
                            "end_frame": r["end_frame"],
                            "contact_frame": r["contact_frame"],
                            **event_reference(payload),
                            "clip_url": clip_url,
                            "impact_freeze_url": freeze_url,
                            "racket_speed_px_s": clean_c,
                            "racket_max_speed_px_s": clean_m,
                            "shoulder_turn_change": ev_metrics.get("shoulder_turn_change"),
                            "hip_shoulder_separation": ev_metrics.get("hip_shoulder_separation"),
                            "arm_extension": ev_metrics.get("arm_extension"),
                            "preparation_knee_flexion": ev_metrics.get("preparation_knee_flexion"),
                            "weight_transfer": ev_metrics.get("weight_transfer"),
                            "contact_lateral_distance": ev_metrics.get("contact_lateral_distance"),
                            "coach_messages": advice_msgs,
                        }
                    )

                # Choose representative swing (prefer media + closest to median peak speed)
                rep_swing = None
                if swings_summary:
                    with_media = [sw for sw in swings_summary if sw["clip_url"] or sw["impact_freeze_url"]]
                    candidates = with_media if with_media else swings_summary
                    target_spd = statistics.median(max_speeds) if max_speeds else 0.0
                    rep_swing = min(
                        candidates,
                        key=lambda sw: abs((sw.get("racket_max_speed_px_s") or target_spd) - target_spd),
                    )

                total_valid = max(1, len(ev_rows))
                coach_warnings = [
                    {
                        "message": msg,
                        "count": cnt,
                        "rate_pct": round((cnt / total_valid) * 100.0, 1),
                    }
                    for msg, cnt in sorted(warning_counter.items(), key=lambda kv: kv[1], reverse=True)[:5]
                ]

                fatigue_split = _compute_fatigue_split(swings_summary)

                # Additional metric quantiles + IQR + consistency score from swing_metrics
                m_rows = conn.execute(
                    f"""
                    SELECT m.metric_key, m.metric_label, m.unit, m.value_num
                    FROM {metric_table} m
                    {metric_join}
                    WHERE m.session_id = ? AND m.value_num IS NOT NULL{metric_clause}
                    """,
                    params,
                ).fetchall()
                metric_buckets: Dict[Tuple[str, str, str], List[float]] = {}
                for mr in m_rows:
                    bucket_key = (mr["metric_key"], mr["metric_label"] or mr["metric_key"], mr["unit"] or "")
                    metric_buckets.setdefault(bucket_key, []).append(float(mr["value_num"]))

                metric_medians = {}
                consistency_scores = []
                for (k, lbl, unit), vals in metric_buckets.items():
                    p25, med, p75, iqr, c_score = _compute_quantiles(vals)
                    if c_score is not None:
                        consistency_scores.append(c_score)
                    metric_medians[k] = {
                        "label": lbl,
                        "unit": unit,
                        "p25": p25,
                        "median": med,
                        "p75": p75,
                        "iqr": iqr,
                        "consistency_score": c_score,
                        "min": round(min(vals), 2),
                        "max": round(max(vals), 2),
                        "count": len(vals),
                    }

                consistency_index = (
                    round(float(statistics.mean(consistency_scores)), 1)
                    if consistency_scores
                    else None
                )

                is_dual_view = bool(
                    "takeback_depth" in metric_medians or "scapular_retraction" in metric_medians
                )
                series.append(
                    {
                        "session_id": sid,
                        "display_time": s["display_time"],
                        "timestamp": s["timestamp"],
                        "source_name": s["source_name"],
                        "view_mode": "dual_view" if is_dual_view else "single_view",
                        "matched_swings": len(ev_rows),
                        "forehand_count": s["forehand_count"],
                        "backhand_count": s["backhand_count"],
                        "shadow_count": s["shadow_count"],
                        "median_score": round(statistics.median(scores), 1) if scores else None,
                        "median_racket_speed_px_s": round(statistics.median(speeds), 1) if speeds else (
                            metric_medians.get("racket_max_speed", {}).get("median")
                        ),
                        "median_brush_angle_deg": round(statistics.median(brushes), 1) if brushes else None,
                        "median_leg_drive_px": round(statistics.median(legs), 1) if legs else None,
                        "kinematic_ok_rate": round((seq_good / seq_total) * 100.0, 1) if seq_total > 0 else None,
                        "consistency_index": consistency_index,
                        "metrics": metric_medians,
                        "representative_event": rep_swing,
                        "swings": swings_summary,
                        "coach_warnings": coach_warnings,
                        "fatigue_split": fatigue_split,
                    }
                )

            all_player_swings = [sw for sess in series for sw in (sess.get("swings") or [])]
            personal_attribution = _compute_personal_attribution(all_player_swings)

            # Compute deltas between latest and previous session
            deltas: Dict[str, Optional[float]] = {}
            if len(series) >= 2:
                prev, curr = series[-2], series[-1]
                for field in (
                    "median_racket_speed_px_s",
                    "median_brush_angle_deg",
                    "median_leg_drive_px",
                    "kinematic_ok_rate",
                ):
                    if curr.get(field) is not None and prev.get(field) is not None:
                        deltas[field] = round(curr[field] - prev[field], 1)
                    else:
                        deltas[field] = None

            return {
                "player": dict(player_row),
                "stroke_type": stroke_filter or "all",
                "session_count": len(series),
                "sessions": series,
                "latest_delta": deltas,
                "personal_attribution": personal_attribution,
            }

    def get_player_global_profile(
        self,
        player_id: str = DEFAULT_PLAYER_ID,
        days: Optional[int] = None,
        dedup: bool = True,
        *,
        exclude_session_ids: Collection[str] = (),
    ) -> Dict[str, Any]:
        """Aggregate all non-shadow Forehand & Backhand training swings across all sessions for one player."""
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        dedup_enabled = bool(dedup)
        days_val = _safe_int(days)
        if days_val is not None and days_val <= 0:
            days_val = None
        cutoff_ts = (datetime.now(timezone.utc).timestamp() - days_val * 86400.0) if days_val else None
        visibility, excluded = _visible_sessions_clause(exclude_session_ids)

        with self._lock, self._connect() as conn:
            player_row = conn.execute(
                "SELECT player_id, display_name, dominant_hand FROM players WHERE player_id = ?",
                (pid,),
            ).fetchone()
            if player_row is None:
                raise ValueError(f"未找到球员: {pid}")

            event_table, metric_table, revisions = self._effective_tables(
                conn, "player_id = ?" + visibility, (pid, *excluded)
            )
            session_rows = [
                dict(r) | revisions.get(r["session_id"], {})
                for r in conn.execute(
                    f"""
                    SELECT s.session_id, s.display_time, s.timestamp, s.source_name,
                           s.source_path, s.source_sha256,
                           s.event_count, s.forehand_count, s.backhand_count, s.shadow_count, s.session_dir,
                           EXISTS(
                               SELECT 1 FROM {metric_table} m
                               WHERE m.session_id = s.session_id
                                 AND m.metric_key IN ('takeback_depth', 'scapular_retraction')
                                 AND m.value_num IS NOT NULL
                           ) AS is_dual_view
                    FROM sessions s
                    WHERE s.player_id = ?{visibility}
                    ORDER BY s.timestamp ASC
                    """,
                    (pid, *excluded),
                ).fetchall()
            ]
            session_rows = [s for s in session_rows if s["event_count"] > 0 or s["session_id"] in revisions]
            for s_row in session_rows:
                s_row["is_dual_view"] = bool(s_row.get("is_dual_view"))
                s_row["view_mode"] = "dual_view" if s_row["is_dual_view"] else "single_view"

            if cutoff_ts is not None:
                session_rows = [s for s in session_rows if float(s["timestamp"] or 0.0) >= cutoff_ts]

            kept_rows, dedup_summary = _group_duplicate_sessions(session_rows)
            active_session_rows = kept_rows if dedup_enabled else session_rows

            workspace_root = self.db_path.resolve().parent.parent
            side_swings: Dict[str, List[Dict[str, Any]]] = {
                side: [] for side in ("forehand", "backhand", *_BACKHAND_SUBTYPES, "other")
            }
            sessions_catalog: List[Dict[str, Any]] = []

            for s in active_session_rows:
                sid = s["session_id"]
                s_dir = Path(s["session_dir"]) if s["session_dir"] else (
                    workspace_root / "data" / "analysis_results" / "control_panel" / sid
                )
                ev_rows = conn.execute(
                    f"""
                    SELECT event_id, stroke_type, start_frame, end_frame, contact_frame,
                           racket_speed_px_s, racket_max_speed_px_s, sequence_quality, payload_json
                    FROM {event_table}
                    WHERE session_id = ? AND is_shadow_swing = 0
                    ORDER BY start_frame ASC, event_id ASC
                    """,
                    (sid,),
                ).fetchall()

                m_rows = conn.execute(
                    f"""
                    SELECT event_id, metric_key, value_num
                    FROM {metric_table}
                    WHERE session_id = ? AND value_num IS NOT NULL
                    """,
                    (sid,),
                ).fetchall()
                ev_metric_map: Dict[int, Dict[str, float]] = {}
                session_has_dual = False
                for mr in m_rows:
                    eid = int(mr["event_id"])
                    mk = str(mr["metric_key"])
                    if mk in ("takeback_depth", "scapular_retraction"):
                        session_has_dual = True
                    ev_metric_map.setdefault(eid, {})[mk] = float(mr["value_num"])
                view_mode = "dual_view" if session_has_dual else "single_view"

                swing_counts = dict.fromkeys(side_swings, 0)

                for r in ev_rows:
                    try:
                        payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
                    except Exception:
                        payload = {}
                    clip_url, freeze_url = _extract_payload_media_urls(payload, s_dir, workspace_root)
                    ev_metrics = {
                        m["key"]: m.get("value")
                        for m in (payload.get("analysis_metrics") or [])
                        if isinstance(m, dict) and m.get("key")
                    }
                    # Merge DB numeric metrics (which already sanitize >5000px/s outliers)
                    for mk, mv in ev_metric_map.get(int(r["event_id"]), {}).items():
                        ev_metrics.setdefault(mk, mv)

                    clean_c, clean_m = _sanitize_racket_speeds(
                        r["racket_speed_px_s"],
                        r["racket_max_speed_px_s"] or ev_metrics.get("racket_max_speed"),
                    )
                    if clean_m is not None:
                        ev_metrics["racket_max_speed"] = clean_m
                    else:
                        ev_metrics.pop("racket_max_speed", None)

                    advice_msgs, effective_warnings = _extract_swing_warnings(payload, ev_metrics)
                    side = _classify_stroke_side(r["stroke_type"])
                    category = classify_stroke_category(r["stroke_type"])
                    post = payload.get("post_review") or {}
                    suggestion = post.get("suggestion")
                    if suggestion == post.get("note"):
                        suggestion = None

                    record: Dict[str, Any] = {
                        "session_id": sid,
                        "display_time": s["display_time"],
                        "timestamp": float(s["timestamp"] or 0.0),
                        "source_name": s["source_name"],
                        "view_mode": view_mode,
                        "event_id": int(r["event_id"]),
                        "stroke_type": r["stroke_type"],
                        "stroke_side": side,
                        "stroke_category": category,
                        "start_frame": r["start_frame"],
                        "end_frame": r["end_frame"],
                        "contact_frame": r["contact_frame"],
                        **event_reference(payload),
                        "contact_status": payload.get("contact_status"),
                        "human_contact_review": payload.get("human_contact_review"),
                        "astra_case": payload.get("astra_case"),
                        "astra_status": payload.get("astra_status"),
                        "review_action": (payload.get("post_review") or {}).get("action"),
                        "review_suggestion": suggestion or (payload.get("astra_coaching") or {}).get("drill"),
                        "phase_timing": payload.get("phase_timing"),
                        "metric_evidence": {m["key"]: m for m in (payload.get("analysis_metrics") or [])
                                            if isinstance(m, dict) and m.get("key")},
                        "clip_url": clip_url,
                        "impact_freeze_url": freeze_url,
                        "racket_speed_px_s": clean_c,
                        "racket_max_speed_px_s": clean_m,
                        "coach_messages": advice_msgs,
                        "warnings": effective_warnings,
                    }
                    for key, _, _, _, _ in _GLOBAL_METRIC_SPECS:
                        val = _safe_float(ev_metrics.get(key))
                        if val is not None:
                            record[key] = round(val, 2)
                    side_swings[side].append(record)
                    swing_counts[side] += 1
                    if category in _BACKHAND_SUBTYPES:
                        side_swings[category].append(record)
                        swing_counts[category] += 1

                if ev_rows:
                    hidden_siblings = dedup_summary["kept_duplicates_map"].get(sid, [])
                    sessions_catalog.append(
                        {
                            "session_id": sid,
                            "display_time": s["display_time"],
                            "timestamp": float(s["timestamp"] or 0.0),
                            "source_name": s["source_name"],
                            "source_sha256": s.get("source_sha256"),
                            "event_revision_id": s.get("event_revision_id"),
                            "event_revision_source": s.get("event_revision_source", "raw"),
                            "view_mode": view_mode,
                            "forehand_count": swing_counts["forehand"],
                            "backhand_count": swing_counts["backhand"],
                            "single_handed_backhand_count": swing_counts["single_handed_backhand"],
                            "two_handed_backhand_count": swing_counts["two_handed_backhand"],
                            "matched_swings": len(ev_rows),
                            "duplicate_count": len(hidden_siblings),
                            "source_group_size": 1 + len(hidden_siblings),
                        }
                    )

            def _build_side_summary(side_key: str, swings: List[Dict[str, Any]]) -> Dict[str, Any]:
                n = len(swings)
                dual_cnt = sum(1 for sw in swings if sw["view_mode"] == "dual_view")
                sess_ids = {sw["session_id"] for sw in swings}

                metrics_out: Dict[str, Any] = {}
                consistency_scores: List[float] = []
                for m_key, lbl, unit, higher_better, scope in _GLOBAL_METRIC_SPECS:
                    vals = [float(sw[m_key]) for sw in swings if sw.get(m_key) is not None]
                    if not vals:
                        continue
                    p25, med, p75, iqr, c_score = _compute_quantiles(vals)
                    if c_score is not None and m_key in (
                        "shoulder_turn_change", "hip_shoulder_separation", "arm_extension",
                        "preparation_knee_flexion", "contact_lateral_distance", "weight_transfer",
                        "balance_drift", "racket_max_speed",
                    ):
                        consistency_scores.append(c_score)
                    mid = len(vals) // 2
                    early_med = round(float(statistics.median(vals[:mid])), 2) if len(vals) >= 4 else None
                    recent_med = round(float(statistics.median(vals[mid:])), 2) if len(vals) >= 4 else None
                    trend_delta = (
                        round(recent_med - early_med, 2)
                        if (early_med is not None and recent_med is not None)
                        else None
                    )
                    metrics_out[m_key] = {
                        "label": lbl,
                        "unit": unit,
                        "higher_better": higher_better,
                        "view_scope": scope,
                        "p25": p25,
                        "median": med,
                        "p75": p75,
                        "iqr": iqr,
                        "consistency_score": c_score,
                        "min": round(min(vals), 2),
                        "max": round(max(vals), 2),
                        "count": len(vals),
                        "total_swings": n,
                        "early_median": early_med,
                        "recent_median": recent_med,
                        "trend_delta": trend_delta,
                    }

                consistency_index = (
                    round(float(statistics.mean(consistency_scores)), 1)
                    if consistency_scores
                    else None
                )

                early_swings, recent_swings = swings[:n // 2], swings[n // 2:]
                # Warnings (overall + early vs recent rate comparison)
                total_counts: Dict[str, int] = {}
                early_counts: Dict[str, int] = {}
                recent_counts: Dict[str, int] = {}
                for sw in swings:
                    for w in set(sw.get("warnings") or []):
                        total_counts[w] = total_counts.get(w, 0) + 1
                for sw in early_swings:
                    for w in set(sw.get("warnings") or []):
                        early_counts[w] = early_counts.get(w, 0) + 1
                for sw in recent_swings:
                    for w in set(sw.get("warnings") or []):
                        recent_counts[w] = recent_counts.get(w, 0) + 1

                warnings_out = []
                denom_all = max(1, n)
                denom_e = max(1, len(early_swings))
                denom_r = max(1, len(recent_swings))
                for msg, cnt in sorted(total_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]:
                    e_rate = round((early_counts.get(msg, 0) / denom_e) * 100.0, 1) if n >= 4 else None
                    r_rate = round((recent_counts.get(msg, 0) / denom_r) * 100.0, 1) if n >= 4 else None
                    warnings_out.append(
                        {
                            "message": msg,
                            "count": cnt,
                            "rate_pct": round((cnt / denom_all) * 100.0, 1),
                            "early_rate_pct": e_rate,
                            "recent_rate_pct": r_rate,
                            "delta_pct": round(r_rate - e_rate, 1) if (e_rate is not None and r_rate is not None) else None,
                        }
                    )

                # Per-session chronological trend series on this side
                by_sess: Dict[str, List[Dict[str, Any]]] = {}
                sess_order: List[str] = []
                for sw in swings:
                    sid_k = sw["session_id"]
                    if sid_k not in by_sess:
                        by_sess[sid_k] = []
                        sess_order.append(sid_k)
                    by_sess[sid_k].append(sw)

                trend_series = []
                for sid_k in sess_order:
                    group = by_sess[sid_k]
                    pt: Dict[str, Any] = {
                        "session_id": sid_k,
                        "display_time": group[0]["display_time"],
                        "timestamp": group[0]["timestamp"],
                        "view_mode": group[0]["view_mode"],
                        "count": len(group),
                    }
                    sess_c = []
                    for m_key, _, _, _, _ in _GLOBAL_METRIC_SPECS:
                        m_vals = [float(sw[m_key]) for sw in group if sw.get(m_key) is not None]
                        if m_vals:
                            _, med, _, _, c_s = _compute_quantiles(m_vals)
                            pt[m_key] = med
                            if c_s is not None:
                                sess_c.append(c_s)
                    pt["consistency_index"] = round(float(statistics.mean(sess_c)), 1) if sess_c else None
                    trend_series.append(pt)

                patterns = _analyze_side_patterns(swings, trend_series, metrics_out, warnings_out)
                return {
                    "side": side_key,
                    "total_swings": n,
                    "session_count": len(sess_ids),
                    "dual_view_swings": dual_cnt,
                    "single_view_swings": n - dual_cnt,
                    "consistency_index": consistency_index,
                    "metrics": metrics_out,
                    "commonalities": patterns["commonalities"],
                    "contradictions": patterns["contradictions"],
                    "personal_attribution": _compute_personal_attribution(swings),
                    "coach_warnings": warnings_out,
                    "trend_series": trend_series,
                    "video_presets": _select_video_presets(swings, patterns["contradictions"]),
                    "swings": swings,
                }

            side_summaries = {}
            for side, swings in side_swings.items():
                if side != "other":
                    summary = _build_side_summary(side, swings)
                    summary["latest_review"] = self.get_latest_coach_review(pid, side)
                    side_summaries[side] = summary
            fh_summary = side_summaries["forehand"]
            bh_summary = side_summaries["backhand"]

            symmetry_comparison = []
            for m_key, lbl, unit, higher_better, scope in _GLOBAL_METRIC_SPECS:
                fm = fh_summary["metrics"].get(m_key)
                bm = bh_summary["metrics"].get(m_key)
                if not fm and not bm:
                    continue
                f_med = fm["median"] if fm else None
                b_med = bm["median"] if bm else None
                diff = round(f_med - b_med, 2) if (f_med is not None and b_med is not None) else None
                symmetry_comparison.append(
                    {
                        "key": m_key,
                        "label": lbl,
                        "unit": unit,
                        "higher_better": higher_better,
                        "view_scope": scope,
                        "fh": fm,
                        "bh": bm,
                        "fh_minus_bh": diff,
                    }
                )

            return {
                "player": dict(player_row),
                "days": days_val,
                "dedup": {
                    "enabled": dedup_enabled,
                    "raw_session_count": dedup_summary["raw_session_count"],
                    "unique_session_count": dedup_summary["unique_session_count"],
                    "duplicate_session_count": dedup_summary["duplicate_session_count"],
                    "duplicate_group_count": dedup_summary["duplicate_group_count"],
                    "hidden_session_ids": dedup_summary["hidden_session_ids"] if dedup_enabled else [],
                    "groups": dedup_summary["groups"],
                },
                "total_sessions": len(sessions_catalog),
                "total_swings": (
                    fh_summary["total_swings"]
                    + bh_summary["total_swings"]
                    + len(side_swings["other"])
                ),
                "other_swings_count": len(side_swings["other"]),
                **side_summaries,
                "symmetry_comparison": symmetry_comparison,
                "sessions_catalog": sessions_catalog,
            }

    def save_coach_review(
        self,
        player_id: str,
        stroke_side: str,
        provider: str,
        model: str,
        review_text: str,
        session_ids: Optional[List[str]] = None,
        video_paths: Optional[List[str]] = None,
        evidence_packet: Optional[Dict[str, Any]] = None,
        days_scope: str = "all",
        dedup: int = 1,
        event_revisions: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """Save a generated AI coaching review record into SQLite."""
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        side = normalize_stroke_side(stroke_side)
        now_dt = datetime.now()
        now_ts = now_dt.timestamp()
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        review_id = f"rev_{int(now_ts)}_{uuid.uuid4().hex[:6]}"
        sids_json = json.dumps(session_ids or [], ensure_ascii=False)
        vpaths_json = json.dumps(video_paths or [], ensure_ascii=False)
        evidence_json = json.dumps(evidence_packet or {}, ensure_ascii=False)

        with self._lock, self._connect() as conn:
            current_revisions = self._review_revision_ids(conn, session_ids or [])
            if event_revisions is None:
                event_revisions = current_revisions
            revisions_json = json.dumps(event_revisions, ensure_ascii=False)
            stale = self._stale_sessions(event_revisions, current_revisions)
            conn.execute(
                """
                INSERT INTO coach_reviews (
                    review_id, player_id, stroke_side, provider, model,
                    review_text, session_ids_json, video_paths_json, evidence_json, event_revisions_json,
                    days_scope, dedup, created_at, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id, pid, side, str(provider), str(model),
                    str(review_text), sids_json, vpaths_json, evidence_json, revisions_json,
                    str(days_scope or "all"), int(dedup), now_str, now_ts
                ),
            )

        return {
            "review_id": review_id,
            "player_id": pid,
            "stroke_side": side,
            "provider": provider,
            "model": model,
            "review_text": review_text,
            "session_ids": session_ids or [],
            "video_paths": video_paths or [],
            "swing_refs": _review_swing_refs(evidence_packet),
            "evidence_version": (evidence_packet or {}).get("evidence_version"),
            "event_revisions": event_revisions,
            "stale": bool(stale),
            "stale_session_ids": stale,
            "days_scope": days_scope,
            "dedup": dedup,
            "created_at": now_str,
            "timestamp": now_ts,
        }

    def get_latest_coach_review(
        self,
        player_id: str,
        stroke_side: str = "forehand",
    ) -> Optional[Dict[str, Any]]:
        """Retrieve the latest coach review for a player and stroke side."""
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        side = normalize_stroke_side(stroke_side)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT review_id, player_id, stroke_side, provider, model,
                       review_text, session_ids_json, video_paths_json, evidence_json, event_revisions_json,
                       days_scope, dedup, created_at, timestamp
                FROM coach_reviews
                WHERE player_id = ? AND stroke_side = ?
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (pid, side),
            ).fetchone()
            if not row:
                return None
            return self._format_review_row(conn, row)

    def list_coach_reviews(
        self,
        player_id: str,
        stroke_side: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """List historical coach reviews for a player."""
        pid = str(player_id or DEFAULT_PLAYER_ID).strip() or DEFAULT_PLAYER_ID
        clause = "WHERE player_id = ?"
        params: List[Any] = [pid]
        if stroke_side:
            clause += " AND stroke_side = ?"
            params.append(normalize_stroke_side(stroke_side))
        params.append(max(1, min(100, int(limit))))

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT review_id, player_id, stroke_side, provider, model,
                       review_text, session_ids_json, video_paths_json, evidence_json, event_revisions_json,
                       days_scope, dedup, created_at, timestamp
                FROM coach_reviews
                {clause}
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._format_review_row(conn, r) for r in rows]

    def _review_revision_ids(self, conn, session_ids):
        if not session_ids:
            return {}
        placeholders = ",".join("?" for _ in session_ids)
        revisions = self._session_revisions(conn, f"session_id IN ({placeholders})", session_ids)
        return {sid: revisions[sid][1]["revision_id"] if sid in revisions else None for sid in session_ids}

    @staticmethod
    def _stale_sessions(saved, current):
        return sorted(sid for sid in saved.keys() | current.keys() if saved.get(sid) != current.get(sid))

    def _format_review_row(self, conn, row: Any) -> Dict[str, Any]:
        try:
            sids = json.loads(row["session_ids_json"] or "[]")
        except Exception:
            sids = []
        try:
            vpaths = json.loads(row["video_paths_json"] or "[]")
        except Exception:
            vpaths = []
        try:
            ev = json.loads(row["evidence_json"] or "{}")
        except Exception:
            ev = {}
        try:
            saved_revisions = json.loads(row["event_revisions_json"] or "{}")
        except (TypeError, ValueError):
            saved_revisions = {}
        saved_revisions = saved_revisions if isinstance(saved_revisions, dict) else {}
        stale = self._stale_sessions(saved_revisions, self._review_revision_ids(conn, sids))
        return {
            "review_id": str(row["review_id"]),
            "player_id": str(row["player_id"]),
            "stroke_side": str(row["stroke_side"]),
            "provider": str(row["provider"]),
            "model": str(row["model"]),
            "review_text": str(row["review_text"]),
            "session_ids": sids,
            "video_paths": vpaths,
            "evidence_packet": ev,
            "swing_refs": _review_swing_refs(ev),
            "evidence_version": ev.get("evidence_version") if isinstance(ev, dict) else None,
            "event_revisions": saved_revisions,
            "stale": bool(stale),
            "stale_session_ids": stale,
            "days_scope": str(row["days_scope"]),
            "dedup": int(row["dedup"]),
            "created_at": str(row["created_at"]),
            "timestamp": float(row["timestamp"]),
        }
