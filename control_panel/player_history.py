"""Training history views, operator-confirmed ownership and evidence links."""

from __future__ import annotations

from bisect import bisect_left
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import quote

from analysis_metric_delivery import event_analysis_metrics
from control_panel.db_store import (
    DEFAULT_PLAYER_ID,
    _SESSION_ID_SAFE_PATTERN,
    classify_stroke_category,
)
from control_panel.effective_events import event_reference, load_effective_event_revision
from control_panel.training_history import TrainingHistory


_NEARBY_SECONDS = 6 * 60 * 60
_HISTORY_SCOPES = {"player", "project", "unassigned", "archived", "deleted"}
_STROKES = {"all", "forehand", "single_handed_backhand", "two_handed_backhand"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class PlayerHistoryWorkflow:
    def __init__(self, workspace, database):
        self.workspace = Path(workspace).resolve()
        self.db = database
        self.catalogue = TrainingHistory(self.workspace, database)
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS player_history_avatars (
                    player_id TEXT PRIMARY KEY REFERENCES players(player_id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS player_avatar_images (
                    player_id TEXT PRIMARY KEY REFERENCES player_history_avatars(player_id) ON DELETE CASCADE,
                    jpeg BLOB NOT NULL,
                    revision TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS invalidate_reassigned_avatar
                AFTER UPDATE OF player_id ON sessions WHEN OLD.player_id <> NEW.player_id
                BEGIN
                    DELETE FROM player_history_avatars WHERE session_id = OLD.session_id;
                END
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS player_history_deleted (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                    snapshot_version TEXT
                )
            """)
            if not any(row["name"] == "snapshot_version" for row in conn.execute("PRAGMA table_info(player_history_deleted)")):
                conn.execute("ALTER TABLE player_history_deleted ADD COLUMN snapshot_version TEXT")

    @staticmethod
    def _photo(player_id, session_id, revision):
        return {"session_id": session_id,
                "url": f"/api/players/avatar?player_id={quote(player_id, safe='')}&v={revision}"}

    def avatars(self):
        with self.db._lock, closing(self.db._connect()) as conn:
            return self._avatars(conn)

    def _avatars(self, conn):
        rows = conn.execute("""
            SELECT a.player_id, a.session_id, i.revision FROM player_history_avatars a
            JOIN sessions s USING (session_id, player_id)
            LEFT JOIN player_avatar_images i USING (player_id)
            WHERE a.player_id != 'default'
              AND NOT EXISTS (SELECT 1 FROM player_history_deleted d WHERE d.session_id=a.session_id)
        """).fetchall()
        return {r["player_id"]: self._photo(r["player_id"], r["session_id"], r["revision"])
                if r["revision"] else {"session_id": r["session_id"]} for r in rows}

    def avatar_bytes(self, player_id, revision):
        with self.db._lock, closing(self.db._connect()) as conn:
            row = conn.execute("""
                SELECT i.jpeg FROM player_avatar_images i
                JOIN player_history_avatars a USING (player_id)
                JOIN sessions s USING (session_id, player_id)
                WHERE i.player_id=? AND i.revision=? AND i.player_id!='default'
                  AND NOT EXISTS (SELECT 1 FROM player_history_deleted d WHERE d.session_id=a.session_id)
            """, (player_id, revision)).fetchone()
        return row["jpeg"] if row else None

    def _avatar(self, player_id, records):
        photo = self.avatars().get(player_id)
        if not photo or photo.get("url"):
            return photo
        # Legacy references can still display their original preview until upgraded.
        record = next((r for r in records if r["session_id"] == photo["session_id"]), None)
        if record and record["file_status"] == "available" and record.get("preview_url"):
            return dict(photo, url=record["preview_url"])
        return None

    def hidden_session_ids(self, records=None):
        with self.db._lock, closing(self.db._connect()) as conn:
            tombstones = {
                row["session_id"]: row["snapshot_version"]
                for row in conn.execute("SELECT session_id, snapshot_version FROM player_history_deleted")
            }
            if not tombstones:
                return set()
            if records is None:
                records = self.catalogue.records()
        return {
            row["session_id"] for row in records
            if row["session_id"] in tombstones and (
                row["file_status"] == "missing"
                or (row["deletion_snapshot"] and row["deletion_snapshot"] == tombstones[row["session_id"]])
            )
        }

    def overview(self, player_id, scope="player", offset=0, limit=25):
        if scope not in _HISTORY_SCOPES:
            raise ValueError("无效的训练历史范围")
        players = self.db.list_players()
        player_id = player_id or DEFAULT_PLAYER_ID
        player = next((row for row in players if row["player_id"] == player_id), None)
        if player is None:
            raise ValueError("未找到指定学员")
        records = self.catalogue.records()
        hidden_ids = self.hidden_session_ids(records)
        deleted = [row for row in records if row["session_id"] in hidden_ids]
        records = [row for row in records if row["session_id"] not in hidden_ids]
        profile = {
            "player_id": player_id,
            "display_name": player["display_name"],
            "avatar": self._avatar(player_id, records),
        }
        owned = [
            row for row in records
            if row["player_id"] == player_id and row["file_status"] != "archived"
        ]
        entries = records
        if scope == "player":
            entries = owned
        elif scope == "archived":
            entries = [row for row in records if row["file_status"] == "archived"]
        elif scope == "deleted":
            missing_ids = {row["session_id"] for row in deleted if row["file_status"] == "missing"}
            with self.db._lock, closing(self.db._connect()) as conn:
                purge_ids = self._purgeable_ids(conn, missing_ids)
            purgeable = set(purge_ids)
            entries = [{**row, "purgeable": row["session_id"] in purgeable} for row in deleted]
        elif scope == "unassigned":
            anchors = sorted(
                row["timestamp"] for row in owned
                if player_id != DEFAULT_PLAYER_ID and row["registered"] and row["file_status"] == "available"
                and math.isfinite(row["timestamp"]) and row["timestamp"] > 0
            )
            entries = [
                {**row, "near_seconds": self._nearby(row["timestamp"], anchors)}
                for row in records
                if row["player_id"] == DEFAULT_PLAYER_ID and row["file_status"] != "archived"
            ]
            entries.sort(key=lambda row: (
                row["near_seconds"] is None,
                row["near_seconds"] if row["near_seconds"] is not None else 0,
                -row["timestamp"],
                row["session_id"],
            ))
        limit, offset = max(1, min(100, limit)), max(0, offset)
        page = entries[offset:offset + limit]
        if scope != "deleted":
            page = [{**row, "deletable": self._deletable(row)} for row in page]
        event_paths = self.catalogue.event_paths(row["session_id"] for row in page)
        for index, row in enumerate(page):
            path = event_paths.get(row["session_id"])
            revision = load_effective_event_revision(path) if path is not None else None
            if revision is not None:
                strokes = dict.fromkeys(row["strokes"], 0)
                for event in revision["events"]:
                    category = classify_stroke_category(event.get("stroke_type"))
                    if not event.get("is_shadow_swing") and category in strokes:
                        strokes[category] += 1
                page[index] = {**row, "event_count": len(revision["events"]), "strokes": strokes,
                               "event_revision_id": revision["revision_id"],
                               "event_revision_source": revision["revision_source"]}
        result = {"player": profile, "entries": page,
                  "total": len(entries), "offset": offset, "limit": limit}
        if scope == "deleted":
            result["purge"] = {"count": len(purge_ids), "revision": self._purge_revision(purge_ids)}
        return result

    @staticmethod
    def _nearby(timestamp, anchors):
        if not anchors or not math.isfinite(timestamp) or timestamp <= 0:
            return None
        index = bisect_left(anchors, timestamp)
        delta = min(abs(timestamp - t) for t in anchors[max(0, index - 1):index + 1])
        return round(delta) if delta <= _NEARBY_SECONDS else None

    def reindex(self, active_session_id=None):
        return self.catalogue.reindex(exclude_session_id=active_session_id)

    @staticmethod
    def _deletable(record):
        return record["registered"] and (
            record["file_status"] == "missing"
            or (
                record["deletion_snapshot"] is not None
                and (record["event_count"] == 0 or record["player_id"] == DEFAULT_PLAYER_ID)
            )
        )

    def delete_record(self, session_id, snapshot_version=None):
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            record = self.catalogue.record(session_id)
            if not record or not self._deletable(record):
                raise ValueError("只能删除训练文件缺失的记录，或无会话视频和截图的空记录、待认领记录")
            if record["deletion_snapshot"] != snapshot_version:
                raise ValueError("训练记录已变化，请刷新后重新确认")
            conn.execute("""
                INSERT INTO player_history_deleted (session_id, snapshot_version) VALUES (?, ?)
                ON CONFLICT(session_id) DO UPDATE SET snapshot_version = excluded.snapshot_version
            """, (session_id, snapshot_version))
        return {"session_id": session_id}

    def restore(self, session_id):
        with self.db._lock, self.db._connect() as conn:
            conn.execute("DELETE FROM player_history_deleted WHERE session_id = ?", (session_id,))
        return {"session_id": session_id}

    def _purgeable_ids(self, conn, missing_ids):
        if not missing_ids:
            return []
        referenced = set()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='coach_plans'").fetchone():
            referenced.update(r[0] for r in conn.execute(
                "SELECT session_id FROM coach_plans UNION SELECT target FROM coach_retests WHERE target IS NOT NULL"))
        for review in conn.execute("SELECT session_ids_json, evidence_json FROM coach_reviews"):
            try:
                session_ids = json.loads(review["session_ids_json"] or "[]")
                evidence = json.loads(review["evidence_json"] or "{}")
                swing_refs = evidence.get("swing_refs", [])
                if not isinstance(session_ids, list) or not isinstance(swing_refs, list):
                    return []
                referenced.update(session_ids)
                referenced.update(ref["session_id"] for ref in swing_refs)
            except (TypeError, ValueError, AttributeError, KeyError):
                return []
        ids = []
        for row in conn.execute("""
            SELECT s.session_id, s.session_dir, s.source_path
            FROM sessions s JOIN player_history_deleted d USING (session_id)
            WHERE s.event_count = 0
                AND NOT EXISTS (SELECT 1 FROM swing_events e WHERE e.session_id = s.session_id)
                AND NOT EXISTS (SELECT 1 FROM swing_metrics m WHERE m.session_id = s.session_id)
                AND NOT EXISTS (SELECT 1 FROM player_history_avatars a WHERE a.session_id = s.session_id)
            ORDER BY s.session_id
        """):
            sid = row["session_id"]
            if sid not in missing_ids or sid in referenced or not _SESSION_ID_SAFE_PATTERN.fullmatch(sid):
                continue
            paths = (row["session_dir"], row["source_path"], self.catalogue.results / "control_panel" / sid)
            if not any(self._path_present(path) for path in paths if path):
                ids.append(sid)
        return ids

    def _path_present(self, path):
        try:
            (self.workspace / path).lstat()
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            return True
        return True

    @staticmethod
    def _purge_revision(ids):
        return sha256(json.dumps(ids).encode()).hexdigest()

    def purge_missing(self, payload, active_ids):
        session_id = payload.get("session_id")
        revision = payload.get("revision")
        if (session_id is None) == (revision is None):
            raise ValueError("请指定单条记录或批量确认版本")
        if any(not isinstance(value, str) or not value for value in (session_id, revision) if value is not None):
            raise ValueError("训练记录或确认版本无效")
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            missing_ids = {row["session_id"] for row in self.catalogue.records() if row["file_status"] == "missing"}
            ids = self._purgeable_ids(conn, missing_ids - active_ids)
            if session_id is not None:
                if session_id not in ids:
                    raise ValueError("只能彻底删除已移到「已删除」且无关联数据的缺失记录")
                ids = [session_id]
            elif not ids or revision != self._purge_revision(ids):
                raise ValueError("可删除记录已变化，请刷新训练历史后重新确认")
            conn.executemany("DELETE FROM sessions WHERE session_id = ?", ((sid,) for sid in ids))
        return {"deleted_count": len(ids)}

    def _confirmed_candidate(self, payload):
        session_id = str(payload.get("session_id") or "").strip()
        player_id = str(payload.get("player_id") or "").strip()
        if not player_id or player_id == DEFAULT_PLAYER_ID:
            raise ValueError("请选择具体学员")
        record = self.catalogue.record(session_id)
        if not record or not record["registered"] or record["file_status"] != "available":
            raise ValueError("训练文件未登记或不可用")
        return player_id, record

    def assign(self, payload):
        player_id, record = self._confirmed_candidate(payload)
        expected_owner = payload.get("expected_player_id", DEFAULT_PLAYER_ID)
        if not isinstance(expected_owner, str) or not expected_owner.strip():
            raise ValueError("请指定当前归属的学员")
        return self.db.assign_session_player(
            record["session_id"], player_id, expected_player_id=expected_owner
        )

    def set_avatar(self, payload):
        from control_panel.avatar import avatar_jpeg

        player_id, record = self._confirmed_candidate(payload)
        if record["player_id"] != player_id:
            raise ValueError("请先确认训练归属后再设为头像")
        requested_session = session_id = record["session_id"]
        only_missing = payload.get("only_missing") is True
        current = self.avatars().get(player_id)
        if only_missing and current:
            if current.get("url"):
                return current
            if current["session_id"] != session_id:
                session_id = current["session_id"]
                _, record = self._confirmed_candidate(dict(payload, session_id=session_id))
        source = self.db.get_session_source_status().get(session_id, {}).get("source_path")
        jpeg = avatar_jpeg(self.workspace, source, record.get("preview_url"))
        if not jpeg:
            raise ValueError("该场次没有可用的头像画面，请选择其他录像")
        revision = sha256(jpeg).hexdigest()[:20]
        with self.db._lock, closing(self.db._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for sid in {requested_session, session_id}:
                owner = conn.execute("""
                    SELECT player_id FROM sessions WHERE session_id=?
                    AND NOT EXISTS (SELECT 1 FROM player_history_deleted WHERE session_id=?)
                """, (sid, sid)).fetchone()
                if owner is None or owner["player_id"] != player_id:
                    raise ValueError("录像归属已变化，请刷新后重新确认")
            if self._avatars(conn).get(player_id) != current:
                raise ValueError("学员头像已变化，请刷新后重新确认")
            conn.execute("""
                INSERT INTO player_history_avatars (player_id, session_id) VALUES (?, ?)
                ON CONFLICT(player_id) DO UPDATE SET session_id = excluded.session_id
            """, (player_id, session_id))
            conn.execute("""
                INSERT INTO player_avatar_images (player_id, jpeg, revision) VALUES (?, ?, ?)
                ON CONFLICT(player_id) DO UPDATE SET jpeg=excluded.jpeg, revision=excluded.revision,
                    updated_at=CURRENT_TIMESTAMP
            """, (player_id, jpeg, revision))
        return self._photo(player_id, session_id, revision)

    def _media_url(self, events_path, value, suffixes):
        if events_path is None or not isinstance(value, str) or not value.strip():
            return None
        source = Path(value)
        try:
            directory = events_path.parent.resolve()
            path = (directory / source).resolve()
            if path.suffix.lower() in suffixes and directory in path.parents and path.is_file():
                return "/artifacts/" + quote(path.relative_to(self.workspace).as_posix())
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def _event(self, payload, event_path, metrics):
        return {
            "event_id": payload.get("event_id"),
            **event_reference(payload),
            "stroke_type": payload.get("stroke_type"),
            "start_frame": payload.get("start_frame"),
            "contact_frame": payload.get("contact_frame"),
            "end_frame": payload.get("end_frame"),
            "clip_url": self._media_url(event_path, payload.get("clip_path"), _VIDEO_SUFFIXES),
            "freeze_url": self._media_url(event_path, payload.get("impact_freeze_path"), _IMAGE_SUFFIXES),
            "metrics": metrics,
        }

    def events(self, session_id, stroke_type="all"):
        if stroke_type not in _STROKES:
            raise ValueError("无效的动作筛选")
        record = self.catalogue.record(session_id)
        if record is None:
            raise FileNotFoundError("未找到训练记录")
        event_path = self.catalogue.event_path(session_id)
        revision = load_effective_event_revision(event_path) if event_path is not None else None
        if revision is not None:
            events = [self._event(payload, event_path, self._snapshot_metrics(payload))
                      for payload in revision["events"] if not payload.get("is_shadow_swing")
                      and (stroke_type == "all" or classify_stroke_category(payload["stroke_type"]) == stroke_type)]
            return {"session_id": session_id, "events": events,
                    "event_revision_id": revision["revision_id"], "event_revision_source": revision["revision_source"]}
        with self.db._lock, self.db._connect() as conn:
            rows = conn.execute(
                """SELECT event_id, stroke_type, start_frame, contact_frame, end_frame, payload_json
                   FROM swing_events WHERE session_id = ? AND is_shadow_swing = 0 ORDER BY event_id""", (session_id,)
            ).fetchall()
            stored_metrics = conn.execute(
                """SELECT event_id, metric_key, metric_label, value_num, value_text, unit, coach_eligible
                   FROM swing_metrics WHERE session_id = ? ORDER BY event_id, metric_key""", (session_id,)
            ).fetchall()
        metrics = {}
        for row in stored_metrics:
            data = dict(row)
            metrics.setdefault(data.pop("event_id"), []).append(data)
        events = []
        for row in rows:
            payload = dict(row)
            try:
                original = json.loads(payload.pop("payload_json"))
            except (TypeError, ValueError):
                original = {}
            if isinstance(original, dict):
                payload.update({key: original.get(key) for key in ("clip_path", "impact_freeze_path")})
            events.append(self._event(payload, event_path, metrics.get(payload["event_id"], [])))
        if (not rows or record.get("needs_reindex")) and event_path is not None:
            try:
                document = json.loads(event_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                document = {}
            original_events = document.get("events", []) if isinstance(document, dict) else document
            if isinstance(original_events, list):
                events = []
                for payload in original_events:
                    if (not isinstance(payload, dict) or payload.get("is_shadow_swing")
                            or type(payload.get("event_id")) is not int):
                        continue
                    events.append(self._event(payload, event_path, self._snapshot_metrics(payload)))
        if stroke_type != "all":
            events = [item for item in events if classify_stroke_category(item["stroke_type"]) == stroke_type]
        return {"session_id": session_id, "events": events}

    @staticmethod
    def _snapshot_metrics(payload):
        recorded = payload.get("analysis_metrics")
        if not isinstance(recorded, list):
            try:
                recorded = event_analysis_metrics(payload)
            except (TypeError, ValueError, AttributeError, OverflowError):
                return []
        metrics = []
        for entry in recorded:
            if not isinstance(entry, dict) or not entry.get("key"):
                continue
            value = entry.get("value")
            numeric = type(value) in (int, float) and math.isfinite(value)
            if numeric or isinstance(value, str):
                metrics.append({
                    "metric_key": entry["key"], "metric_label": entry.get("label") or entry["key"],
                    "value_num": value if numeric else None,
                    "value_text": value if isinstance(value, str) else None,
                    "unit": entry.get("unit"), "coach_eligible": bool(entry.get("coach_eligible")),
                })
        return metrics

    def review_references(self, swings):
        event_keys = {
            (swing["session_id"], swing["event_id"]): swing.get("event_revision_id") for swing in swings
            if isinstance(swing.get("session_id"), str) and swing["session_id"]
            and type(swing.get("event_id")) is int
        }
        event_paths = self.catalogue.event_paths({key[0] for key in event_keys})
        requested = {}
        for session_id, event_id in event_keys:
            requested.setdefault(session_id, set()).add(event_id)
        records = self.db.get_swing_event_records(requested)
        references = []
        for (session_id, event_id), expected_revision in event_keys.items():
            record = records.get((session_id, event_id))
            try:
                payload = json.loads(record["payload_json"]) if record else {}
            except (TypeError, ValueError):
                payload = {}
            payload = payload if isinstance(payload, dict) else {}
            if payload.get("event_revision_id") != expected_revision:
                continue
            path = event_paths.get(session_id)
            references.append({
                "session_id": session_id, "event_id": event_id,
                **event_reference(payload),
                "clip_url": self._media_url(path, payload.get("clip_path"), _VIDEO_SUFFIXES),
                "freeze_url": self._media_url(path, payload.get("impact_freeze_path"), _IMAGE_SUFFIXES),
            })
        return references
