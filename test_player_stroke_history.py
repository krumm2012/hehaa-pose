import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from control_panel.db_store import SessionDatabase


class PlayerStrokeHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.db_path = self.workspace / "data" / "tennis_sessions.db"
        self.db = SessionDatabase(self.db_path)

    def store_session(self, session_id, timestamp, strokes):
        session_dir = self.workspace / "data" / "analysis_results" / "control_panel" / session_id
        session_dir.mkdir(parents=True)
        events = []
        for event_id, (stroke, turn, shadow) in enumerate(strokes, start=1):
            clip_path = f"clip_{event_id}.mp4"
            (session_dir / clip_path).touch()
            events.append({
                "event_id": event_id,
                "stroke_type": stroke,
                "is_shadow_swing": shadow,
                "clip_path": clip_path,
                "biomechanics": {"metrics": {
                    "shoulder_turn_change": {"unit": "deg_2d", "value": turn},
                }},
            })
        self.db.upsert_session(
            session_id=session_id, display_time=session_id, timestamp=timestamp,
            events=events, session_dir=str(session_dir),
        )

    def test_subtype_comparison_and_profiles_use_matching_events(self):
        self.store_session("mixed", 1.0, [
            ("Backhand", 11.0, False),
            ("Two-Handed Backhand", 31.0, False),
            ("Forehand", 51.0, False),
            ("Backhand", 110.0, True),
            ("Two-Handed Backhand", 130.0, True),
            ("Unknown", 70.0, False),
        ])
        self.store_session("forehand_only", 2.0, [("Forehand", 53.0, False)])
        self.store_session("shadow_only", 3.0, [("Backhand", 116.0, True)])
        profile = self.db.get_player_global_profile()

        for scope, raw_stroke, event_id, median in [
            ("single_handed_backhand", "Backhand", 1, 11.0),
            ("two_handed_backhand", "Two-Handed Backhand", 2, 31.0),
        ]:
            with self.subTest(scope=scope):
                clip_url = f"/artifacts/data/analysis_results/control_panel/mixed/clip_{event_id}.mp4"
                compared = self.db.compare_player_sessions(stroke_type=scope, limit=1)
                self.assertEqual(compared["session_count"], 1)
                session = compared["sessions"][0]
                self.assertEqual(session["session_id"], "mixed")
                self.assertEqual(session["matched_swings"], 1)
                self.assertEqual([swing["stroke_type"] for swing in session["swings"]], [raw_stroke])
                self.assertEqual(session["swings"][0]["clip_url"], clip_url)
                metric = session["metrics"]["shoulder_turn_change"]
                self.assertEqual((metric["count"], metric["median"]), (1, median))

                side = profile[scope]
                self.assertEqual([swing["stroke_type"] for swing in side["swings"]], [raw_stroke])
                self.assertEqual(side["swings"][0]["clip_url"], clip_url)
                self.assertEqual(side["metrics"]["shoulder_turn_change"]["median"], median)
                self.assertEqual(side["video_presets"]["best"], {"session_id": "mixed", "event_id": event_id})
                self.assertEqual(side["trend_series"][0]["count"], 1)

        legacy = self.db.compare_player_sessions(stroke_type="Backhand")
        self.assertEqual([sw["stroke_type"] for sw in legacy["sessions"][0]["swings"]], [
            "Backhand", "Two-Handed Backhand",
        ])
        self.assertEqual([sw["event_id"] for sw in profile["backhand"]["swings"]], [1, 2])
        self.assertEqual(profile["forehand"]["total_swings"], 2)
        self.assertEqual(profile["other_swings_count"], 1)
        self.assertEqual(profile["total_swings"], 5)
        self.assertEqual(profile["forehand"]["swings_with_qualified_metrics"], 0)

    def test_median_is_rounded_after_aggregation_in_both_views(self):
        self.store_session("precision", 1.0, [("Forehand", 12.004, False), ("Forehand", 12.012, False)])
        profile = self.db.get_player_global_profile()["forehand"]
        comparison = self.db.compare_player_sessions(stroke_type="Forehand")["sessions"][0]
        self.assertEqual(profile["metrics"]["shoulder_turn_change"]["median"], 12.01)
        point = profile["trend_series"][0]
        self.assertEqual(point["shoulder_turn_change"], comparison["metrics"]["shoulder_turn_change"]["median"])
        self.assertEqual(point["consistency_index"], comparison["consistency_index"])

    def test_time_duplicate_shadow_and_review_scope_match_profile(self):
        now = datetime.now(timezone.utc).timestamp()
        self.store_session("old", now - 40*86400, [("Forehand", 10, False)])
        self.store_session("fresh", now - 2*86400, [("Forehand", 30, False), ("Forehand", 90, True)])
        self.store_session("repeat", now - 86400, [("Forehand", 40, False), ("Forehand", 99, True)])
        self.store_session("other", now - 10, [("Backhand", 15, False)])
        with closing(self.db._connect()) as conn, conn:
            conn.execute("UPDATE sessions SET source_sha256=? WHERE session_id IN ('fresh','repeat')", ("a"*64,))
        self.db.save_coach_review("default","forehand","local","model","all")
        self.db.save_coach_review("default","forehand","local","model","week",days_scope="7")
        for dedup, expected in [(True, ["repeat"]), (False, ["fresh","repeat"])]:
            profile = self.db.get_player_global_profile(days=7, dedup=dedup)["forehand"]
            comparison = self.db.compare_player_sessions(stroke_type="Forehand", days=7, dedup=dedup)
            self.assertEqual([row["session_id"] for row in comparison["sessions"]], expected)
            self.assertEqual([row["session_id"] for row in profile["trend_series"]], expected)
            self.assertEqual(comparison["sessions"][-1]["metrics"]["shoulder_turn_change"]["median"],40)
            self.assertEqual((profile["latest_review"] or {}).get("review_text"),"week" if dedup else None)
        self.assertEqual(self.db.get_player_global_profile()["forehand"]["latest_review"]["review_text"],"all")

    def test_reviews_keep_independent_scopes_after_reopen(self):
        refs = [{"session_id": "training", "event_id": 1, "clip_url": "/artifacts/clips/clip_1.mp4"}]

        def save(side, text, evidence=None):
            return self.db.save_coach_review(
                "default", side, "test-provider", "test-model", text,
                evidence_packet=evidence,
            )["review_id"]

        mixed = save("backhand", "旧版反手总评")
        single_older = save("single_handed_backhand", "第一次单反总评")
        single = save(" SINGLE_HANDED_BACKHAND ", "第二次单反总评", {"swing_refs": refs})
        double = save("two_handed_backhand", "双反总评")

        reopened = SessionDatabase(self.db_path)
        records = reopened.list_coach_reviews("default", "single_handed_backhand")
        self.assertEqual([review["review_id"] for review in records], [single, single_older])
        self.assertEqual(records[0]["swing_refs"], refs)
        self.assertEqual(records[0]["evidence_packet"], {"swing_refs": refs})
        self.assertEqual([r["review_id"] for r in reopened.list_coach_reviews("default", "backhand")], [mixed])
        self.assertEqual(reopened.get_latest_coach_review("default", "two_handed_backhand")["review_id"], double)
        self.assertIsNone(reopened.get_latest_coach_review("default", "forehand"))
        profile = reopened.get_player_global_profile()
        self.assertEqual(profile["single_handed_backhand"]["latest_review"]["review_id"], single)
        self.assertEqual(profile["backhand"]["latest_review"]["review_id"], mixed)
        with self.assertRaises(ValueError):
            reopened.list_coach_reviews("default", "unsupported")

    def test_same_name_creations_have_distinct_ids_and_explicit_id_updates(self):
        name = "Same player name with additional words for slug length"
        with patch("control_panel.db_store.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 11, 29, tzinfo=timezone.utc)
            first = self.db.create_or_update_player(name, notes="first")
            second = self.db.create_or_update_player(name, notes="second")
        self.assertNotEqual(first["player_id"], second["player_id"])
        self.assertLessEqual(len(first["player_id"]), 48)
        edited = self.db.create_or_update_player(name, player_id=first["player_id"], notes="edited")
        self.assertEqual(edited["player_id"], first["player_id"])
        same_name = {p["player_id"]: p["notes"] for p in self.db.list_players() if p["display_name"] == name}
        self.assertEqual(same_name, {first["player_id"]: "edited", second["player_id"]: "second"})

    def test_concurrent_reassignment_updates_one_owner_and_retries_safely(self):
        self.store_session("training", 1.0, [("Backhand", 11.0, False)])
        self.db.create_or_update_player("Player A", player_id="a")
        self.db.create_or_update_player("Player B", player_id="b")
        connections = {pid: SessionDatabase(self.db_path) for pid in ("a", "b")}
        start = threading.Barrier(2, timeout=5)

        def move(pid):
            start.wait()
            try:
                return connections[pid].assign_session_player("training", pid, expected_player_id="default")
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(move, ("a", "b")))
        winners = [result["player_id"] for result in results if result]
        self.assertEqual(len(winners), 1)
        winner = winners[0]
        retry = self.db.assign_session_player("training", winner, expected_player_id="default")
        self.assertEqual(retry["player_id"], winner)
        with closing(sqlite3.connect(self.db_path)) as connection:
            for table in ("sessions", "swing_events", "swing_metrics"):
                self.assertEqual(connection.execute(
                    f"SELECT DISTINCT player_id FROM {table} WHERE session_id = ?", ("training",),
                ).fetchall(), [(winner,)])
        with self.assertRaises(ValueError):
            self.db.assign_session_player("missing", winner, expected_player_id="default")
        self.assertNotIn("missing", self.db.get_session_player_map())
        self.assertEqual(self.db.assign_session_player("prebound", winner)["player_id"], winner)
