import json
import tempfile
import unittest
from pathlib import Path

from control_panel.db_store import SessionDatabase
from control_panel.training_history import TrainingHistory
from session_evidence_bundle import EVIDENCE_BUNDLE_SCHEMA_VERSION


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def swing(event_id, stroke_type):
    return {"event_id": event_id, "stroke_type": stroke_type}


class TrainingHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = (Path(self.temp.name) / "workspace").resolve()
        self.results = self.workspace / "data" / "analysis_results"
        self.db = SessionDatabase(self.workspace / "data" / "tennis_sessions.db")
        self.history = TrainingHistory(self.workspace, self.db)

    def make_snapshot(self, relative_path, session_id, events):
        return write_json(
            self.results / relative_path,
            {"session": {"session_id": session_id, "started_at_unix_ns": 2_000_000_000}, "events": events},
        )

    def records(self):
        return {record["session_id"]: record for record in self.history.records()}

    def test_reads_manifest_pointer_and_preserves_missing_database_record(self):
        self.db.create_or_update_player("Player", player_id="player-a")
        self.db.upsert_session(
            session_id="missing-run",
            player_id="player-a",
            display_time="1970-01-01 00:00:01",
            timestamp=1,
            session_dir=str(self.results / "removed"),
            events=[swing(1, "Backhand")],
        )
        home = self.results / "past-runs"
        events_file = self.make_snapshot("past-runs/records/events-index.json", "linked-run", [
            swing(1, "Forehand"),
            swing(2, "Backhand"),
            swing(3, "Two-Handed Backhand"),
            swing(4, "Unknown"),
        ])
        (home / "report notes.html").write_text("<p>Report</p>")
        (home / "preview.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        upload = self.workspace / "data" / "uploads" / "source file.mov"
        upload.parent.mkdir()
        upload.write_bytes(b"sample")
        external = Path(self.temp.name) / "outside.mp4"
        external.write_bytes(b"sample")
        (home / "linked.mp4").symlink_to(external)
        write_json(home / "training_evidence_manifest.json", {
            "schema_version": EVIDENCE_BUNDLE_SCHEMA_VERSION,
            "session": {"session_id": "linked-run"},
            "artifacts": [
                {"role": "event_snapshot", "path": "records/events-index.json"},
                {"role": "report", "path": "report notes.html"},
                {"role": "source_video", "path": "../../uploads/source file.mov"},
                {"role": "annotated_video", "path": "linked.mp4"},
                {"role": "roi_preview", "path": "preview.png"},
            ],
        })

        records = self.records()
        self.assertEqual(set(records), {"linked-run", "missing-run"})
        self.assertEqual(list(records), ["linked-run", "missing-run"])
        self.assertEqual(records["missing-run"]["file_status"], "missing")
        self.assertEqual(records["missing-run"]["player_id"], "player-a")
        self.assertEqual(records["missing-run"]["event_count"], 1)
        self.assertEqual(records["missing-run"]["links"], {})
        linked = records["linked-run"]
        self.assertEqual(linked["file_status"], "available")
        self.assertFalse(linked["registered"])
        self.assertEqual(linked["source_name"], "source file.mov")
        self.assertEqual(linked["strokes"], {
            "forehand": 1, "single_handed_backhand": 1, "two_handed_backhand": 1, "other": 1,
        })
        self.assertEqual(linked["links"], {
            "events": "/artifacts/data/analysis_results/past-runs/records/events-index.json",
            "manifest": "/artifacts/data/analysis_results/past-runs/training_evidence_manifest.json",
            "report": "/artifacts/data/analysis_results/past-runs/report%20notes.html",
            "source_video": "/artifacts/data/uploads/source%20file.mov",
        })
        self.assertEqual(linked["preview_url"], "/artifacts/data/analysis_results/past-runs/preview.png")
        self.assertEqual(self.history.event_path("linked-run"), events_file.resolve())
        self.assertIsNone(self.history.event_path("../linked-run"))
        self.assertEqual(self.history.event_paths(("linked-run", "missing-run", "../linked-run")), {
            "linked-run": events_file.resolve(),
        })
        self.assertEqual(set(self.db.get_session_signatures()), {"missing-run"})
        outcome = self.history.reindex()
        self.assertEqual((outcome["added"], outcome["missing"]), (1, 1))
        self.assertEqual(self.records()["missing-run"]["player_id"], "player-a")

    def test_relocated_snapshot_keeps_database_identity(self):
        event_file = self.make_snapshot("old-practice/tennis_swing_events.json", "practice", [swing(1, "Forehand")])
        self.assertEqual(self.history.reindex()["added"], 1)
        signature = self.db.get_session_signatures()["practice"]
        self.db.create_or_update_player("Player", player_id="player-a")
        self.db.assign_session_player("practice", "player-a")
        directory = event_file.parent.rename(self.results / "renamed-practice")
        self.assertTrue(self.records()["practice"]["needs_reindex"])
        self.assertEqual(self.history.reindex()["updated"], 1)
        self.assertEqual(self.db.get_session_signatures(), {"practice": signature})
        self.assertEqual(self.db.get_swing_event_record("practice", 1)["session_dir"], str(directory))
        self.assertEqual(self.records()["practice"]["player_id"], "player-a")
        self.assertEqual(self.history.event_path("practice"), directory / event_file.name)

    def test_reindex_is_idempotent_and_skips_archives_and_active_run(self):
        flat = self.results / "exports"
        first = write_json(flat / "morning_swing_events.json", {"events": [swing(1, "Backhand")]})
        write_json(flat / "evening_swing_events.json", [swing(1, "Two-Handed Backhand")])
        (flat / "morning_swing_report.html").write_text("<p>Morning</p>")
        (flat / "morning.mp4").write_bytes(b"sample")
        archived = self.make_snapshot(
            "control_panel_duplicates_archive/old-run/old_swing_events.json",
            "old-run", [swing(1, "Forehand")],
        )
        self.make_snapshot("control_panel/live-run/live_swing_events.json", "live-run", [swing(1, "Forehand")])

        history = self.records()
        self.assertEqual(history["old-run"]["file_status"], "archived")
        self.assertEqual(self.history.event_path("old-run"), archived.resolve())
        first_id = next(sid for sid, row in history.items() if "report" in row["links"])
        self.assertEqual(self.history.event_path(first_id), first.resolve())
        self.assertIn("analysis_video", history[first_id]["links"])
        outcome = self.history.reindex(exclude_session_id="live-run")
        self.assertEqual((outcome["added"], outcome["updated"], outcome["archived"], outcome["skipped_active"]),
                         (2, 0, 1, 1))
        self.assertEqual(set(self.db.get_session_signatures()), set(history) - {"old-run", "live-run"})
        self.assertTrue(self.records()[first_id]["registered"])
        self.assertEqual(self.history.reindex(exclude_session_id="live-run")["unchanged"], 2)
        self.db.create_or_update_player("Player", player_id="player-a")
        self.db.assign_session_player(first_id, "player-a")
        write_json(first, {"events": [swing(1, "Backhand"), swing(2, "Backhand")]})
        self.assertTrue(self.records()[first_id]["needs_reindex"])
        self.assertEqual(self.history.reindex(exclude_session_id="live-run")["updated"], 1)
        self.assertEqual(self.records()[first_id]["player_id"], "player-a")
        self.assertEqual(self.records()[first_id]["strokes"]["single_handed_backhand"], 2)

    def test_duplicate_run_id_and_disagreeing_manifest_never_import(self):
        self.make_snapshot("first/session_swing_events.json", "same-id", [])
        self.make_snapshot("second/session_swing_events.json", "same-id", [])
        self.make_snapshot("third/session_swing_events.json", "snapshot-id", [])
        write_json(self.results / "third" / "session_evidence_manifest.json", {
            "schema_version": EVIDENCE_BUNDLE_SCHEMA_VERSION,
            "session": {"session_id": "manifest-id"},
            "artifacts": [{"role": "event_snapshot", "path": "session_swing_events.json"}],
        })
        records = self.records()
        self.assertEqual(set(records), {"same-id", "snapshot-id", "manifest-id"})
        for sid, row in records.items():
            self.assertEqual(row["file_status"], "conflict")
            self.assertEqual(row["links"], {})
            self.assertIsNone(self.history.event_path(sid))
        self.assertEqual(self.history.reindex()["conflicts"], 3)
        self.assertEqual(self.db.get_session_signatures(), {})

    def test_invalid_event_ids_are_conflicts(self):
        cases = {
            "missing-id": [{"stroke_type": "Forehand"}],
            "boolean-id": [swing(True, "Forehand")],
            "string-id": [swing("1", "Forehand")],
            "duplicate-id": [swing(1, "Forehand"), swing(1, "Backhand")],
        }
        for sid, events in cases.items():
            self.make_snapshot(f"{sid}/test_swing_events.json", sid, events)
        self.assertEqual(
            {sid: row["file_status"] for sid, row in self.records().items()},
            dict.fromkeys(cases, "conflict"),
        )
        self.assertEqual(self.history.reindex()["conflicts"], len(cases))
        self.assertEqual(self.db.get_session_signatures(), {})


if __name__ == "__main__":
    unittest.main()
