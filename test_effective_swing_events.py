import hashlib
import json
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from control_panel.db_analytics import _compute_fatigue_split
from control_panel.effective_events import load_effective_event_revision
from control_panel.session_store import SessionStore
from manual_review_workflow import _atomic_json, _publish_review, _sha256_json


def event(event_id, start, contact, end, stroke, elbow=100):
    return {
        "event_id": event_id, "start_frame": start, "end_frame": end,
        "contact_frame": contact, "stroke_type": stroke, "contact_status": "candidate",
        "biomechanics": {"metrics": {"arm_extension": {"value": elbow, "unit": "deg", "source_frames": [contact]}}},
    }


class EffectiveSwingEventsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sid = "session_20261201T000000Z_test"
        self.directory = self.root / "data/analysis_results/control_panel" / self.sid
        self.directory.mkdir(parents=True)
        self.raw = {
            "session": {"session_id": self.sid},
            "events": [event(1, 1, 5, 9, "Forehand"), event(2, 11, 15, 29, "Unknown")],
        }
        self.path = self.directory / "sample_swing_events.json"
        _atomic_json(self.path, self.raw)
        self.paths = {
            "session_dir": self.directory, "events": self.path,
            "annotations": self.directory / "sample_swing_manual_annotations.json",
            "evaluation": self.directory / "sample_swing_evaluation.json",
            "manual_events": self.directory / "sample_swing_manual_events.json",
            "state": self.directory / "sample_swing_manual_review_state.json",
        }
        self.store = SessionStore(self.root, threading.RLock(), lambda: {})
        self.store.list_sessions()
        self.corrected = event(1, 11, 17, 29, "Two-Handed Backhand", elbow=135)
        self.added = event(2, 33, 40, 45, "Forehand", elbow=141)

    def publish(self, *, status="finalized", corrected=None, added=None, excluded=(1,), frames_sha=None):
        derived = []
        annotations = []
        for source_id in excluded:
            row = next(item for item in self.raw["events"] if item["event_id"] == source_id)
            annotations.append({"annotation_id": f"model-{source_id}", "source_event_id": source_id,
                                "valid_hit": False, "actual_stroke_type": row["stroke_type"],
                                "frames": {k: row[f"{k}_frame"] for k in ("start", "contact", "end")}})
        for row, source_id, annotation_id in ((corrected, 2, "model-2"), (added, None, "added-1")):
            if row is not None:
                annotations.append({"annotation_id": annotation_id, "source_event_id": source_id,
                                    "valid_hit": True, "actual_stroke_type": row["stroke_type"],
                                    "frames": {k: row[f"{k}_frame"] for k in ("start", "contact", "end")}})
                derived.append(dict(row, source_event_id=source_id, review_provenance={"annotation_id": annotation_id}))
        annotation_doc = {"timeline_review_complete": status == "finalized", "events": annotations}
        annotation_sha = _sha256_json(annotation_doc)
        for row in derived:
            row["review_provenance"]["annotation_sha256"] = annotation_sha
        state = {"status": status, "annotation_sha256": annotation_sha,
                 "validation": {"metrics_finalizable": status == "finalized"},
                 "source_event_sha256": _sha256_json(self.raw)}
        if frames_sha is not None:
            state["source_frames_sha256"] = frames_sha
        docs = {"state": state, "annotations": annotation_doc, "evaluation": {}}
        if status == "finalized":
            docs["manual_events"] = {"document_type": "manual_coach_events", "session": self.raw["session"],
                                     "summary": {"source_annotation_sha256": annotation_sha}, "events": derived}
        _publish_review(self.paths, docs)
        return state

    def save_coach_review(self):
        return self.store.save_coach_review(player_id="default", stroke_side="forehand", provider="fixture",
                                            model="fixture", review_text="Stored summary", session_ids=[self.sid])

    def test_publish_replaces_cached_history_trajectory_and_profile_and_keeps_raw(self):
        raw = self.store.session_events(self.sid)
        self.assertEqual([1, 2], [row["event_id"] for row in raw["events"]])
        previous = self.save_coach_review()
        self.publish(corrected=self.corrected, added=self.added)
        delivered = self.store.session_events(self.sid)
        self.assertEqual([2, 3], [row["event_id"] for row in delivered["events"]])
        self.assertEqual("manual", delivered["event_revision_source"])
        self.assertEqual(17, delivered["events"][0]["contact_frame"])
        self.assertEqual(135, delivered["events"][0]["analysis_metrics"][0]["value"])
        self.assertIsNone(delivered["events"][1]["source_event_id"])
        self.assertEqual("added-1", delivered["events"][1]["annotation_id"])
        profile = self.store.get_player_global_profile()
        backhand = profile["two_handed_backhand"]["swings"][0]
        self.assertEqual(17, backhand["contact_frame"])
        self.assertEqual(135, backhand["metric_evidence"]["arm_extension"]["value"])
        self.assertEqual(3, profile["forehand"]["swings"][0]["event_id"])
        self.assertEqual(2, self.store.list_sessions()[0]["event_count"])
        history = self.store.history.events(self.sid, "two_handed_backhand")["events"]
        self.assertEqual([2], [row["event_id"] for row in history])
        self.assertEqual(17, history[0]["contact_frame"])
        compare = self.store.compare_player_sessions(stroke_type="Two-Handed Backhand")
        self.assertEqual(135, compare["sessions"][0]["metrics"]["arm_extension"]["median"])
        with self.assertRaises(FileNotFoundError):
            self.store.get_swing_trajectory(self.sid, 1)
        self.assertEqual(17, self.store.get_swing_trajectory(self.sid, 2)["old_contact_frame"])
        revisions = self.store.list_coach_reviews("default")
        self.assertEqual(previous["review_id"], revisions[0]["review_id"])
        self.assertEqual([self.sid], revisions[0]["stale_session_ids"])
        self.assertEqual("Stored summary", revisions[0]["review_text"])
        with self.store.db._connect() as db:
            self.assertEqual([(1, "Forehand", 5), (2, "Unknown", 15)], [tuple(row) for row in db.execute(
                "SELECT event_id, stroke_type, contact_frame FROM swing_events ORDER BY event_id")])
        self.assertEqual(self.raw, json.loads(self.path.read_text()))

    def test_repeat_publish_is_content_stable_and_withdrawal_restores_raw(self):
        marker = self.publish(corrected=self.corrected, added=self.added)
        first = self.store.session_events(self.sid)
        saved = self.save_coach_review()
        second_marker = self.publish(corrected=self.corrected, added=self.added)
        second = self.store.session_events(self.sid)
        self.assertNotEqual(marker["publication_id"], second_marker["publication_id"])
        self.assertEqual(first["event_revision_id"], second["event_revision_id"])
        self.assertEqual(second_marker["publication_id"], second["events"][0]["event_publication_id"])
        self.assertFalse(self.store.get_latest_coach_review("default")["stale"])
        self.publish(status="needs_review", corrected=self.corrected)
        self.assertEqual("raw", self.store.session_events(self.sid)["event_revision_source"])
        current = self.store.get_latest_coach_review("default")
        self.assertEqual(saved["review_id"], current["review_id"])
        self.assertTrue(current["stale"])

    def test_all_exclusions_do_not_reveal_raw_or_unreviewed_duplicate(self):
        duplicate = "other_20261201T010000Z_test"
        for sid in (self.sid, duplicate):
            self.store.db.upsert_session(session_id=sid, display_time=sid, timestamp=17,
                                         events=self.raw["events"], source_name="same.mp4",
                                         source_sha256="same-digest")
        self.publish(excluded=(1, 2))
        self.assertEqual(0, self.store.session_events(self.sid)["total_events"])
        self.assertEqual(0, self.store.list_sessions()[0]["event_count"])
        self.assertEqual([], self.store.history.events(self.sid)["events"])
        self.assertEqual(0, self.store.get_player_global_profile()["total_swings"])
        self.assertEqual(2, self.store.get_player_global_profile(dedup=False)["total_swings"])
        scan = self.store.list_duplicate_sessions()
        self.assertEqual([duplicate], [s["session_id"] for s in scan["groups"][0]["duplicates"]])
        self.assertEqual([], scan["recommended_cleanup_ids"])  # DB-only sibling has no verifiable original.

    def test_wrong_source_or_corrupt_snapshot_falls_back_to_raw(self):
        marker = self.publish(corrected=self.corrected)
        self.assertIsNotNone(load_effective_event_revision(self.path))
        modified = deepcopy(self.raw)
        modified["events"][0]["contact_frame"] += 1
        _atomic_json(self.path, modified)
        self.assertIsNone(load_effective_event_revision(self.path))
        self.assertEqual(6, self.store.session_events(self.sid)["events"][0]["contact_frame"])
        _atomic_json(self.path, self.raw)
        self.assertIsNotNone(load_effective_event_revision(self.path))
        Path(marker["revision_snapshot"]).write_text("invalid JSON")
        self.assertIsNone(load_effective_event_revision(self.path))

    def test_ai_fallback_and_manual_priority(self):
        import sys
        from types import SimpleNamespace

        marker = self.directory / "astra_current.json"
        _atomic_json(marker, {"revision_id": "a" * 32})
        ai = dict(self.raw, events=[dict(self.raw["events"][0], contact_frame=6)], revision_id="a" * 32)
        with patch.dict(sys.modules, {"astra_review": SimpleNamespace(load_effective_ai=lambda *_: ai)}):
            self.assertEqual("ai", self.store.session_events(self.sid)["event_revision_source"])
            self.assertEqual(6, self.store.get_player_global_profile()["forehand"]["swings"][0]["contact_frame"])
            self.publish(corrected=self.corrected)
            self.assertEqual("manual", self.store.session_events(self.sid)["event_revision_source"])
            self.publish(status="needs_review", corrected=self.corrected)
            self.assertEqual("ai", self.store.session_events(self.sid)["event_revision_source"])

    def test_fitter_preserves_published_contact_and_checks_frame_digest(self):
        frames = self.directory / "sample_swing_frames.jsonl"
        pose = {"left_shoulder": [20, 30], "right_shoulder": [40, 30],
                "left_hip": [20, 60], "right_hip": [40, 60],
                "right_elbow": [50, 40], "right_wrist": [54, 50]}
        records = [dict(frame_id=fid, timestamp=fid * .04, pose=pose,
                        ball=[54.0, 50.0] if fid == 20 else [56.0, 54.0])
                   for fid in range(1, 46)]
        frames.write_text("".join(json.dumps(record) + "\n" for record in records))
        source_sha = hashlib.sha256(frames.read_bytes()).hexdigest()
        self.publish(corrected=self.corrected, frames_sha=source_sha)
        result = self.store.get_swing_trajectory(self.sid, 2)
        self.assertTrue(result["available"])
        self.assertEqual("published_review", result["anchor_cue"])
        self.assertEqual(17, result["refined_contact_frame"])
        self.assertEqual(0, result["shift_frames"])
        frames.write_text(frames.read_text() + "\n")
        self.assertEqual("raw", self.store.session_events(self.sid)["event_revision_source"])
        self.assertEqual(15, self.store.get_swing_trajectory(self.sid, 2)["old_contact_frame"])

    def test_metric_trend_uses_its_own_coverage_and_abstains_on_missing_input(self):
        result = _compute_fatigue_split([{}, {"arm_extension": 10}, {"arm_extension": 20},
                                         {"arm_extension": 40}, {}, {"arm_extension": 50}])
        self.assertEqual(30, result["extension_delta_deg"])
        self.assertEqual({"count": 4, "total_swings": 6}, result["metric_coverage"]["arm_extension"])
        self.assertIsNone(result["turn_delta_deg"])
        self.assertFalse(_compute_fatigue_split([{}] * 6)["available"])

    def test_growth_rebuild_preserves_draft_final_and_raw_across_reassignment(self):
        db = self.store.db
        db.create_or_update_player('A', 'one')
        db.create_or_update_player('B', 'two')
        db.assign_session_player(self.sid, 'one')
        self.publish(status='needs_review', corrected=self.corrected)
        row = self.store.growth('one')['sessions'][0]
        self.assertEqual((row['kind'], row['draft'],row['count']), ('raw',1,2))
        self.publish(corrected=self.corrected)
        self.assertEqual(self.store.growth('one')['sessions'][0]['count'],1)
        store = SessionStore(self.root, threading.RLock(), lambda: {})
        history = store.growth('one',self.sid)['versions']
        self.assertCountEqual([v['kind'] for v in history],['raw','draft','manual'])
        active, = [v for v in history if v['active']]
        self.assertEqual(active['swings'][0]['frames'],[11,17,29])
        self.assertIsNone(active['swings'][0]['signed'])
        db.assign_session_player(self.sid,'two')
        self.assertEqual(store.growth('one')['sessions'],[])
        with self.assertRaises(ValueError):
            store.growth('one', self.sid)
        self.assertEqual(len(store.growth('two', self.sid)['versions']),3)
        self.assertEqual(store.ledger.timeline('two',[])['sessions'],[])
        with self.assertRaises(ValueError):
            store.growth('default')

    def test_growth_same_content_merges_only_for_same_owner(self):
        db=self.store.db
        db.create_or_update_player('A','a')
        db.assign_session_player(self.sid,'a')
        other=self.directory.parent/'copy'
        other.mkdir()
        _atomic_json(other/self.path.name,dict(self.raw,session=dict(session_id='copy')))
        self.store.list_sessions()
        db.assign_session_player('copy','a')
        with db._connect() as conn:
            conn.execute('UPDATE sessions SET source_sha256=?',('a'*64,))
        self.publish(corrected=self.corrected)
        timeline=self.store.growth('a')
        self.assertEqual((timeline['analyses'],len(timeline['sessions'])),(2,1))
        self.assertEqual(timeline['sessions'][0]['session_id'],self.sid)
        self.assertEqual(timeline['sessions'][0]['count'],1)
        self.assertEqual(len(timeline['sessions'][0]['runs']),2)
