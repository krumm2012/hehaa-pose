import json
from hashlib import sha256
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import cv2
import numpy as np

from http.server import ThreadingHTTPServer
from local_control_panel import LocalPipelineController, create_handler


class PlayerHistoryWorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        config = self.root / "config.yaml"
        config.write_text("realtime_swing: {}\n", encoding="utf-8")
        roi = self.root / "roi.yaml"
        roi.write_text(
            "streams:\n  - stream_id: local\n    stream_source: rtsp://localhost/demo\n",
            encoding="utf-8",
        )
        self.controller = LocalPipelineController(
            workspace=self.root, config_path=config, roi_config_path=roi,
            frontend_path=self.root / "index.html",
        )
        self.player = self.controller.create_or_update_player({"display_name": "张同学"})["player_id"]
        self.other = self.controller.create_or_update_player({"display_name": "张同学"})["player_id"]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(self.controller))
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def session(self, session_id, stroke):
        place = self.root / "data" / "analysis_results" / "control_panel" / session_id
        place.mkdir(parents=True)
        (place / "clip.mp4").write_bytes(b"fixture video")
        cv2.imwrite(str(place / "snapshot.jpg"), np.full((160, 240, 3), 90, np.uint8))
        (place / "test_swing_report.html").write_text("<h1>训练报告</h1>", encoding="utf-8")
        (place / "test_swing_events.json").write_text(json.dumps({
            "session": {"session_id": session_id},
            "events": [{
                "event_id": 7, "stroke_type": stroke, "is_shadow_swing": False,
                "start_frame": 10, "contact_frame": 21, "end_frame": 32,
                "extended_biomechanics": {"racket_head_speed": {"max_px_s": 920.0}},
                "analysis_metrics": [
                    {"key": "racket_max_speed", "label": "拍框峰值速度", "unit": "px/s", "value": 920.0}
                ],
                "clip_path": "clip.mp4", "impact_freeze_path": "snapshot.jpg",
            }],
        }), encoding="utf-8")
        return place

    def request(self, path, params=None, body=None, token=True):
        url = f"http://127.0.0.1:{self.server.server_port}" + path
        if params:
            url += "?" + urlencode(params)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Control-Token"] = self.controller.token
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url, data=data, headers=headers), timeout=5) as response:
            return json.load(response)

    def history(self, **params):
        return self.request("/api/players/training-history", {"player_id": self.player, **params})

    def managed_session(self, sid, *, empty=False):
        place = self.session(sid, 'Forehand')
        source = self.root.resolve() / "data/control_uploads" / ("1" * 32 + ".mp4")
        source.parent.mkdir(exist_ok=True)
        if not source.exists():
            source.write_bytes(b"original video")
        events = place / 'test_swing_events.json'
        doc = json.loads(events.read_text())
        doc['session']['source'] = str(source)
        if empty:
            doc['events'] = []
        events.write_text(json.dumps(doc))
        (place/'test_evidence_manifest.json').write_text(json.dumps({
            'session':doc['session'], 'capture':{'source':str(source)},
            'artifacts':[dict(role='source_video', path=os.path.relpath(source,place.resolve()),
                              sha256=sha256(source.read_bytes()).hexdigest())]}))
        with patch("control_panel.recording_time.probe_file", return_value=None):
            self.controller.list_sessions()
        self.controller.assign_session_player({'session_id':sid,'player_id':self.player})
        return place,source,dict(session_id=sid, expected_player_id=self.player)

    preview_route = '/api/players/training-history/purge-preview'
    remove_route = '/api/players/training-history/purge-session'

    def test_session_purge_zero_shots_keeps_upload_and_does_not_reindex(self):
        place, source, body = self.managed_session('sample_one', empty=True)
        self.controller._artifacts.update(session_id='sample_one')
        self.controller.review_center.progress.update('sample_one', None, 'failed', 'review')
        plan = self.request(self.preview_route, body=body)
        self.assertTrue(plan['source_allowed'], plan)
        self.assertEqual(plan['event_count'], 0)
        self.assertTrue(place.exists())
        confirmed = dict(body, confirmation='彻底删除',revision=plan['revision'])
        for invalid,auth in [(confirmed,False), (body,True), (dict(confirmed, confirmation=''),True),
                             (dict(confirmed, remove_source='true'),True), (dict(confirmed,session_id='../sample_one'),True)]:
            with self.assertRaises(HTTPError):
                self.request(self.remove_route,body=invalid,token=auth)
            self.assertTrue(place.exists() and source.exists())
        result = self.request(self.remove_route,body=confirmed)
        self.assertFalse(result['source_deleted'])
        self.assertFalse(place.exists())
        self.assertTrue(source.exists())
        self.assertFalse(self.controller._artifacts)
        self.controller.list_sessions()
        self.request('/api/players/training-history/reindex',body={})
        self.assertEqual(self.history()['total'],0)
        with self.controller._session_store.db._connect() as conn:
            for table in ('sessions','training_heads','training_versions','astra_jobs'):
                self.assertEqual(conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0],0)
        with self.assertRaises(HTTPError):
            self.request(self.remove_route,body=confirmed)

    def test_session_purge_can_remove_exclusive_verified_upload(self):
        place,source,body = self.managed_session('sample_raw')
        plan = self.request(self.preview_route,body=body)
        result = self.request(self.remove_route,body=dict(body,confirmation='彻底删除',
                             revision=plan['revision'],remove_source=True))
        self.assertTrue(result['source_deleted'])
        self.assertFalse(place.exists() or source.exists())
        with self.controller._session_store.db._connect() as conn:
            for table in ('swing_metrics','swing_events','training_swings'):
                self.assertEqual(conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0],0)
            self.assertFalse(conn.execute('PRAGMA foreign_key_check').fetchall())

    def test_session_purge_blocks_shared_upload_and_changed_files(self):
        place,source,body = self.managed_session('sample_first')
        plan = self.request(self.preview_route,body=body)
        remove = dict(body,confirmation='彻底删除', revision=plan['revision'],remove_source=True)
        (place/'clip.mp4').write_bytes(b'changed')
        with self.assertRaises(HTTPError):
            self.request(self.remove_route,body=remove)
        other,_,_ = self.managed_session('sample_second')
        shared = self.request(self.preview_route,body=body)
        self.assertFalse(shared['source_allowed'])
        remove.update(revision=shared['revision'])
        with self.assertRaises(HTTPError):
            self.request(self.remove_route,body=remove)
        self.assertTrue(place.exists() and source.exists())
        self.request(self.remove_route,body=dict(remove,remove_source=False))
        self.assertTrue(source.exists() and other.exists())
        self.assertEqual(self.history()['total'],1)

    def test_session_purge_protects_active_reassigned_and_linked_records(self):
        place,source,body = self.managed_session('sample_links')
        sid = body['session_id']
        self.controller.review_center.jobs[sid] = dict(status='running')
        with self.assertRaises(HTTPError):
            self.request(self.preview_route,body=body)
        self.controller.review_center.jobs.clear()
        link = place/'unsafe'
        link.symlink_to(source)
        with self.assertRaises(HTTPError):
            self.request(self.preview_route,body=body)
        link.unlink()
        plan = self.request(self.preview_route,body=body)
        self.controller.assign_session_player(dict(session_id=sid,player_id=self.other))
        with self.assertRaises(HTTPError):
            self.request(self.remove_route,body=dict(body,revision=plan['revision'],confirmation='彻底删除'))
        with self.controller._session_store.db._connect() as conn:
            conn.execute('INSERT INTO player_history_avatars(player_id,session_id) VALUES (?,?)',(self.other,sid))
        with self.assertRaises(HTTPError):
            self.request(self.preview_route,body=dict(body,expected_player_id=self.other))
        self.assertTrue(place.exists() and source.exists())

    def test_session_purge_reports_review_versions_without_removing_them(self):
        place, source, body = self.managed_session('sample_review')
        with self.controller._session_store.db._connect() as conn:
            conn.executemany(
                "INSERT INTO training_versions(session_id, version_id, kind, recorded_at, source_digest, metadata) "
                "VALUES (?,?,?,0,'test','{}')",
                [(body['session_id'], f'review-{i}', kind) for i, kind in enumerate(('draft', 'manual', 'manual'))])
        with self.assertRaises(HTTPError) as raised:
            self.request(self.preview_route, body=body)
        self.assertIn('1 个复核草稿、2 个人工复核版本', json.load(raised.exception)['error'])
        self.assertTrue(place.exists() and source.exists())

    def test_session_purge_rechecks_original_digest_before_commit(self):
        place, source, body = self.managed_session('sample_changed')
        source.write_bytes(b'replaced upload')
        plan = self.request(self.preview_route, body=body)
        with self.assertRaises(HTTPError):
            self.request(self.remove_route, body=dict(body, revision=plan['revision'],
                         confirmation='彻底删除', remove_source=True))
        self.assertEqual(source.read_bytes(), b'replaced upload')
        self.assertTrue((place / 'test_swing_events.json').is_file())
        self.assertEqual(self.history()['total'], 1)

    def test_session_purge_rollback_restores_directory_and_source(self):
        from control_panel.session_purge import purge_session
        place,source,body = self.managed_session('sample_rollback')
        plan = self.request(self.preview_route,body=body)
        with self.controller._session_store.db._connect() as conn:
            conn.execute("CREATE TRIGGER reject_purge BEFORE DELETE ON sessions BEGIN SELECT RAISE(ABORT,'test'); END")
        with self.assertRaisesRegex(ValueError, '已恢复'):
            purge_session(self.controller,dict(body,revision=plan['revision'],confirmation='彻底删除',remove_source=True),preview=False)
        self.assertTrue((place/'clip.mp4').is_file())
        self.assertEqual(source.read_bytes(),b'original video')
        self.assertEqual(self.history()['total'],1)

    def test_missing_record_moves_to_deleted_and_can_be_restored(self):
        missing = "demo_20261128T090000Z_missing"
        available = "demo_20261128T100000Z_available"
        self.controller.assign_session_player({"session_id": missing, "player_id": "default"})
        self.session(available, "Forehand")
        self.controller.list_sessions()
        remove = "/api/players/training-history/delete"
        restore = "/api/players/training-history/restore"
        body = {"session_id": missing}

        with self.assertRaises(HTTPError) as blocked:
            self.request(remove, body=body, token=False)
        self.assertEqual(blocked.exception.code, 403)
        with self.assertRaises(HTTPError) as blocked:
            self.request(remove, body={"session_id": available})
        self.assertEqual(blocked.exception.code, 400)

        with patch.object(self.controller, "_artifacts", {"session_id": missing}), patch.object(
            self.controller, "_process", SimpleNamespace(poll=lambda: None)
        ):
            with self.assertRaises(HTTPError) as blocked:
                self.request(remove, body=body)
        self.assertEqual(blocked.exception.code, 400)

        self.request(remove, body=body)
        self.request(remove, body=body)
        self.assertEqual([row["session_id"] for row in self.history(scope="unassigned")["entries"]], [available])
        self.assertEqual(self.history(scope="project")["total"], 1)
        self.assertEqual([row["session_id"] for row in self.history(scope="deleted")["entries"]], [missing])
        self.assertIn(missing, self.controller._session_store.db.get_session_player_map())

        self.request(restore, body=body)
        self.assertEqual(self.history(scope="deleted")["total"], 0)
        self.assertEqual(self.history(scope="project")["total"], 2)

        self.request(remove, body=body)
        self.session(missing, "Forehand")
        self.assertEqual(self.history(scope="deleted")["total"], 0)
        self.assertEqual(self.history(scope="project")["total"], 2)

    def test_archived_session_can_be_restored_and_assigned(self):
        endpoint = "/api/players/training-history"
        sid = "demo_20261128T090000Z_archived"
        active_dir = self.session(sid, "Forehand")
        archive = active_dir.parent.with_name("control_panel_duplicates_archive") / sid
        archive.parent.mkdir()
        active_dir.rename(archive)
        self.assertEqual(self.history(scope="archived")["entries"][0]["session_id"], sid)
        self.assertEqual(self.history(scope="unassigned")["total"], 0)
        body = {"session_id": sid}
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/restore-archive", body=body, token=False)
        self.assertEqual(blocked.exception.code, 403)
        active_dir.mkdir()
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/restore-archive", body=body)
        self.assertEqual(blocked.exception.code, 400)
        self.assertTrue((archive / "test_swing_events.json").is_file())
        active_dir.rmdir()
        with patch.object(self.controller.training_history.catalogue, "_index_snapshot", return_value="errors"):
            with self.assertRaises(HTTPError):
                self.request(endpoint + "/restore-archive", body=body)
        self.assertTrue(archive.is_dir())
        self.assertFalse(active_dir.exists())

        for _ in range(2):
            self.request(endpoint + "/restore-archive", body=body)
        self.assertEqual(self.history(scope="archived")["total"], 0)
        restored = self.history(scope="unassigned")["entries"][0]
        self.assertTrue(restored["registered"])
        self.assertTrue(restored["links"]["report"].endswith("/test_swing_report.html"))
        self.assertTrue((active_dir / "clip.mp4").is_file())
        self.assertFalse(archive.exists())
        self.request(endpoint + "/assign", body={**body, "player_id": self.player})
        profile = self.request("/api/players/global-profile", {"player_id": self.player})
        self.assertEqual(profile["forehand"]["total_swings"], 1)
        self.assertEqual(self.history()["total"], 1)

    def test_pending_session_without_visual_evidence_can_be_removed_and_restored(self):
        endpoint = "/api/players/training-history"
        incomplete = "demo_20261128T090000Z_incomplete"
        complete = "demo_20261128T091000Z_complete"
        directory = self.session(incomplete, "Forehand")
        for filename in ("snapshot.jpg", "clip.mp4"):
            (directory / filename).unlink()
        self.session(complete, "Forehand")
        self.controller.list_sessions()
        pending = {row["session_id"]: row for row in self.history(scope="unassigned")["entries"]}
        self.assertTrue(pending[incomplete]["deletable"])
        self.assertFalse(pending[complete]["deletable"])
        body = {"session_id": incomplete, "snapshot_version": pending[incomplete]["deletion_snapshot"]}
        before = self.request("/api/players/training-history/events", {"session_id": incomplete})
        self.assertTrue(before["events"][0]["metrics"])
        self.request(endpoint + "/delete", body=body)
        self.request(endpoint + "/reindex", body={})
        self.assertEqual(self.history(scope="unassigned")["total"], 1)
        self.assertEqual(self.history(scope="project")["total"], 1)
        self.assertEqual([row["session_id"] for row in self.request("/api/sessions")], [complete])
        duplicates = self.request("/api/sessions/duplicates", {"player_id": "default"})
        self.assertEqual(duplicates["kept_session_ids"], [complete])
        comparison = self.request("/api/players/compare", {"player_id": "default", "stroke_type": "Forehand"})
        self.assertEqual([row["session_id"] for row in comparison["sessions"]], [complete])
        profile = self.request("/api/players/global-profile", {"player_id": "default"})
        self.assertEqual(profile["forehand"]["total_swings"], 1)
        players = self.request("/api/players")["players"]
        self.assertEqual(next(p for p in players if p["player_id"] == "default")["session_count"], 1)

        trashed = self.history(scope="deleted")["entries"][0]
        self.assertEqual(trashed["session_id"], incomplete)
        self.assertFalse(trashed["purgeable"])
        self.assertTrue((directory / "test_swing_events.json").is_file())
        self.assertTrue((directory / "test_swing_report.html").is_file())
        self.assertEqual(self.request(endpoint + "/events", {"session_id": incomplete}), before)
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/purge", body={"session_id": incomplete})
        self.assertEqual(blocked.exception.code, 400)

        self.request(endpoint + "/restore", body={"session_id": incomplete})
        self.assertEqual(self.history(scope="unassigned")["total"], 2)
        profile = self.request("/api/players/global-profile", {"player_id": "default"})
        self.assertEqual(profile["forehand"]["total_swings"], 2)
        self.controller.assign_session_player({"session_id": incomplete, "player_id": self.player})
        assigned = self.history()["entries"][0]
        self.assertFalse(assigned["deletable"])

    def test_report_only_zero_swing_records_can_be_deleted_and_restored(self):
        endpoint = "/api/players/training-history"
        root = self.root / "data/analysis_results"
        explicit_id = "demo_20261128T090000Z_zero"
        legacy_path = root / "live_session_swing_events.json"
        legacy_id = "legacy_" + sha256(legacy_path.relative_to(self.root).as_posix().encode()).hexdigest()[:24]
        explicit_path = root / "control_panel" / explicit_id / "demo_swing_events.json"
        explicit_path.parent.mkdir(parents=True)
        for sid, path, document in (
            (explicit_id, explicit_path, {"session": {"session_id": explicit_id}, "events": []}),
            (legacy_id, legacy_path, {"events": []}),
        ):
            with self.subTest(session_id=sid):
                path.write_text(json.dumps(document))
                report = path.with_name(path.name.replace("_events.json", "_report.html"))
                report.write_text("<h1>Empty session report</h1>")
                self.request(endpoint + "/reindex", body={})
                project = {row["session_id"]: row for row in self.history(scope="project")["entries"]}
                self.assertTrue(project[sid].get("deletable"))
                self.assertEqual(project[sid]["file_status"], "available")
                self.assertIn("report", project[sid]["links"])
                body = {"session_id": sid, "snapshot_version": project[sid]["deletion_snapshot"]}
                self.request(endpoint + "/delete", body=body)
                self.request(endpoint + "/reindex", body={})
                self.assertNotIn(sid, {row["session_id"] for row in self.history(scope="project")["entries"]})
                deleted = {row["session_id"]: row for row in self.history(scope="deleted")["entries"]}
                self.assertFalse(deleted[sid]["purgeable"])
                self.assertEqual(deleted[sid]["links"]["report"], project[sid]["links"]["report"])
                with self.assertRaises(HTTPError) as blocked:
                    self.request(endpoint + "/purge", body={"session_id": sid})
                self.assertEqual(blocked.exception.code, 400)
                self.assertTrue(path.is_file() and report.is_file())
                self.request(endpoint + "/restore", body={"session_id": sid})
                self.assertIn(sid, {row["session_id"] for row in self.history(scope="project")["entries"]})

        legacy = next(row for row in self.history(scope="project")["entries"] if row["session_id"] == legacy_id)
        body = {"session_id": legacy_id, "snapshot_version": legacy["deletion_snapshot"]}
        self.request(endpoint + "/delete", body=body)
        replacement = legacy_path.with_suffix(".tmp")
        replacement.write_text(json.dumps({"events": []}))
        replacement.replace(legacy_path)
        self.assertIn(legacy_id, {row["session_id"] for row in self.history(scope="project")["entries"]})
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/delete", body=body)
        self.assertEqual(blocked.exception.code, 400)

    def test_permanent_removal_requires_trash_and_a_current_batch(self):
        endpoint = "/api/players/training-history"
        single = "demo_20261128T090000Z_single"
        batch = "demo_20261128T090100Z_batch"
        active = "demo_20261128T090200Z_active"
        for sid in (single, batch, active):
            self.controller.assign_session_player({"session_id": sid, "player_id": self.player})

        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/purge", body={"session_id": single})
        self.assertEqual(blocked.exception.code, 400)
        for sid in (single, batch):
            self.request(endpoint + "/delete", body={"session_id": sid})
        first_page = self.history(scope="deleted", limit=1)
        self.assertEqual(len(first_page["entries"]), 1)
        self.assertEqual(first_page["purge"]["count"], 2)
        self.assertTrue(first_page["entries"][0]["purgeable"])
        revision = {"revision": first_page["purge"]["revision"]}
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/purge", body=revision, token=False)
        self.assertEqual(blocked.exception.code, 403)

        self.request(endpoint + "/delete", body={"session_id": active})
        with patch.object(self.controller, "_preparation", SimpleNamespace(artifacts={"session_id": active})):
            with self.assertRaises(HTTPError) as blocked:
                self.request(endpoint + "/purge", body={"session_id": active})
            self.assertEqual(blocked.exception.code, 400)
        self.assertEqual(self.request(endpoint + "/purge", body={"session_id": single}), {"deleted_count": 1})
        self.assertEqual(self.history(scope="deleted")["purge"]["count"], 2)
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/purge", body=revision)
        self.assertEqual(blocked.exception.code, 400)
        self.assertEqual(self.history(scope="deleted")["total"], 2)

        latest = self.history(scope="deleted")["purge"]["revision"]
        self.assertEqual(self.request(endpoint + "/purge", body={"revision": latest}), {"deleted_count": 2})
        self.request(endpoint + "/restore", body={"session_id": single})
        self.request(endpoint + "/reindex", body={})
        self.assertEqual(self.history(scope="deleted")["total"], 0)
        self.assertEqual(self.history(scope="project")["total"], 0)
        self.assertEqual(self.controller._session_store.db.get_session_player_map(), {})

    def test_permanent_removal_preserves_referenced_and_reappearing_records(self):
        endpoint = "/api/players/training-history"
        protected = ("events", "metrics", "avatar", "report", "report_ref", "partial", "source", "reappeared")
        sessions = {kind: f"demo_20261128T100000Z_{kind}" for kind in (*protected, "empty")}
        events_dir = self.session(sessions["events"], "Forehand")
        self.controller.list_sessions()
        shutil.rmtree(events_dir)
        for sid in sessions.values():
            self.controller.assign_session_player({"session_id": sid, "player_id": self.player})
            self.request(endpoint + "/delete", body={"session_id": sid})

        db = self.controller._session_store.db
        source = self.root / "source.mp4"
        source.write_bytes(b"source video")
        with db._connect() as conn:
            conn.execute("INSERT INTO swing_metrics (session_id, event_id, metric_key) VALUES (?, 1, 'metric')",
                         (sessions["metrics"],))
            conn.execute("INSERT INTO player_history_avatars VALUES (?, ?)", (self.player, sessions["avatar"]))
            conn.execute("UPDATE sessions SET source_path = ? WHERE session_id = ?", (str(source), sessions["source"]))
        db.save_coach_review(
            self.player, "forehand", "local", "fixture", "关联报告",
            session_ids=[sessions["report"]],
            evidence_packet={"swing_refs": [{"session_id": sessions["report_ref"], "event_id": 1}]},
        )
        partial = events_dir.parent / sessions["partial"]
        partial.mkdir()
        (partial / "report.html").write_text("<h1>partial report</h1>")

        trash = self.history(scope="deleted")
        self.assertEqual({row["session_id"] for row in trash["entries"] if row["purgeable"]},
                         {sessions["empty"], sessions["reappeared"]})
        self.session(sessions["reappeared"], "Forehand")
        with self.assertRaises(HTTPError) as blocked:
            self.request(endpoint + "/purge", body={"revision": trash["purge"]["revision"]})
        self.assertEqual(blocked.exception.code, 400)
        trash = self.history(scope="deleted")
        self.assertEqual(trash["purge"]["count"], 1)
        self.assertEqual(self.request(endpoint + "/purge", body={"revision": trash["purge"]["revision"]}),
                         {"deleted_count": 1})
        self.assertEqual(set(db.get_session_player_map()), {sessions[kind] for kind in protected})
        self.assertTrue((partial / "report.html").is_file())
        self.assertTrue(source.is_file())
        self.assertEqual(len(db.list_coach_reviews(self.player)), 1)
        self.assertEqual(self.history(scope="project")["entries"][0]["session_id"], sessions["reappeared"])

    def test_legacy_avatar_upgrades_once_and_stops_serving_after_reassignment(self):
        first, second = "demo_original", "demo_verified"
        folder = self.session(first, "Forehand")
        self.session(second, "Forehand")
        self.controller.list_sessions()
        for sid in (first, second):
            self.controller.assign_session_player(dict(session_id=sid, player_id=self.player))
        workflow = self.controller.training_history
        with workflow.db._connect() as conn:
            conn.execute("INSERT INTO player_history_avatars VALUES (?,?)", (self.player, first))
        path = "/api/players/training-history/avatar"
        body = dict(session_id=second, player_id=self.player, only_missing=True)
        photo = self.request(path, body=body)
        self.assertEqual(photo["session_id"], first)
        (folder / "snapshot.jpg").unlink()
        with patch("control_panel.avatar.avatar_jpeg", side_effect=AssertionError("unexpected overwrite")):
            self.assertEqual(self.request(path, body=body), photo)
        self.assertEqual(self.history()["player"]["avatar"], photo)
        self.assertEqual(self.request("/api/players/growth", {"player_id":self.player})["avatar"], photo)
        self.assertTrue(all(row["avatar"] == photo for row in self.request("/api/sessions")))
        url = f"http://127.0.0.1:{self.server.server_port}" + photo["url"]
        with urlopen(url, timeout=3) as result:
            self.assertIn("no-store", result.headers["Cache-Control"])
            self.assertEqual(result.headers["Content-Type"], "image/jpeg")
            raw = result.read()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(max(image.shape), 192)
        with workflow.db._connect() as conn:
            self.assertEqual(conn.execute("SELECT jpeg FROM player_avatar_images").fetchone()[0], raw)
        with self.assertRaises(HTTPError) as forbidden:
            urlopen(Request(url, headers={"Sec-Fetch-Site":"cross-site"}), timeout=3)
        self.assertEqual(forbidden.exception.code, 403)
        self.controller.assign_session_player(dict(session_id=first, player_id=self.other))
        self.assertIsNone(self.history()["player"]["avatar"])
        with self.assertRaises(HTTPError) as missing:
            urlopen(url, timeout=3)
        self.assertEqual(missing.exception.code, 404)
        with workflow.db._connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM player_avatar_images").fetchone()[0], 0)

    def test_changing_owner_while_extracting_cannot_save_the_wrong_portrait(self):
        self.session("example", "Forehand")
        self.controller.list_sessions()
        body = dict(player_id=self.player, session_id="example")
        self.controller.assign_session_player(body)

        def change_owner(*args):
            self.controller.assign_session_player(dict(body, player_id=self.other))
            return b"stale"

        with patch("control_panel.avatar.avatar_jpeg", side_effect=change_owner):
            with self.assertRaisesRegex(ValueError, "归属已变化"):
                self.controller.training_history.set_avatar(body)
        self.assertEqual(self.controller.training_history.avatars(), {})

    def test_pending_association_and_avatar_keep_identity_and_metrics(self):
        anchor = "demo_20261128T100000Z_anchor"
        nearby = "demo_20261128T101000Z_candidate"
        self.session(anchor, "Forehand")
        nearby_path = self.session(nearby, "Two-Handed Backhand") / "test_swing_events.json"
        snapshot = json.loads(nearby_path.read_text(encoding="utf-8"))
        shadow = dict(snapshot["events"][0], event_id=8, is_shadow_swing=True)
        snapshot["events"].append(shadow)
        nearby_path.write_text(json.dumps(snapshot), encoding="utf-8")
        self.controller.list_sessions()
        self.controller.assign_session_player({"session_id": anchor, "player_id": self.player})
        self.assertNotEqual(self.player, self.other)
        pending = self.history(scope="unassigned")
        self.assertEqual(len(pending["entries"]), 1)
        self.assertEqual(pending["entries"][0]["near_seconds"], 600)
        self.assertEqual(pending["entries"][0]["player_id"], "default")
        body = {"session_id": nearby, "player_id": self.player}
        with self.assertRaises(HTTPError) as blocked:
            self.request("/api/players/training-history/assign", body=body, token=False)
        self.assertEqual(blocked.exception.code, 403)
        with self.assertRaises(HTTPError):
            self.request("/api/players/training-history/avatar", body=body)
        self.request("/api/players/training-history/assign", body=body)
        avatar = self.request("/api/players/training-history/avatar", body=body)
        self.assertTrue(avatar["url"].startswith("/api/players/avatar?"))
        self.assertEqual(avatar["session_id"], nearby)
        with self.assertRaises(HTTPError):
            self.request("/api/players/training-history/assign",
                         body={"session_id": nearby, "player_id": self.other})
        self.assertEqual(self.history()["player"]["avatar"], avatar)
        self.assertEqual(self.history(scope="unassigned")["total"], 0)
        project = self.history(scope="project", limit=1)
        self.assertEqual(project["total"], 2)
        self.assertEqual(project["entries"][0]["session_id"], nearby)
        self.assertTrue(project["entries"][0]["links"]["report"].endswith("test_swing_report.html"))
        self.assertEqual(self.history(scope="project", limit=1, offset=1)["entries"][0]["session_id"], anchor)
        hit = self.request("/api/players/training-history/events",
                           {"session_id": nearby, "stroke_type": "two_handed_backhand"})["events"]
        self.assertEqual([(event["event_id"], event["contact_frame"]) for event in hit], [(7, 21)])
        self.assertTrue(hit[0]["clip_url"].endswith("clip.mp4"))
        self.assertTrue(any(m["unit"] == "px/s" and m["value_num"] == 920 for m in hit[0]["metrics"]))
        opposite = self.request("/api/players/training-history/events",
                                {"session_id": nearby, "stroke_type": "single_handed_backhand"})
        self.assertEqual(opposite["events"], [])

    def test_reassign_to_a_new_player_requires_the_current_owner(self):
        sid = "demo_20261128T100000Z_reassign"
        self.session(sid, "Forehand")
        self.controller.list_sessions()
        self.controller.assign_session_player({"session_id": sid, "player_id": self.player})
        new_player = self.request("/api/players", body={"display_name": "张同学"})
        self.assertNotIn(new_player["player_id"], {self.player, self.other})
        endpoint = "/api/players/training-history/assign"
        body = {"session_id": sid, "player_id": new_player["player_id"], "expected_player_id": self.player}
        self.assertEqual(self.request(endpoint, body=body)["player_id"], new_player["player_id"])
        self.assertEqual(self.history()["total"], 0)

        new_history = self.request("/api/players/training-history", {"player_id": new_player["player_id"]})
        self.assertEqual([row["session_id"] for row in new_history["entries"]], [sid])
        profile = self.request("/api/players/global-profile", {"player_id": new_player["player_id"]})
        self.assertEqual(profile["forehand"]["total_swings"], 1)
        refs = self.request("/api/players/training-history/events", {"session_id": sid})["events"]
        self.assertTrue(refs[0]["metrics"])
        with self.assertRaises(HTTPError) as stale:
            self.request(endpoint, body={**body, "player_id": self.other})
        self.assertEqual(stale.exception.code, 400)
        self.assertEqual(self.request(endpoint, body=body)["player_id"], new_player["player_id"])

    def test_profile_and_history_reject_media_from_a_different_session(self):
        requested = "demo_20261128T100000Z_requested"
        different = "demo_20261128T101000Z_different"
        source = self.session(requested, "Forehand") / "test_swing_events.json"
        self.session(different, "Forehand")
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        snapshot["events"][0].update(
            clip_path=f"../{different}/clip.mp4",
            clip_url=f"/artifacts/data/analysis_results/control_panel/{different}/clip.mp4",
        )
        source.write_text(json.dumps(snapshot), encoding="utf-8")
        self.controller.list_sessions()
        self.controller.assign_session_player({"session_id": requested, "player_id": self.player})
        profile = self.request("/api/players/global-profile", {"player_id": self.player})
        self.assertFalse(profile["forehand"]["swings"][0]["clip_url"])
        events = self.request("/api/players/training-history/events", {"session_id": requested})
        self.assertIsNone(events["events"][0]["clip_url"])

    def test_coach_review_persists_exact_local_evidence_after_provider_call(self):
        from metric_contracts import metric_contract

        sid = "demo_20261128T100000Z_report"
        snapshot_path = self.session(sid, "Two-Handed Backhand") / "test_swing_events.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        swing = snapshot["events"][0]
        arm = {
            "value": 148.4, "unit": "deg_2d", "observability": "contact_window_2d",
            "coach_eligible": True, "source_frames": [20, 21], "sample_count": 2,
            "window_evidence": {
                "basis": "media_pts", "source_time_qualified": True,
                "source_frame_ids": [20, 21], "requested_window": {"anchor_frame_id": 21},
            },
        }
        arm["contract"] = metric_contract("arm_extension", arm)
        swing.update(contact_status="confirmed", biomechanics={"metrics": {"arm_extension": arm}})
        snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
        self.controller.list_sessions()
        self.controller.assign_session_player({"session_id": sid, "player_id": self.player})
        selection = {"metric_id": "arm_extension", "reference_labels": ["S0001"], "next_step": "review_frames"}
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-key"}), patch(
            "deepseek_realtime_coach.UrllibDeepSeekTransport.complete",
            return_value={"model": "test-coach", "choices": [{"message": {"content": json.dumps(selection)}}]},
        ) as provider:
            generated = self.request("/api/players/global-review", body={
                "player_id": self.player, "stroke_side": "two_handed_backhand", "provider": "deepseek"
            })
            request = provider.call_args.kwargs["payload"]
            prompt = request["messages"][1]["content"]
            self.assertNotIn("/artifacts/", prompt)
            self.assertNotIn(sid, prompt)
            evidence = json.loads(prompt)
            self.assertEqual(evidence["metrics"]["arm_extension"]["reference_labels"], ["S0001"])
            self.assertEqual(evidence["per_swing_sequence"][0]["metrics"]["arm_extension"]["source_frames"], [20, 21])
        self.assertEqual(generated["swing_refs"][0]["event_id"], 7)
        self.assertEqual(generated["swing_refs"][0]["reference_label"], "S0001")
        self.assertTrue(generated["swing_refs"][0]["clip_url"].endswith("clip.mp4"))
        reviews = self.request("/api/players/coach-reviews",
                               {"player_id": self.player, "stroke_side": "two_handed_backhand"})
        self.assertEqual(reviews[0]["swing_refs"], generated["swing_refs"])
        self.assertEqual(reviews[0]["model"], "test-coach")
        self.assertIn("S0001 148.4", reviews[0]["review_text"])
        mixed = self.request("/api/players/coach-reviews",
                             {"player_id": self.player, "stroke_side": "backhand"})
        self.assertEqual(mixed, [])


if __name__ == "__main__":
    unittest.main()
