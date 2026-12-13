"""Regression scenarios use private temporary clips, profiles and a fresh database."""
import io
import json
import sqlite3
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import cv2
import numpy as np
import yaml

import test_local_control_panel
from control_panel.settings import load_stream_profiles
from local_control_panel import create_handler


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.panel = test_local_control_panel.LocalControlPanelTests().make_controller(self.root)
        self.store = self.panel._session_store
        self.uploads = self.root / 'data/control_uploads'
        self.uploads.mkdir(exist_ok=True)
        (self.root/'mirror_calibration.html').touch()
        doc = yaml.safe_load(self.panel.roi_config_path.read_text())
        doc['streams'].append(dict(doc['streams'][0],stream_id='court02-main',stream_label='Court 02',default=False))
        self.panel.roi_config_path.write_text(yaml.safe_dump(doc))
        self.panel.streams = load_stream_profiles(self.panel.roi_config_path)
        self.panel.create_or_update_player(dict(player_id='p',display_name='test'))
        self.panel.create_or_update_player(dict(player_id='q',display_name='other'))
        self.a = self.video(45)
        self.b = self.video(205)
        self.geometry = dict(stream_id='court01-main', polygon=[[.1,.1],[.8,.1],[.8,.7],[.1,.7]],
                             mask_polygon=[[.2,.2],[.4,.2],[.4,.5],[.2,.5]])

    def video(self, brightness):
        path = self.root/'fixture.avi'
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(320,180))
        for _ in range(4):
            writer.write(np.full((180,320,3),brightness,np.uint8))
        writer.release()
        uploaded = self.panel.upload_video(io.BytesIO(path.read_bytes()),path.stat().st_size,'.avi')
        return dict(stream_id='local_video',mapped_stream_id='court01-main',video_id=uploaded['video_id'])

    def session(self, sid, video, status='completed', count=1, owner='p'):
        folder = self.store._resolve_session_dir(sid)
        folder.mkdir(parents=True)
        src = self.uploads/video['video_id']
        events = [dict(event_id=i+1,start_frame=i*20+1,contact_frame=i*20+6,end_frame=i*20+10,
                       stroke_type='Forehand') for i in range(count)]
        (folder/'test_swing_events.json').write_text(json.dumps(dict(events=events,session=dict(session_id=sid))))
        mf = folder/'test_evidence_manifest.json'
        mf.write_text(json.dumps(dict(status=status,capture=dict(source=str(src)))))
        self.store.list_sessions()
        self.store.assign_session_player(dict(session_id=sid,player_id=owner))
        return mf

    def test_mirror_two_tabs_http_save_and_stale_revision(self):
        server = ThreadingHTTPServer(('127.0.0.1',0),create_handler(self.panel))
        thread = Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        def request(path, payload=None, token=True):
            req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/'+path,
                data=json.dumps(payload).encode() if payload else None,
                headers={'Content-Type':'application/json','X-Control-Token':self.panel.token if token else ''})
            with urllib.request.urlopen(req,timeout=5) as r:
                if r.headers.get_content_type()=='image/jpeg':
                    self.assertIn('no-store',r.headers['Cache-Control'])
                    return cv2.imdecode(np.frombuffer(r.read(),np.uint8),cv2.IMREAD_COLOR)
                return json.load(r)
        with self.assertRaises(urllib.error.HTTPError) as e:
            request('mirror/open',self.a,False)
        self.assertEqual(e.exception.code,403)
        first = request('mirror/open',self.a)['context_id']
        second = request('mirror/open',dict(self.b,mapped_stream_id='court02-main'))['context_id']
        info = request('info?context_id='+first)
        self.assertEqual(info['current_config']['stream_id'],'court01-main')
        self.assertNotEqual(info['source_sha256'],request('info?context_id='+second)['source_sha256'])
        self.assertLess(request('frame?index=1&context_id='+first).mean(),70)
        self.assertGreater(request('mirror/frame?index=1&context_id='+second).mean(),180)
        old_revision = self.panel.roi_info('court01-main')['roi_revision']
        body = dict(self.geometry, context_id=first)
        self.assertEqual(request('preview_backview',body).shape[:2],(720,540))
        for route, data in [('save_config',dict(body,stream_id='court02-main')),
                            ('mirror/preview_backview',dict(body,context_id='bad')),('frame?index=0',None)]:
            with self.assertRaises(urllib.error.HTTPError):
                request(route,data)
        dual = self.root/'configs/dual_view_config.yaml'
        dual.parent.mkdir(exist_ok=True)
        dual.write_text('unchanged')
        self.assertTrue(request('save_config',body)['success'])
        self.assertEqual(dual.read_text(),'unchanged')
        self.assertEqual(self.panel._stream_from_payload(self.a)['mirror_view']['mask_polygon'],body['mask_polygon'])
        self.assertFalse(self.panel._stream('court02-main')['mirror_view'])
        with self.assertRaises(urllib.error.HTTPError):
            request('save_config',dict(body,context_id=second,stream_id='court02-main'))
        with self.assertRaises(ValueError):
            self.panel.save_roi_boundary(dict(stream_id='court01-main',roi_revision=old_revision,
                                              points=[[0,0],[100,0],[100,100]]))

    def test_mirror_refuses_missing_replaced_unmapped_and_historical_sources(self):
        for payload in ({},dict(self.a,mapped_stream_id=''),dict(self.a,video_id='bad')):
            with self.assertRaises(ValueError):
                self.panel.mirror_open(payload)
        with patch('control_panel.video_context.resolve_history',return_value=self.panel.streams[0]):
            history = self.panel.mirror_open(dict(self.a,history_key='old'))
        with self.assertRaisesRegex(ValueError,'历史'):
            self.panel.mirror_save_config(dict(self.geometry,**history))
        bound = self.panel.mirror_open(self.a)
        (self.uploads/self.a['video_id']).write_bytes((self.uploads/self.b['video_id']).read_bytes())
        with self.assertRaisesRegex(ValueError,'原片'):
            self.panel.mirror_save_config(dict(self.geometry,**bound))

    def test_mirror_camera_uses_one_frozen_snapshot(self):
        with patch('local_control_panel.capture_calibration_frame',return_value=np.full((180,320,3),111,np.uint8)) as grab:
            key = self.panel.mirror_open(dict(stream_id='court02-main'))['context_id']
            self.assertEqual(self.panel.mirror_info(key)['total_frames'],1)
            self.assertEqual(self.panel.mirror_frame(0,key),self.panel.mirror_frame(0,key))
            grab.assert_called_once()

    def test_failure_changes_without_reindex_across_growth_profile_compare_and_coaching(self):
        self.session('good',self.a)
        mf = self.session('other',self.b,count=10)
        self.assertEqual(self.panel.get_player_global_profile('p')['total_swings'],11)
        for status in ('failed','running','invalid'):
            doc = json.loads(mf.read_text())
            doc['status'] = status
            mf.write_text(json.dumps(doc))
            for dedup in (True,False):
                profile = self.panel.get_player_global_profile('p',dedup=dedup)
                self.assertEqual(profile['total_swings'],1)
            self.assertEqual([s['session_id'] for s in self.panel.compare_player_sessions('p')['sessions']],['good'])
            growth = self.panel.player_growth('p')
            self.assertEqual(growth['failed'],int(status=='failed'))
            self.assertEqual([s['session_id'] for s in growth['sessions']],['good'])
            self.assertEqual(self.panel.list_sessions()[0]['growth_recordings'],1)
            with patch('control_panel.player_review.build_player_review_evidence', return_value=({'evidence_version':'v'},{})) as build, \
                    patch('control_panel.player_review.render_player_review',return_value='insufficient'):
                self.panel.generate_player_global_review(dict(player_id='p'))
                self.assertEqual([s['session_id'] for s in build.call_args.args[0]],['good'])
        mf.write_text('{')
        self.assertEqual(self.panel.get_player_global_profile('p')['total_swings'],1)
        mf.write_text(json.dumps(dict(doc,status='completed')))
        self.assertEqual(self.panel.get_player_global_profile('p')['total_swings'],11)

    def test_failed_event_upsert_excludes_stale_counts_and_retries(self):
        manifest = self.session('sample', self.a)
        events_path = manifest.with_name('test_swing_events.json')
        events_path.write_text(json.dumps({'events': []}))
        with patch.object(self.store.db, 'upsert_session', side_effect=sqlite3.OperationalError('busy')):
            with self.assertLogs('control_panel.session_store', level='WARNING'):
                self.assertEqual(self.panel.list_sessions()[0]['index_status'], 'deferred')
                self.assertEqual(self.panel.get_player_global_profile('p')['total_recordings'], 0)
                self.assertEqual(self.panel.compare_player_sessions('p')['session_count'], 0)
                self.assertEqual(self.panel.player_growth('p')['sessions'], [])
        self.assertEqual(self.panel.list_sessions()[0]['index_status'], 'ready')
        profile = self.panel.get_player_global_profile('p')
        self.assertEqual(profile['total_recordings'], 1)
        self.assertEqual(profile['total_swings'], 0)
        self.assertEqual(self.panel.player_growth('p')['sessions'][0]['session_id'], 'sample')

    def test_source_cache_reuses_unchanged_media_and_retries_backfill(self):
        self.session('sample', {'video_id': 'missing.avi'})
        with patch.object(self.store, '_extract_manifest_source_meta', wraps=self.store._extract_manifest_source_meta) as read:
            self.assertIsNone(self.store.list_sessions()[0]['source_sha256'])
            read.assert_not_called()
            (self.uploads / 'missing.avi').write_bytes((self.uploads / self.a['video_id']).read_bytes())
            with patch.object(self.store.db, 'update_session_source_meta', side_effect=sqlite3.OperationalError('busy')):
                with self.assertLogs('control_panel.session_store', level='WARNING'):
                    self.assertEqual(self.store.list_sessions()[0]['index_status'], 'deferred')
            row = self.store.list_sessions()[0]
            self.assertEqual(row['index_status'], 'ready')
            self.assertTrue(row['source_sha256'])
            self.assertEqual(self.store.db.get_session_source_status()['sample']['source_sha256'], row['source_sha256'])
            self.assertEqual(self.store.list_sessions()[0], row)
            self.assertEqual(read.call_count, 2)

    def test_cross_owner_and_unverified_names_are_never_merged_or_cleaned(self):
        self.session('first',self.a)
        self.session('second',self.a,owner='q')
        self.assertFalse(any(s['is_duplicate'] for s in self.panel.list_sessions()))
        scan = self.panel.list_duplicate_sessions()
        self.assertEqual(scan['ownership_conflicts'],['first','second'])
        self.assertFalse(scan['recommended_cleanup_ids'])
        for sid in ('third','fourth'):
            self.session(sid,{'video_id':'absent.mp4'})
        scan = self.panel.list_duplicate_sessions('p')
        self.assertEqual(scan['unverified_names'],['fourth','third'])
        self.assertEqual(self.panel.get_player_global_profile('p')['total_recordings'],3)
        self.assertEqual(len(self.panel.player_growth('p')['sessions']),3)
        # A revision can mention the same evidence without identifying the raw recording.
        with closing(self.store.db._connect()) as conn, conn:
            conn.execute("UPDATE training_versions SET metadata=? WHERE session_id IN ('third','fourth')",
                         (json.dumps(dict(video_sha256='a'*64)),))
        self.assertEqual(len(self.panel.player_growth('p')['sessions']),3)
        self.assertEqual(self.panel.compare_player_sessions('p')['session_count'],3)

    def test_failed_rerun_does_not_replace_completed_recording_or_create_cleanup_target(self):
        self.session('complete', self.a)
        self.session('rerun', self.a, status='failed', count=10)
        self.assertEqual(self.panel.get_player_global_profile('p')['total_swings'], 1)
        self.assertEqual(self.panel.player_growth('p')['sessions'][0]['session_id'], 'complete')
        self.assertFalse(self.panel.list_duplicate_sessions()['recommended_cleanup_ids'])
        self.assertFalse(any(row['is_duplicate'] for row in self.panel.list_sessions()))

    def test_recheck_entire_batch_and_restore_owner(self):
        self.session('older',self.a)
        self.session('newer',self.a,count=2)
        scan = self.panel.list_duplicate_sessions('p')
        payload = dict(player_id='p',preview_id=scan['preview_id'],session_ids=['older'])
        self.assertEqual(scan['recommended_cleanup_ids'],['older'])
        self.assertEqual(self.panel.compare_player_sessions('p')['session_count'],1)
        self.assertEqual(self.panel.player_growth('p')['sessions'][0]['session_id'],'newer')
        for change in (dict(session_ids=['older','newer']),dict(preview_id=None),dict(preview_id='stale')):
            with self.assertRaises(ValueError):
                self.panel.cleanup_duplicate_sessions(dict(payload,**change))
        self.store.assign_session_player(dict(session_id='older',player_id='q'))
        with self.assertRaises(ValueError):
            self.panel.cleanup_duplicate_sessions(payload)
        self.store.assign_session_player(dict(session_id='older',player_id='p'))
        payload['preview_id'] = self.panel.list_duplicate_sessions('p')['preview_id']
        self.assertTrue(self.panel.cleanup_duplicate_sessions(payload)['ok'])
        self.panel.training_history.catalogue.restore_archive('older')
        self.assertEqual(self.store.db.get_session_player_map()['older']['player_id'],'p')
        self.assertEqual(self.panel.player_growth('p')['analyses'],2)

    def test_signoff_retest_and_coach_evidence_each_protect_old_preview(self):
        self.session('older', self.a)
        self.session('newer', self.a, count=2)
        self.session('baseline', self.b)
        self.panel.player_growth('p')
        scan = self.panel.list_duplicate_sessions('p')
        self.assertEqual(scan['recommended_cleanup_ids'], ['older'])
        payload = dict(player_id='p', preview_id=scan['preview_id'], session_ids=['older'])

        def check_blocked():
            self.assertFalse(self.panel.list_duplicate_sessions('p')['recommended_cleanup_ids'])
            with self.assertRaises(ValueError):
                self.panel.cleanup_duplicate_sessions(payload)
            self.assertTrue(self.store._resolve_session_dir('older').is_dir())

        with closing(self.store.db._connect()) as conn:
            with conn:
                conn.execute("UPDATE training_swings SET signed_score=4 WHERE session_id='older'")
            check_blocked()
            with conn:
                conn.execute("UPDATE training_swings SET signed_score=NULL WHERE session_id='older'")
                detail = json.dumps({'training': {'results': [{'session_id':'older'}]}})
                conn.execute("UPDATE training_swings SET detail=? WHERE session_id='baseline'", (detail,))
            check_blocked()
            with conn:
                conn.execute("UPDATE training_swings SET detail='{}' WHERE session_id='baseline'")
            self.assertEqual(self.panel.list_duplicate_sessions('p')['recommended_cleanup_ids'], ['older'])
        self.store.db.save_coach_review('p', 'Forehand', 'local', 'test', 'test',
                                        evidence_packet={'swing_refs':[{'session_id':'older'}]})
        check_blocked()

    def test_new_review_or_changed_file_blocks_old_preview(self):
        self.session('older',self.a)
        self.session('newer',self.a,count=2)
        scan = self.panel.list_duplicate_sessions()
        payload = dict(preview_id=scan['preview_id'],session_ids=['older'])
        marker = self.store._resolve_session_dir('older')/'test_swing_manual_annotations.json'
        marker.write_text('{}')
        with self.assertRaises(ValueError):
            self.panel.cleanup_duplicate_sessions(payload)
        self.assertFalse(self.panel.list_duplicate_sessions()['recommended_cleanup_ids'])
        marker.unlink()
        with closing(self.store.db._connect()) as conn, conn:
            conn.execute("INSERT INTO player_history_avatars VALUES('p','older')")
        self.assertFalse(self.panel.list_duplicate_sessions()['recommended_cleanup_ids'])
        with closing(self.store.db._connect()) as conn, conn:
            conn.execute('DELETE FROM player_history_avatars')
        payload['preview_id'] = self.panel.list_duplicate_sessions()['preview_id']
        (self.uploads/self.a['video_id']).write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.panel.cleanup_duplicate_sessions(payload)
        self.assertTrue(marker.parent.exists())
