"""Stopped streams can be replayed locally without becoming upload evidence."""
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from astra_evidence import digest, read_session
from control_panel.astra import ReviewCenter
from control_panel.http_handler import create_handler


class LiveReviewMediaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.folder = root / 'data/analysis_results/control_panel/live'
        self.folder.mkdir(parents=True)
        session = dict(session_id='live', source='camera', stream_id='court01-main')
        self.doc = dict(session=session, events=[dict(
            event_id=3, session_id='live', start_frame=7, contact_frame=8, end_frame=10,
            stroke_type='Forehand', clip_status='ready', clip_path='clips/event_03.mp4')])
        self.rows = [dict(session_id='live', frame_id=i, output_stage_ms={'encoder_write_ms': 1.5},
                          source_time=dict(source_kind='stream', source_frame_id=i, timestamp_seconds=i/25,
                                           basis='nominal_fps', quality='estimated')) for i in (7, 8, 10)]
        self.files = dict(event_snapshot=self.folder/'events.json', frame_journal=self.folder/'frames.jsonl',
                          annotated_video=self.folder/'live.mp4', swing_clip=self.folder/'clips/event_03.mp4')
        self.files['annotated_video'].write_bytes(b'local recording')
        self.files['swing_clip'].parent.mkdir()
        self.files['swing_clip'].write_bytes(b'clip')
        (self.folder / 'report.html').write_text('report')
        self.manifest = self.folder/'live_evidence_manifest.json'
        self.save()
        history = SimpleNamespace(hidden_session_ids=lambda: [])
        controller = SimpleNamespace(workspace=root, training_history=history,
                                     _file_stamp=lambda p:(p, p.stat().st_mtime_ns, p.stat().st_size))
        self.center = controller.review_center = ReviewCenter(controller)
        self.addCleanup(self.center.pool.shutdown)

    def save(self, status='stopped', **changes):
        self.files['event_snapshot'].write_text(json.dumps(self.doc))
        self.files['frame_journal'].write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        entries = [dict(role=role, path=path.relative_to(self.folder).as_posix(), exists=True,
                        external=False, sha256=digest(path)) for role,path in self.files.items()]
        bundle = dict(session=self.doc['session'], capture=dict(source_kind='stream', source='camera'),
                      status=status, artifacts=entries)
        self.manifest.write_text(json.dumps(dict(bundle, **changes)))

    def capture(self, pts=(0., 37., 101.)):
        cap = Mock()
        cap.grab.side_effect = [True]*len(pts) + [False]
        cap.get.side_effect = pts
        return patch('control_panel.review_media.cv2.VideoCapture', return_value=cap)

    def test_stopped_playback_uses_written_order_not_frame_id_fps_or_source_pts(self):
        state = self.center.state('live')
        self.assertTrue(state['has_media'])
        self.assertEqual(state['media_kind'], 'recording')
        self.assertFalse(state['can_review'])
        with self.capture() as opened:
            video,times = self.center.source('live', media='recording')
            self.assertEqual(video, self.files['annotated_video'])
            self.assertEqual(times, {7:0., 8:.037, 10:.101})
            self.assertEqual(self.center.source('live', media='recording'), (video,times))
            opened.assert_called_once()
            opened.return_value.release.assert_called_once()
        with self.assertRaisesRegex(ValueError, '直播'):
            self.center.source('live')
        with self.assertRaisesRegex(ValueError, '直播'):
            read_session(self.folder)
        self.files['frame_journal'].write_text('')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.center.source('live', media='recording')

    def test_live_retry_is_ineligible_even_after_restart_and_is_not_enqueued(self):
        for status in ('failed', 'interrupted'):
            self.center.jobs['live'] = dict(status=status, saved=0, revision=None)
            self.assertEqual(self.center.state('live')['job'], {})
            with patch.object(self.center.pool,'submit') as submit:
                for op in ('start', 'reassess'):
                    with self.assertRaisesRegex(ValueError, '直播'):
                        self.center.request(dict(operation=op,session_id='live',revision_id='old',
                                                 send_frames=True,confirm_retry=True))
                submit.assert_not_called()
            self.center.controller._session_store = Mock()
            with patch('control_panel.astra.practice_read',return_value={}) as queue:
                self.center.request({'operation':'coach_queue'})
                self.assertEqual(queue.call_args.args[1], {})
            self.assertIn('live',self.center.jobs)

    def test_mismatched_counts_clock_and_write_identity_fail_closed(self):
        for pts in ((0, 37), (0, 37, 101, 132), (0, 0, 37), (0, 37, 36), (0, 37, float('nan'))):
            with self.subTest(pts=pts), self.capture(pts), self.assertRaises(ValueError):
                self.center.source('live', media='recording')
        for changes in (dict(frame_id=7), dict(session_id='different'), dict(output_stage_ms={}),
                        dict(source_time=dict(source_kind='stream',source_frame_id=5))):
            original = self.rows[1]
            self.rows[1] = dict(original, **changes)
            self.save()
            with self.subTest(changes=changes), self.capture(), self.assertRaises(ValueError):
                self.center.source('live', media='recording')
            self.rows[1] = original

    def test_incomplete_or_unrelated_stream_cannot_play(self):
        for change in (dict(status='failed'), dict(status='running'), dict(session=dict(self.doc['session'],source='other')),
                       dict(capture=dict(source_kind='stream', source='other'))):
            self.save(**change)
            with self.subTest(change=change):
                self.assertFalse(self.center.state('live')['has_media'])
                with self.assertRaises(ValueError):
                    self.center.source('live', media='recording')
        self.save()
        self.files['annotated_video'].write_bytes(b'replaced')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.center.source('live', media='recording')

    def test_only_local_manifest_bound_clips_by_original_event(self):
        self.files['annotated_video'].unlink()
        self.assertEqual(self.center.state('live')['media_kind'], 'clip')
        self.files.pop('annotated_video')
        self.save(status='completed')
        state = self.center.state('live')
        self.assertEqual((state['media_kind'],state['clip_event_ids']), ('clip',[3]))
        self.assertEqual(self.center.source('live', media='clip', event_id=3),(self.files['swing_clip'],{}))
        for event_id in (None, 1, '3', True):
            with self.assertRaises(ValueError):
                self.center.source('live', media='clip', event_id=event_id)
        self.files['swing_clip'].write_bytes(b'other clip')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.center.source('live', media='clip',event_id=3)
        outside = self.folder.parent/'outside.mp4'
        outside.write_bytes(b'clip')
        self.files['swing_clip'].unlink()
        self.files['swing_clip'].symlink_to(outside)
        self.assertFalse(self.center.state('live')['has_media'])
        with self.assertRaisesRegex(ValueError, '不属于'):
            self.center.source('live', media='clip', event_id=3)

    def test_http_range_and_local_timeline_are_separate_from_retest_source(self):
        server = ThreadingHTTPServer(('127.0.0.1',0),create_handler(self.center.controller))
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever,kwargs=dict(poll_interval=.02),daemon=True).start()
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}/api/astra/'
        with self.capture(), urlopen(base+'timeline?session_id=live&media=recording',timeout=3) as response:
            self.assertEqual(json.load(response), {'7':0.,'8':.037,'10':.101})
        for query, expected in [('recording',b'loc'),('clip&event_id=3',b'cli')]:
            req = Request(base+'video?session_id=live&media='+query,headers={'Range':'bytes=0-2'})
            with urlopen(req,timeout=3) as response:
                self.assertEqual((response.status,response.read()), (206,expected))
        video_url = base+'video?session_id=live&media=recording'
        for byte_range, expected in [('bytes=6-', b'recording'), ('bytes=-3', b'ing'), ('bytes=12-50', b'ing')]:
            with urlopen(Request(video_url,headers={'Range':byte_range}),timeout=3) as response:
                self.assertEqual((response.status,response.read()),(206,expected))
        with urlopen(Request(video_url,method='HEAD',headers={'Range':'bytes=2-4'}),timeout=3) as response:
            self.assertEqual((response.status,response.headers['Content-Length'],response.read()), (206,'3',b''))
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(video_url,headers={'Range':'bytes=15-'}),timeout=3)
        self.assertEqual(error.exception.code,416)
        for url in ('timeline?session_id=live','video?session_id=live','timeline?session_id=live&media=clip&event_id=3',
                    'video?session_id=live&media=clip','video?session_id=live&media=other'):
            with self.assertRaises(HTTPError) as error:
                urlopen(base+url,timeout=3)
            self.assertEqual(error.exception.code,400)

    def test_cancelled_seek_never_restarts_the_response_or_reads_the_entire_movie(self):
        self.files['annotated_video'].write_bytes(b'x' * (1024 * 1024))
        self.save()
        handler_type = create_handler(self.center.controller)
        handler = handler_type.__new__(handler_type)
        handler.path = '/api/astra/video?session_id=live&media=recording'
        handler.headers = {'Range':'bytes=0-'}
        handler.send_response, handler.send_header, handler.end_headers = Mock(),Mock(),Mock()
        handler.wfile = Mock()
        handler.wfile.write.side_effect = BrokenPipeError()
        with self.capture():
            handler.do_GET()
        handler.send_response.assert_called_once_with(206)
        handler.wfile.write.assert_called_once()
        self.assertLess(len(handler.wfile.write.call_args.args[0]), 1024 * 1024)
        self.assertTrue(handler.close_connection)
