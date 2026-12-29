"""Local-file solver contracts. No network access, external engine or trained models required."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from control_panel.file_motion import FileMotionJobs, _original
from reconstruction import file_engine, file_frames, file_motion as job, window_fit
from reconstruction.evidence import load_bundle
import test_motion_3d as fixtures


class FileFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.video = self.root/'data/control_uploads'/('a'*32+'.mp4')
        self.video.parent.mkdir(parents=True)
        self.video.write_bytes(b'example')
        self.sha = job.digest(self.video)
        self.settings = job.recipe(self.sha)
        self.output = self.root/'result'
        self.panel = Mock(workspace=self.root)
        self.panel.is_server_stopped.return_value = False
        self.panel.status.return_value = dict(state='stopped')
        self.panel._stream_from_payload.return_value = dict(source=str(self.video))

    def event(self):
        return dict(frame=4, label='双手反拍', note='人工核对', verified=True)

    def mock_solver(self, root, script, args, temp, guard, stage, cache=None):
        guard()
        if script != 'analyze.py':
            return
        out = temp/'result'
        out.mkdir()
        for filename in job.EXPORTS:
            (out/filename).write_text('result')
        meta = dict(source=self.sha, hand='auto', frames=9, step=2, fps=50., duration=.18, pts=True,
                    w=2560, h=1440, autoFrames=[], replay=dict(metric=0, relative=0, none=0))
        (out/'分析.json').write_text(json.dumps(dict(meta=meta, events=[])))

    def publish(self, out=None, **kwargs):
        with patch.object(file_engine, 'verify'), patch.object(job, '_call', side_effect=self.mock_solver):
            return job.generate(self.video, out or self.output, self.settings, **kwargs)


class SolverContracts(FileFixture):
    def test_review_is_bound_normalized_and_changes_the_key(self):
        e = self.event()
        table = dict(source=self.sha, events=[e, dict(e, frame=2)])
        rev = job.recipe(self.sha, review=table)
        self.assertEqual([i['frame'] for i in rev['review']['events']], [2, 4])
        self.assertNotEqual(job.key(rev), job.key(self.settings))
        self.assertNotEqual(job.key(rev), job.key(dict(rev, hand='left')))
        for bad in (dict(table, source='b'*64), dict(table, events=[e, e]),
                    dict(table, events=[dict(e, verified='yes')]), dict(table, events=[dict(e, frame=True)]),
                    dict(table, events=[dict(e, note='</script>')])):
            with self.assertRaises(ValueError):
                job.recipe(self.sha, review=bad)
        for p in (dict(hand='wrong'), dict(racket_inch=True), dict(ball_mm=float('nan'))):
            with self.assertRaises(ValueError):
                job.recipe(self.sha, **p)

    def test_cache_holds_only_the_last_source_and_bounded_immutable_data(self):
        cache = job.RecentObservations()
        folder = self.root/'cache'
        folder.mkdir()
        name = 'b'*64+'.npz'
        (folder/name).write_bytes(b'abc')
        cache.remember(folder, self.settings)
        (folder/name).write_bytes(b'mutated')
        self.assertTrue(cache.restore(self.root/'second', dict(self.settings, hand='right')))
        self.assertEqual((self.root/'second'/name).read_bytes(), b'abc')
        self.assertFalse(cache.restore(self.root/'third', dict(self.settings, source='a'*64)))
        self.assertIsNone(cache.last)
        cache.limit = 2
        cache.remember(folder, self.settings)
        self.assertIsNone(cache.last)

    def test_verified_exports_are_atomic_reusable_and_tamper_evident(self):
        expected = self.publish()
        self.assertFalse(expected['summary']['coach_eligible'])
        self.assertEqual(job.load_result(self.output, self.sha), expected)
        with self.assertRaises(ValueError):
            self.publish()
        with self.assertRaises(ValueError):
            job.load_result(self.output, '0'*64)
        (self.output/'三维动力链.csv').write_text('different')
        with self.assertRaises(ValueError):
            job.load_result(self.output, self.sha)

    def test_no_publication_when_cancelled_or_when_source_changes(self):
        def failed():
            raise ValueError('cancel')
        with self.assertRaisesRegex(ValueError, 'cancel'):
            self.publish(before_publish=failed)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob('.fit-*')), [])
        self.video.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '原片'):
            self.publish()
        self.assertFalse(self.output.exists())

    @patch('reconstruction.file_motion.os.killpg')
    @patch('reconstruction.file_motion.subprocess.Popen')
    def test_started_child_preempted_as_a_group_and_no_keys_inherited(self, popen, kill):
        child = popen.return_value
        child.pid = 42
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired('test', .25), 0]
        gate = Mock(side_effect=[None, None, ValueError('priority')])
        with patch.dict(os.environ, dict(PRIVATE_TEST_SENTINEL='private', PYTHONPATH='ignore')):
            with self.assertRaisesRegex(ValueError, 'priority'):
                job._call(self.root, 'analyze.py', [], self.root, gate, Mock())
        self.assertTrue(popen.call_args.kwargs['start_new_session'])
        self.assertNotIn('PRIVATE_TEST_SENTINEL', popen.call_args.kwargs['env'])
        self.assertNotIn('PYTHONPATH', popen.call_args.kwargs['env'])
        self.assertEqual(child.wait.call_count, 2)
        kill.assert_called_once_with(42, job.signal.SIGKILL)

    def test_engine_rejects_unverified_sources_and_missing_install(self):
        with self.assertRaisesRegex(ValueError, '未安装'):
            file_engine.verify(self.root)
        with self.assertRaises((OSError, ValueError)):
            file_engine.verify_source(self.root)


class PanelContracts(FileFixture):
    def setUp(self):
        super().setUp()
        self.slot = threading.Lock()
        self.api = FileMotionJobs(self.panel, self.slot)
        self.req = dict(action='start', video_id=self.video.name, source=self.sha)

    def test_source_validation_rejects_nonlocal_mixed_and_stale_requests(self):
        for request in (dict(path=str(self.video)), dict(url='file:///tmp/no'), dict(self.req, session_id='demo'),
                        dict(self.req, video_id='../file'), dict(self.req, source='x'), dict(self.req, path='anything')):
            with self.assertRaises(ValueError):
                self.api.request(dict(request, action='start'))
        self.assertFalse(self.slot.locked())

    def test_manifest_checked_for_sessions_and_ids_not_positions(self):
        fixture = fixtures.BundleTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.panel.workspace = fixture.root
        self.panel.review_center._directory.return_value = fixture.dir
        bind = dict(session_id='demo')
        self.assertEqual(_original(self.panel, bind), (fixture.video, job.digest(fixture.video), fixture.dir))
        _, rows, *_ = load_bundle(fixture.dir, panel_root=fixture.root, source_ids={1, 2})
        self.assertEqual([row['frame_id'] for row in rows], [2])
        fixture.seal(stream=True)
        with self.assertRaises(ValueError):
            _original(self.panel, bind)
        fixture.seal()
        fixture.video.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            _original(self.panel, bind)

    def test_priority_and_content_addressed_cache(self):
        self.panel.status.return_value = dict(state='running')
        with self.assertRaisesRegex(ValueError, '分析任务优先'):
            self.api.request(self.req)
        self.assertFalse(self.slot.locked())
        self.panel.status.return_value = dict(state='stopped')
        path = self.root/'data/analysis_results/motion_3d/file-window'/self.sha/job.key(self.settings)
        self.publish(path)
        result = self.api.request(self.req)
        self.assertTrue(result['cached'])
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual(len(self.api.request(dict(self.req, action='open'))['results']), 1)
        with self.assertRaises(ValueError):
            self.api.request(dict(self.req, action='page', key='../', page=0))
        self.assertFalse(self.slot.locked())

    def test_single_flight_and_explicit_cancellation_release_slot(self):
        entered = threading.Event()
        allow = threading.Event()

        def worker(*args, **kwargs):
            entered.set()
            allow.wait(4)
            kwargs['guard']()
            raise AssertionError('should not publish')

        with patch.object(job, 'generate', side_effect=worker):
            status = self.api.request(self.req)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.slot.locked())
                with self.assertRaisesRegex(ValueError, '另一项'):
                    self.api.request(self.req)
                with self.assertRaises(ValueError):
                    self.api.request(dict(action='cancel', job_id='other'))
                self.api.request(dict(action='cancel', job_id=status['job_id']))
            finally:
                allow.set()
            self.assertTrue(self.slot.acquire(timeout=3))
            self.slot.release()
            self.assertEqual(self.api.request(dict(action='status', job_id=status['job_id']))['state'], 'cancelled')
        self.assertFalse(self.output.exists())

class ObservationContracts(FileFixture):
    def setUp(self):
        super().setUp()
        self.meta = dict(pts=True, frames=9, step=2, cuts=[3],
                         armQC=[dict(frame=4, side='右', drop2d=True, reason='suspicious')])
        self.document = dict(meta=self.meta, events=[dict(frame=4, label='双手反拍', review=False)])
        self.csv = self.root/'逐帧观测.csv'
        self.fixture()

    def fixture(self, count=9):
        joints = fixtures.GeometryTests.body()
        with self.csv.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file)
            writer.writerow(['header'])
            for i in range(0, count, self.meta['step']):
                for j, name in enumerate(window_fit.NAMES):
                    u = 10.75 + j*2.3
                    writer.writerow([i, i*.020, file_frames.LABELS[j], u, 60, .8,
                                     u, 61, *joints[name], .9, .5])

    def test_source_stride_qc_and_verified_grip(self):
        rows, count = file_frames.read_rows(self.root, self.document, 0)
        self.assertEqual(count, 5)
        self.assertEqual([f['frame_id'] for f in rows], [0, 2, 4, 6, 8])
        self.assertEqual([f['continuous'] for f in rows], [False, True, True, False, True])
        self.assertFalse(any(f['dual'] for f in rows))
        self.assertEqual(rows[3]['source_time']['timestamp_seconds'], .12)
        self.assertEqual(rows[1]['front'][0][0], 10.75)
        for j in (3, 5):
            self.assertIsNone(rows[2]['front'][j])
            self.assertIsNone(rows[2]['relative'][j])
        self.assertIsNotNone(rows[1]['relative'][5])
        self.document['events'][0]['review'] = True
        rows, _ = file_frames.read_rows(self.root, self.document, 0)
        self.assertTrue(all(f['dual'] for f in rows))
        self.assertIsNone(rows[2]['relative'][5])

    def test_nominal_time_never_enters_measurement_or_tracking(self):
        self.meta['pts'] = False
        rows, _ = file_frames.read_rows(self.root, self.document, 0)
        self.assertTrue(all(f['pts'] is None and not f['continuous'] for f in rows))
        self.assertEqual(rows[1]['source_time']['basis'], 'nominal_fps')
        self.assertEqual(rows[1]['source_time']['quality'], 'estimated')

    def test_frame_identity_mismatch_and_out_of_bounds_page(self):
        with self.assertRaises(ValueError):
            file_frames.read_rows(self.root, self.document, 1)
        self.meta['frames'] = 11
        with self.assertRaises(ValueError):
            file_frames.read_rows(self.root, self.document, 0)

    def test_page_uses_source_ids_with_sample_stride(self):
        self.meta['frames'] = 730
        self.fixture(730)
        rows, total = file_frames.read_rows(self.root, self.document, 1)
        self.assertEqual((rows[0]['frame_id'], rows[-1]['frame_id'], total), (720, 728, 365))
        self.assertTrue(rows[0]['continuous'])

    def test_metric_coordinates_do_not_repopulate_vetoed_joint_or_bridge_bad_time(self):
        rows, _ = file_frames.read_rows(self.root, self.document, 0)
        points = [[0., 1., 4.]]*5 + [[None, None, None]] + [[0., 1., 4.]]*6
        g = dict(start=0, end=8, floorY=1.9)
        native = dict(mode='metric', ids=[2, 4], x=[points, points], temporal=True, grip=2, breaks=[0])
        self.meta['geometry'] = dict(segments=[g])
        events = [dict(motion=native, spatial={}, frame=4)]
        result = file_frames._windows(dict(meta=self.meta, events=events), rows, [96, 64])
        self.assertNotIn('right_wrist', result[4]['joints'])
        np.testing.assert_allclose(result[4]['joints']['left_shoulder'], [0., -4., -.9])
        self.assertFalse(result[4]['continuous'])
        self.assertIsNone(result[4]['racket'])


class WindowContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GeometryTests.setUpClass()
        cls.geometry = fixtures.GeometryTests()
        cls.camera = fixtures.GeometryTests.cam

    def setUp(self):
        self.frames, self.rows = [], []
        for i in range(10):
            f, _ = self.geometry.frame(i)
            f.update(joint_rejections={}, racket=None)
            j = f['joints']
            hip = (j['left_hip']+j['right_hip'])/2
            points = [((j[name]-hip) @ self.camera.R[0].T).tolist() for name in window_fit.NAMES]
            row = dict(relative=points, frame_id=i, pts=f['pts'], score=[.9]*12,
                       front=[f['body']['front'][n] for n in window_fit.NAMES],
                       dual=False, continuous=i>0, cut=False)
            self.frames.append(f)
            self.rows.append(row)
        self.lengths = dict(shoulder_elbow=.30, elbow_wrist=.24, hip_knee=.43, knee_ankle=.44,
                            shoulder_hip=.50, hips=.30, shoulders=.40)

    def fit(self):
        return window_fit.fit_session(self.camera, self.frames, self.rows, self.lengths, 'right')

    def test_prior_only_supports_a_single_valid_front_ray_not_rejected_or_invented_points(self):
        name = 'right_wrist'
        for i in range(1, 6):
            f = self.frames[i]
            del f['body']['back'][name], f['joints'][name]
            f['joint_rejections'][name] = 'missing_pair'
        self.frames[2]['pose_veto'] = {name: 'outside_mirror'}
        self.frames[3]['joint_rejections'][name] = 'reprojection'
        self.rows[4]['blocked'] = [name]
        self.rows[5]['score'][5] = .1
        original = self.frames[6]['joints'][name].copy()
        v = self.fit()
        self.assertIn(name, v['frames'][1]['inferred'])
        for i in (2, 3, 4, 5):
            self.assertNotIn(name, v['frames'][i]['joints'])
        self.assertNotIn(name, self.frames[1]['joints'])
        np.testing.assert_array_equal(original, self.frames[6]['joints'][name])
        for i, frame in enumerate(v['frames']):
            for n, x in frame['joints'].items():
                if n not in frame['inferred']:
                    self.assertLessEqual(np.linalg.norm(x-self.frames[i]['joints'][n]), .035001)

    def test_player_mismatch_and_qc_leave_holes(self):
        self.rows[2]['front'] = [[0., 0.]]*12
        self.rows[3]['blocked'] = ['right_wrist', 'right_elbow']
        self.frames[4]['geometry_ok'] = False
        self.rows[5]['pts'] = None
        fitted = self.fit()['frames']
        for i in (2, 4, 5):
            self.assertEqual(fitted[i]['joints'], {})
        self.assertNotIn('right_elbow', fitted[3]['joints'])

    def test_timing_and_nonconvergence_fail_closed(self):
        self.rows[3]['frame_id'] = 5
        with self.assertRaises(ValueError):
            self.fit()
        self.rows[3]['frame_id'] = 3
        self.rows[3]['pts'] += .009
        with self.assertRaises(ValueError):
            self.fit()
        self.rows[3]['pts'] = .12
        with patch.object(window_fit, 'minimize', return_value=Mock(success=False)):
            self.assertIsNone(self.fit())
        with patch.object(self.camera, 'ray', return_value=None):
            self.assertIsNone(self.fit())

    def test_only_independent_stereo_can_supply_grip_constraints(self):
        r = dict(mode='anchored', wrist='right_wrist', points=np.zeros((7, 3)))
        r['points'][4, 0] = .6858
        locations = np.zeros((12, 3))
        locations[5, 0], locations[4, 0] = .055, .14
        args = (dict(racket=r), dict(dual=True), [True]*12, locations, 'right')
        self.assertEqual(window_fit._grips(*args), [])
        r['mode'] = 'stereo'
        self.assertEqual(len(window_fit._grips(*args)), 2)
        args[1]['dual'] = False
        self.assertEqual(len(window_fit._grips(*args)), 1)


if __name__ == '__main__':
    unittest.main()
