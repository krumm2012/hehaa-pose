"""Exercise display, source-slot ownership, and frame journals across the late join."""

import io
import itertools
import json
import queue
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from main_pipe import MultiprocessPipeline
from pipeline.analyzer_worker import run_analyzer_process


class ScriptedAnalysisQueue(queue.Queue):
    def __init__(self, pipeline, messages, before_join, delayed_polls):
        super().__init__()
        for message in messages:
            self.put(message)
        self.pipeline = pipeline
        self.before_join = before_join
        self.delayed_polls = delayed_polls
        self.first_packet_read = False
        self.joined = False

    def get(self, block=True, timeout=None):
        if self.first_packet_read and not self.joined:
            self.before_join()
            if self.delayed_polls:
                self.delayed_polls -= 1
                raise queue.Empty
            self.joined = True
        if self.qsize() == 1:
            self.pipeline.inf_done.set()
        self.first_packet_read = True
        return super().get(block=False)


class StartupShadowAnalyzerProperties(unittest.TestCase):
    def run_case(self, size, delayed_polls=0, outcome='matched'):
        width, height = size
        with ExitStack() as resources:
            root = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            config = root / 'config.yaml'
            output = root / 'output.mp4'
            config.write_text(yaml.safe_dump({
                'video_input_path': str(root / 'video.mp4'),
                'video_output_path': str(output),
                'pipeline_perf': {'async_display_enabled': True},
            }), encoding='utf-8')
            capture = Mock()
            capture.get.side_effect = {
                cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height, cv2.CAP_PROP_FPS: 25.0,
            }.get
            with ExitStack() as setup:
                setup.enter_context(patch.object(MultiprocessPipeline, '_open_capture', return_value=capture))
                setup.enter_context(patch('main_pipe.mp.Queue', queue.Queue))
                setup.enter_context(redirect_stdout(io.StringIO()))
                pipeline = MultiprocessPipeline(
                    config, no_save_video=True, algo2_dual_view=True, algo2_config=str(config),
                    realtime_frame_output=True, processing_mode='offline',
                )
            pipeline.realtime_swing_events = pipeline.realtime_coach = False
            pipeline.racket_pose_config = {'mode': 'shadow', 'selection_policy': 'mixed'}
            pipeline.q_free = queue.Queue()
            pipeline.shm_names = []
            frames = []
            for value in (77, 153):
                block = shared_memory.SharedMemory(create=True, size=height * width * 3)
                resources.callback(block.unlink)
                resources.callback(block.close)
                pipeline.shm_names.append(block.name)
                frame = np.ndarray((height, width, 3), dtype=np.uint8, buffer=block.buf)
                frame.fill(value)
                frames.append(frame)

            def make_packet(fid):
                source_time = {
                    'schema_version': 'tennis.source-time.v1', 'source_kind': 'video_file',
                    'source_frame_id': fid, 'timestamp_seconds': fid / 25,
                    'basis': 'media_pts', 'quality': 'reported', 'exposure_time_verified': False,
                }
                return {
                    'id': fid, 'slot': fid, 'source_time': source_time, 'ball': [], 'pose': [],
                    'racket': [{'box': [1, 1, 4, 4], 'source': 'legacy', 'confidence': 0.9}],
                    'legacy_rackets': [{'source_frame_id': fid, 'box': [1, 1, 4, 4]}],
                    'dual_pose_res': SimpleNamespace(front_pose_orig={}, back_pose_orig={}),
                }

            def observation(fid):
                return {'frame_id': fid, 'status': 'missing', 'candidates': []}

            first = make_packet(0)
            first['startup_shadow_pending'] = True
            second = make_packet(1)
            second['racket_pose'] = observation(1)
            continuation = {
                'startup_shadow_frame_id': 0, 'racket_pose': observation(0), 'racket_join_ms': 4.0,
            }
            if outcome == 'wrong_packet_id':
                continuation['startup_shadow_frame_id'] = 1
            if outcome == 'wrong_observation_id':
                continuation['racket_pose'] = observation(1)
            messages = [first]
            if outcome != 'missing':
                messages.extend([continuation, second])

            displayed = []
            journal = output.with_name('output_frames.jsonl')

            def before_join():
                self.assertEqual(displayed, [0])
                self.assertTrue(pipeline.q_free.empty())
                self.assertTrue(np.all(frames[0] == 77))
                self.assertEqual(journal.read_text(encoding='utf-8'), '')

            pipeline.q_analyzer = ScriptedAnalysisQueue(pipeline, messages, before_join, delayed_polls)
            manager = Mock()
            manager.front_target_size = manager.mirror_target_size = (width // 2, height)

            def split(canvas, frame_id, **_):
                if frame_id == 0:
                    canvas[0, 0] = 201
                info = Mock()
                return SimpleNamespace(
                    front_frame=canvas[:, :width // 2], back_frame=canvas[:, width // 2:],
                    front_info=info, back_info=info,
                )

            manager.split_frame.side_effect = split
            renderer = Mock()
            renderer.render_dual_frame.side_effect = lambda frame, *args, **kwargs: np.concatenate(
                (frame.front_frame, frame.back_frame), axis=1
            )
            display = Mock()

            def show(canvas, frame_id):
                self.assertEqual(canvas.shape, (height, width, 3))
                if frame_id == 0:
                    self.assertEqual(int(canvas[0, 0, 0]), 201)
                displayed.append(frame_id)
                if outcome == 'cancelled':
                    pipeline.stop_event.set()
                return False

            display.show.side_effect = show
            with ExitStack() as patches:
                patches.enter_context(patch('dual_view_manager.DualViewManager', return_value=manager))
                patches.enter_context(patch('dual_view_renderer.DualViewRenderer', return_value=renderer))
                patches.enter_context(patch('queued_video_display.QueuedVideoDisplay', return_value=display))
                patches.enter_context(patch('pipeline.analyzer_worker.cv2.destroyAllWindows'))
                patches.enter_context(redirect_stdout(io.StringIO()))
                if outcome in ('wrong_packet_id', 'wrong_observation_id', 'missing'):
                    with self.assertRaisesRegex(RuntimeError, '(Mismatched|Missing) startup shadow result'):
                        run_analyzer_process(pipeline)
                else:
                    run_analyzer_process(pipeline)

            records = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()]
            self.assertTrue(np.all(frames[0] == 77))
            if outcome != 'matched':
                self.assertEqual(displayed, [0])
                self.assertEqual(records, [])
                self.assertTrue(pipeline.q_free.empty())
                self.assertTrue(pipeline.stop_event.is_set())
                return
            self.assertEqual(displayed, [0, 1])
            self.assertEqual([record['frame_id'] for record in records], [0, 1])
            self.assertEqual([pipeline.q_free.get_nowait() for _ in range(2)], [0, 1])
            for fid, record in enumerate(records):
                self.assertEqual(record['source_time']['source_frame_id'], fid)
                self.assertEqual(record['source_time']['basis'], 'media_pts')
                self.assertEqual(record['racket_pose'], observation(fid))
                self.assertEqual(record['legacy_rackets'], make_packet(fid)['legacy_rackets'])
                self.assertEqual(record['racket_selection_source'], 'legacy')
                self.assertEqual(record['joint_racket_2d_live']['frame_id'], fid)
                self.assertEqual(record['joint_racket_2d_live']['history_frames'], fid + 1)
            self.assertEqual(records[0]['inference_stage_ms']['racket_join_ms'], 4.0)
            self.assertTrue(records[0]['render_features']['shadow_overlay_deferred_at_display'])
            self.assertNotIn('shadow_overlay_deferred_at_display', records[1]['render_features'])
            self.assertTrue(records[1]['render_features']['joint_racket_2d_live'])

    def test_shadow_delays_neither_block_preview_nor_corrupt_paired_evidence(self):
        for size, polls in itertools.product(((48, 32), (72, 40)), (0, 1, 4)):
            with self.subTest(size=size, polls=polls):
                self.run_case(size, delayed_polls=polls)

    def test_unpaired_shadow_is_not_persisted_or_released(self):
        for outcome in ('wrong_packet_id', 'wrong_observation_id', 'missing', 'cancelled'):
            with self.subTest(outcome=outcome):
                self.run_case((48, 32), outcome=outcome)
