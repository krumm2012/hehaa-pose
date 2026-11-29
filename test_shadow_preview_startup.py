import itertools
import queue
import threading
import time
import unittest
from types import SimpleNamespace

from pipeline.inference_worker import can_defer_shadow_preview
from racket_pose_runtime import RacketPoseRuntime


class ShadowPreviewStartupProperties(unittest.TestCase):
    def test_only_optional_shadow_in_a_local_preview_can_be_deferred(self):
        for mode, processing, stream, headless, record, dual, schedule in itertools.product(
            ('legacy', 'shadow', 'active'), ('offline', 'buffered'), (False, True),
            (False, True), (False, True), (False, True), ('barrier', 'interframe'),
        ):
            with self.subTest(mode=mode, processing=processing, stream=stream, headless=headless,
                              record=record, dual=dual, schedule=schedule):
                pipeline = SimpleNamespace(
                    racket_pose_config={'mode': mode}, processing_mode=processing, is_stream_source=stream,
                    headless=headless, config={'save_video': record}, algo2_dual_view=dual,
                    inference_schedule=schedule,
                )
                self.assertEqual(
                    can_defer_shadow_preview(pipeline),
                    (mode, processing, stream, headless, record, dual, schedule)
                    == ('shadow', 'offline', False, False, False, True, 'barrier'),
                )

    def test_ready_message_can_be_observed_before_or_after_primary_frame_work(self):
        for already_queued, cancel_wait in itertools.product((False, True), repeat=2):
            with self.subTest(already_queued=already_queued, cancel_wait=cancel_wait):
                runtime = RacketPoseRuntime.__new__(RacketPoseRuntime)
                runtime.outgoing = queue.Queue()
                runtime._startup_started = time.monotonic()
                runtime.config = {'startup_timeout_seconds': 1.0}
                runtime.startup_timing_ms = {}
                runtime.disabled_reason = None
                stop = threading.Event()
                message = {'kind': 'ready', 'model_sha256': 'validated', 'startup_timing_ms': {'load_ms': 5}}
                if already_queued:
                    runtime.outgoing.put(message)
                self.assertEqual(runtime.ready_now(), already_queued)
                if not already_queued:
                    runtime.outgoing.put(message)
                if cancel_wait:
                    stop.set()
                runtime.wait_ready(stop)
                if cancel_wait and not already_queued:
                    self.assertFalse(runtime.outgoing.empty())
                self.assertTrue(runtime.ready_now())
                self.assertEqual(runtime.model_sha256, 'validated')
                self.assertEqual(runtime.startup_timing_ms['load_ms'], 5)
                self.assertTrue(runtime.outgoing.empty())
