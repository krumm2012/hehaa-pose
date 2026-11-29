import io
import os
import queue
import tempfile
import threading
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from main_pipe import MultiprocessPipeline, PipelineProcessError


class PipelineStartGateProperties(unittest.TestCase):
    @staticmethod
    def _pipeline(ready):
        pipeline = MultiprocessPipeline.__new__(MultiprocessPipeline)
        pipeline.inf_ready = threading.Event()
        pipeline.stop_event = threading.Event()
        pipeline.q_failures = queue.Queue()
        if ready:
            pipeline.inf_ready.set()
        return pipeline

    def test_only_a_complete_start_line_activates_reader_and_analyzer(self):
        commands = (b'start\n', b'', b's', b'star', b'START\n', b'start\r\n', b'cancel\n')
        for ready in (False, True):
            for command in commands:
                with self.subTest(ready=ready, command=command):
                    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                        pipeline = self._pipeline(ready)
                        pipeline._prepared_start = True
                        pipeline.session_output_dir = Path(directory) / 'session'
                        pipeline.session_metadata = {'started_at_unix_ns': 0}
                        pipeline.shm_names = ['test-slot']
                        pipeline.frame_size = 8
                        pipeline._write_evidence_manifest = Mock()
                        stdin_fd, writer_fd = os.pipe()
                        with os.fdopen(writer_fd, 'wb') as writer:
                            writer.write(command)
                        stdin = stack.enter_context(os.fdopen(stdin_fd))
                        stack.enter_context(patch('main_pipe.sys.stdin', stdin))
                        slots = stack.enter_context(patch('main_pipe.shared_memory.SharedMemory'))
                        output = stack.enter_context(redirect_stdout(io.StringIO()))
                        roles = []
                        inference = Mock(exitcode=0)
                        inference.is_alive.return_value = True
                        wait_for_start = pipeline._wait_for_start

                        def finish_wait(*args):
                            try:
                                return wait_for_start(*args)
                            finally:
                                inference.is_alive.return_value = False

                        def new_process(*, target, args, name):
                            role, = args
                            roles.append(role)
                            if role == 'Inference':
                                self.assertFalse(pipeline.session_output_dir.exists())
                                return inference
                            process = Mock(exitcode=0)
                            process.is_alive.return_value = False
                            return process

                        pipeline._wait_for_start = finish_wait
                        stack.enter_context(patch('main_pipe.mp.Process', side_effect=new_process))
                        pipeline.run()

                        if command == b'start\n':
                            self.assertEqual(roles, ['Inference', 'Reader', 'Analyzer'])
                            self.assertTrue(pipeline.session_output_dir.is_dir())
                            self.assertGreater(pipeline.session_metadata['started_at_unix_ns'], 0)
                            pipeline._write_evidence_manifest.assert_called_once_with('completed')
                        else:
                            self.assertEqual(roles, ['Inference'])
                            self.assertFalse(pipeline.session_output_dir.exists())
                            self.assertTrue(pipeline.stop_event.is_set())
                            pipeline._write_evidence_manifest.assert_not_called()
                        self.assertEqual(output.getvalue().splitlines().count('TENNIS_START_READY'), int(ready))
                        slots.return_value.close.assert_called_once()
                        slots.return_value.unlink.assert_called_once()

    def test_timeout_distinguishes_idle_ready_from_failed_initialization(self):
        for ready in (False, True):
            with self.subTest(ready=ready), redirect_stdout(io.StringIO()):
                pipeline = self._pipeline(ready)
                process = Mock()
                with patch('main_pipe.time.monotonic', side_effect=[0.0, 0.0, 1.0]):
                    with patch('main_pipe.select.select', return_value=([], [], [])):
                        if ready:
                            self.assertFalse(pipeline._wait_for_start(process, 0, timeout=0.5))
                        else:
                            with self.assertRaisesRegex(PipelineProcessError, 'preparation timed out'):
                                pipeline._wait_for_start(process, 0, timeout=0.5)

    def test_receive_start_line_in_any_chunk_size(self):
        read_bytes = os.read
        for chunk_size in range(1, 7):
            with self.subTest(chunk_size=chunk_size), redirect_stdout(io.StringIO()) as output:
                pipeline = self._pipeline(ready=True)
                stdin_fd, writer_fd = os.pipe()
                with os.fdopen(writer_fd, 'wb') as writer:
                    writer.write(b'start\n')
                with os.fdopen(stdin_fd) as stdin:
                    with patch('main_pipe.os.read', side_effect=lambda fd, size: read_bytes(fd, min(size, chunk_size))):
                        self.assertTrue(pipeline._wait_for_start(Mock(), stdin.fileno()))
                self.assertEqual(output.getvalue().splitlines(), ['TENNIS_START_READY'])

    def test_failed_startup_cannot_report_ready(self):
        for ready in (False, True):
            with self.subTest(ready=ready), redirect_stdout(io.StringIO()) as output:
                pipeline = self._pipeline(ready)
                pipeline.stop_event.set()
                pipeline.q_failures.put({'role': 'Inference', 'error_type': 'ValueError', 'message': 'invalid weights'})
                with self.assertRaisesRegex(PipelineProcessError, 'invalid weights'):
                    pipeline._wait_for_start(Mock(), 0)
                self.assertEqual(output.getvalue(), '')

    def test_regular_cli_spawns_all_roles_without_consulting_stdin(self):
        pipeline = self._pipeline(False)
        pipeline.shm_names = []
        pipeline._write_evidence_manifest = Mock()
        with redirect_stdout(io.StringIO()) as output, patch('main_pipe.sys.stdin') as stdin:
            with patch('main_pipe.mp.Process') as processes:
                processes.return_value.is_alive.return_value = False
                processes.return_value.exitcode = 0
                pipeline.run()
        self.assertEqual([call.kwargs['args'] for call in processes.call_args_list],
                         [('Reader',), ('Inference',), ('Analyzer',)])
        stdin.fileno.assert_not_called()
        self.assertNotIn('TENNIS_START_READY', output.getvalue())
        pipeline._write_evidence_manifest.assert_called_once_with('completed')
