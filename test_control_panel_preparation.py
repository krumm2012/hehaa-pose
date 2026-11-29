import os
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_local_control_panel
from ground_calibration_store import source_binding


class ControlPanelPreparationProperties(unittest.TestCase):
    def exercise(self, variation):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = test_local_control_panel.LocalControlPanelTests().make_controller(root)
            controller.config_path.write_text(
                controller.config_path.read_text() + "\nyolo_pose_model_path: pose.mlpackage\n"
            )
            manifest = root / 'pose.mlpackage' / 'Manifest.json'
            manifest.parent.mkdir()
            manifest.write_text('{"root": "test"}')
            (root / 'configs').mkdir()
            dual_calibration = root / 'configs' / 'dual_view_config.yaml'
            dual_calibration.write_text('before')
            upload = root / 'data' / 'control_uploads' / ('a' * 32 + '.mp4')
            upload.parent.mkdir(parents=True)
            upload.write_bytes(b'video content')
            (root / 'data' / 'control_ground_calibrations').mkdir()
            payload = {
                'stream_id': 'local_video', 'video_id': upload.name, 'analysis_mode': 'lite',
                'mapped_stream_id': 'court01-main', 'output_dir': 'output',
            }
            start_payload = dict(payload)
            processes = [Mock(pid=10), Mock(pid=11)]
            for process in processes:
                process.poll.return_value = None
                process.stdout = None
                process.wait.return_value = 0

            with patch('local_control_panel.subprocess.Popen', side_effect=processes) as spawn, \
                    patch.object(controller, '_start_log_reader') as reader, \
                    patch('ground_calibration_store.source_binding', wraps=source_binding) as binding, \
                    patch.object(controller._session_store, 'assign_session_player'), \
                    patch('local_control_panel.os.killpg') as kill_group:
                try:
                    prepared = controller.prepare(payload)
                    self.assertEqual(prepared['preparation'], 'loading')
                    self.assertIsNone(controller.status()['pid'])
                    self.assertEqual(controller.status()['artifacts'], {})
                    self.assertFalse((root / 'output').exists())
                    self.assertEqual(spawn.call_args.kwargs['env']['TENNIS_PREPARE_START'], '1')
                    self.assertEqual(controller.prepare(payload), prepared)
                    self.assertEqual(spawn.call_count, 1)

                    if variation == 'file':
                        upload.write_bytes(b'new video')
                    elif variation == 'replace_same_bytes':
                        contents = upload.read_bytes()
                        upload.unlink()
                        upload.write_bytes(contents)
                    elif variation == 'roi':
                        controller.roi_config_path.write_text('streams: []')
                    elif variation == 'dual_calibration':
                        dual_calibration.write_text('after')
                    elif variation == 'model_content':
                        manifest.write_text('{"root": "new"}')
                    elif variation == 'model_manifest_rewritten':
                        contents = manifest.read_bytes()
                        manifest.unlink()
                        manifest.write_bytes(contents)
                    elif variation == 'setting':
                        start_payload['crop_margin'] = 27
                    elif variation == 'player_only':
                        start_payload['player_id'] = 'selected-player'
                    elif variation == 'expired':
                        processes[0].poll.return_value = 0
                    elif variation == 'closed_pipe':
                        processes[0].stdin.flush.side_effect = BrokenPipeError
                        processes[0].stdin.close.side_effect = BrokenPipeError

                    status = controller.start(start_payload)
                    reuse = variation in ('exact', 'player_only', 'model_manifest_rewritten')
                    self.assertEqual(status['artifacts']['session_id'] == prepared['preparation_id'], reuse)
                    self.assertEqual(status['pid'], 10 if reuse else 11)
                    self.assertEqual(spawn.call_count, 1 if reuse else 2)
                    self.assertEqual(binding.call_count, 2 if variation in ('file', 'replace_same_bytes') else 1)
                    processes[0].stdin.close.assert_called()
                    if reuse:
                        processes[0].stdin.write.assert_called_once_with('start\n')
                    elif variation != 'closed_pipe':
                        processes[0].stdin.write.assert_not_called()
                    if not reuse:
                        self.assertNotIn('TENNIS_PREPARE_START', spawn.call_args.kwargs['env'])
                    self.assertIsNone(status['preparation'])
                finally:
                    for call in reader.call_args_list:
                        launch = call.args[0]
                        if launch.signature is not None:
                            controller._watch_preparation_exit(launch)
                        controller._read_output(launch)
                self.assertEqual(kill_group.call_count, 0 if reuse else 1)

    def test_only_matching_live_preparation_can_be_released(self):
        for variation in (
            'exact', 'file', 'replace_same_bytes', 'roi', 'dual_calibration',
            'model_content', 'model_manifest_rewritten', 'setting', 'player_only', 'expired', 'closed_pipe',
        ):
            with self.subTest(variation=variation):
                self.exercise(variation)

    def test_non_file_requests_do_not_contact_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = test_local_control_panel.LocalControlPanelTests().make_controller(Path(directory))
            with patch.object(controller, '_authenticated_source') as source:
                for value in ('court01-main', 'custom', '', None):
                    with self.subTest(stream=value):
                        self.assertIsNone(controller.prepare({'stream_id': value})['preparation'])
                source.assert_not_called()

    def test_canceled_preflight_can_reap_a_child_that_still_holds_its_log_pipe(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = test_local_control_panel.LocalControlPanelTests().make_controller(Path(directory))
            program = (
                "import subprocess, sys; "
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])"
            )
            with subprocess.Popen(
                [sys.executable, "-c", program], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process:
                try:
                    self.assertEqual(process.wait(timeout=5), 0)
                    self.assertEqual(select.select([process.stdout], [], [], 0)[0], [])
                    controller._watch_preparation_exit(SimpleNamespace(process=process, activated=False))
                    self.assertEqual(select.select([process.stdout], [], [], 2)[0], [process.stdout])
                    self.assertEqual(process.stdout.read(), b"")
                finally:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
