import os
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import test_local_control_panel
from local_control_panel import ResidentModelHost, main


SOCKET_ENV = "TENNIS_RESIDENT_COREML_SOCKET"
REAL_POPEN = subprocess.Popen
FAKE_HOST = """\
import socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
    path, marker, create_socket, stay_alive = sys.argv[1:]
    if create_socket == '1':
        server.bind(path)
        server.listen()
    if marker:
        print(marker, flush=True)
    if stay_alive == '1':
        sys.stdin.read()
"""


@unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires a Unix socket")
class ResidentHostLifecycleTests(unittest.TestCase):
    def run_fake_host(self, marker, create_socket=True, stay_alive=True):
        def run(command, **kwargs):
            self.directory = Path(command[command.index("--socket") + 1]).parent
            self.process = REAL_POPEN(
                [sys.executable, "-u", "-c", FAKE_HOST, str(self.directory / "rpc.sock"),
                 marker, str(int(create_socket)), str(int(stay_alive))],
                **kwargs,
            )
            return self.process

        return patch("local_control_panel.subprocess.Popen", side_effect=run)

    def test_listens_privately_until_panel_closes_its_stdin(self):
        for label in ("ready", "degraded"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                host = ResidentModelHost()
                model = Path(directory) / "detector.mlpackage"
                with self.run_fake_host(f"TENNIS_RESIDENT_{label.upper()}") as spawn:
                    with patch.dict(os.environ, {SOCKET_ENV: "/tmp/unrelated.sock"}):
                        host.start(Path(directory), Path(sys.executable), [(model, "ANE", 2)], timeout=3)
                try:
                    self.assertEqual(spawn.call_args.args[0][-4:], ["--model", str(model), "ANE", "2"])
                    self.assertNotIn(SOCKET_ENV, spawn.call_args.kwargs["env"])
                    self.assertEqual(host.pid(), self.process.pid)
                    self.assertEqual(host.readiness, label)
                    self.assertTrue(host.socket_path().is_socket())
                    self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
                finally:
                    host.close()
                self.assertEqual(self.process.poll(), 0)
                self.assertIsNone(host.socket_path())
                self.assertFalse(self.directory.exists())

    def test_failed_or_unresponsive_host_releases_process_and_directory(self):
        for marker, create_socket, stay_alive, error in (
            ("", True, True, "启动超时"),
            ("", False, False, "就绪前退出"),
            ("TENNIS_RESIDENT_READY", False, True, "就绪前退出"),
        ):
            with self.subTest(marker=marker, stay_alive=stay_alive), tempfile.TemporaryDirectory() as directory:
                host = ResidentModelHost()
                with self.run_fake_host(marker, create_socket, stay_alive):
                    with self.assertRaisesRegex(RuntimeError, error):
                        timeout = 0.15 if create_socket and stay_alive else 3
                        host.start(Path(directory), Path(sys.executable), [], timeout=timeout)
                self.assertIsNotNone(self.process.poll())
                self.assertIsNone(host.pid())
                self.assertFalse(self.directory.exists())


class ResidentPanelTests(unittest.TestCase):
    def test_model_selection_keeps_detector_units_and_deduplicates_pose_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            panel = test_local_control_panel.LocalControlPanelTests().make_controller(root)
            detector = root / "fixture.mlpackage"
            small_pose = root / "yolo26n-pose.mlpackage"
            medium_pose = root / "models/yolo26m-pose.mlpackage"
            for model in (detector, small_pose, medium_pose):
                model.mkdir(parents=True)
            for stitched in (True, False):
                for include_detector in (True, False):
                    with self.subTest(stitched=stitched, include_detector=include_detector):
                        config = {
                            "unified_detection": {"model_path": detector.name,
                                                  "compute_units": "ane" if include_detector else "GPU"},
                            "yolo_pose_model_path": str(small_pose),
                            "pose_compute_units": "ALL",
                            "pipeline_perf": {"pose_stitched_single_pass": stitched},
                        }
                        expected = [(detector, "ANE", 2)] if include_detector else []
                        expected.extend((p, "ALL", 1 if stitched else 2) for p in (small_pose, medium_pose))
                        self.assertEqual(panel._resident_model_plan(config), expected)

    def test_start_only_forwards_its_own_live_host(self):
        for state in ("ready", "degraded", "dead", "disabled"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                panel = test_local_control_panel.LocalControlPanelTests().make_controller(root)
                process = Mock(pid=12345)
                process.poll.return_value = None
                process.wait.return_value = 0
                process.stdin = process.stdout = None
                path = root / "own.sock"
                if state != "disabled":
                    host = Mock(readiness=state)
                    host.pid.return_value = 54321 if state != "dead" else None
                    host.socket_path.return_value = path if state != "dead" else None
                    panel._resident_model_host = host
                with patch.dict(os.environ, {SOCKET_ENV: "/tmp/unrelated.sock"}), \
                        patch("local_control_panel.subprocess.Popen", return_value=process) as spawn, \
                        patch.object(panel, "_start_log_reader") as reader:
                    try:
                        status = panel.start({"stream_id": "court01-main"})
                        environment = spawn.call_args.kwargs["env"]
                        live = state in ("ready", "degraded")
                        self.assertEqual(environment.get(SOCKET_ENV), str(path) if live else None)
                        self.assertEqual(status["resident_models"], {
                            "state": "failed" if state == "dead" else state,
                            "pid": 54321 if live else None,
                        })
                        self.assertEqual(panel.public_config()["resident_models"], status["resident_models"])
                    finally:
                        if reader.called:
                            panel._read_output(reader.call_args.args[0])

    def test_cli_reserves_port_before_warmup_and_never_serves_before_it_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("{}\n", encoding="utf-8")
            for fault, expected in (
                (None, ["bind", "warm", "activate", "serve", "close", "shutdown"]),
                ("bind", ["bind", "close", "shutdown"]),
                ("activate", ["bind", "warm", "activate", "close", "shutdown"]),
            ):
                with self.subTest(fault=fault):
                    events = []
                    panel = Mock()
                    server = Mock(server_port=1234)
                    server.__enter__ = Mock(return_value=server)

                    def step(name):
                        def run(*args, **kwargs):
                            events.append(name)
                            if name == fault:
                                raise OSError(name)
                        return run

                    server.server_bind.side_effect = step("bind")
                    panel.start_resident_models.side_effect = step("warm")
                    server.server_activate.side_effect = step("activate")
                    server.serve_forever.side_effect = step("serve")
                    server.__exit__ = Mock(side_effect=step("close"))
                    panel.shutdown.side_effect = step("shutdown")
                    with patch("local_control_panel.LocalPipelineController", return_value=panel), \
                            patch("local_control_panel.ThreadingHTTPServer", return_value=server), \
                            patch("local_control_panel.load_local_environment_variable"):
                        if fault:
                            with self.assertRaisesRegex(OSError, fault):
                                main(["--config", str(config)])
                        else:
                            self.assertEqual(main(["--config", str(config)]), 0)
                    self.assertEqual(events, expected)
