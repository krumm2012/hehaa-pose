import contextlib
import io
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from resident_coreml import (
    DEGRADED_LINE,
    READY_LINE,
    ModelPool,
    ResidentServer,
    _HEADER_SIZE,
    _MAX_HEADER,
    connect_resident_model,
    load_model_pools,
)


class ExampleModel:
    input_name = "image"
    input_size = (4, 3)
    output_name = "tensor"
    output_shape = (2, 3)

    def __init__(self, identity=0):
        self.identity = identity
        self.barrier = None

    def predict(self, inputs):
        if self.barrier is not None:
            self.barrier.wait(timeout=2)
        rgb = np.asarray(inputs["image"])
        return {"tensor": np.array([[rgb[0, 0, 0], rgb[0, 1, 1], rgb[1, 0, 2]],
                                    [self.identity, rgb[2, 3, 0], rgb.sum()]], dtype=np.float32)}


@contextlib.contextmanager
def serving(models):
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "coreml.sock"
        with ResidentServer(path, models) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                yield path
            finally:
                server.shutdown()
                thread.join(timeout=2)


class ResidentCoreMLTests(unittest.TestCase):
    def test_matches_every_pixel_and_preserves_prediction_shape_across_connections(self):
        fake = ExampleModel()
        with serving({("detector-r1", "ANE"): ModelPool([fake])}) as path:
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            for revision, units in (("detector-r1", "ALL"), ("detector-r2", "ANE"), ("detector-r1", "CPU")):
                with self.subTest(revision=revision, units=units):
                    self.assertIsNone(connect_resident_model(path, revision, units))
            remote = connect_resident_model(path, "detector-r1", "ANE")
            self.assertIsNotNone(remote)
            try:
                self.assertEqual(remote.input_size, (4, 3))
                self.assertEqual(remote.output_shape, (2, 3))
                for seed in range(4):
                    rgb = np.random.default_rng(seed).integers(0, 256, (3, 4, 3), dtype=np.uint8)
                    for image in (rgb, rgb[:, ::-1], Image.fromarray(rgb)):
                        with self.subTest(seed=seed, image_type=type(image)):
                            result = remote.predict({"image": image})["tensor"]
                            np.testing.assert_array_equal(result, fake.predict({"image": image})["tensor"])
                            self.assertEqual(result.dtype, np.float32)
                for wrong in ({"other": rgb}, {"image": rgb.astype(np.float32)}, {"image": rgb[:1]}):
                    with self.assertRaises(ValueError):
                        remote.predict(wrong)
            finally:
                remote.close()

    def test_connections_lease_distinct_replicas_while_predictions_overlap(self):
        models = [ExampleModel(identity=identity) for identity in (1, 2)]
        pool = ModelPool(models)
        barrier = threading.Barrier(2)
        for replica in models:
            replica.barrier = barrier
        with serving({("detector", "ANE"): pool}) as path:
            clients = [connect_resident_model(path, "detector", "ANE") for _ in models]
            self.assertTrue(all(clients))
            images = [np.full((3, 4, 3), fill, dtype=np.uint8) for fill in (7, 103)]
            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    calls = [executor.submit(model.predict, {"image": rgb}) for model, rgb in zip(clients, images)]
                    outputs = [call.result(timeout=4)["tensor"] for call in calls]
                self.assertEqual({mat[1, 0] for mat in outputs}, {1, 2})
                self.assertEqual([mat[0, 0] for mat in outputs], [7, 103])
            finally:
                for model in clients:
                    model.close()

    def test_invalid_payload_and_failed_prediction_do_not_break_other_connections(self):
        pool = ModelPool([ExampleModel()])
        with serving({("new", "ALL"): pool}) as path:
            with socket.socket(socket.AF_UNIX) as peer:
                peer.settimeout(2)
                peer.connect(str(path))
                peer.sendall(_HEADER_SIZE.pack(_MAX_HEADER + 1))
                self.assertEqual(peer.recv(1), b"")
            model = connect_resident_model(path, "new", "ALL")
            image = np.ones((3, 4, 3), dtype=np.uint8)
            replica = pool.available.get_nowait()
            pool.available.put(replica)
            with patch.object(replica.model, "predict", side_effect=ValueError("temporary failure")):
                with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                    model.predict({"image": image})
                self.assertFalse(model.close.alive)
            model = connect_resident_model(path, "new", "ALL")
            try:
                self.assertEqual(model.predict({"image": image})["tensor"][1, 2], 36)
            finally:
                model.close()

    def test_revision_and_warmup_must_succeed_for_all_replicas(self):
        fake = ExampleModel()
        unready = ExampleModel()
        unready.predict = Mock(return_value={"tensor": np.full((2, 3), np.nan, dtype=np.float32)})
        for failed in ("missing", "changed", "nonfinite", "clean"):
            with self.subTest(failed=failed):
                groups = [("good.mlpackage", "ALL", 1), ("tested.mlpackage", "ANE", 2)]
                tested_calls = []

                def revision(source):
                    if source == "good.mlpackage":
                        return "good"
                    if failed == "missing":
                        return None
                    return "changed" if failed == "changed" and tested_calls else "tested"

                def load(source, units):
                    if units == "ALL":
                        return fake
                    tested_calls.append(source)
                    return unready if len(tested_calls) == 2 and failed == "nonfinite" else fake

                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    models, all_ready = load_model_pools(groups, revision, load)
                self.assertEqual(all_ready, failed == "clean")
                self.assertIn(("good", "ALL"), models)
                self.assertEqual(("tested", "ANE") in models, all_ready)
                self.assertEqual(len(tested_calls), 0 if failed == "missing" else 2)
                if all_ready:
                    self.assertEqual(models[("tested", "ANE")].available.qsize(), 2)

    def test_stock_fixed_rgb_model_receives_pil_without_changing_pixels(self):
        fake = ExampleModel()
        image = types.SimpleNamespace(colorSpace=20, width=4, height=3, WhichOneof=lambda _: None)
        tensor = types.SimpleNamespace(dataType=65568, shape=(2, 3), WhichOneof=lambda _: None)
        in_feature = types.SimpleNamespace(
            name="image", type=types.SimpleNamespace(imageType=image, WhichOneof=lambda _: "imageType"),
        )
        out_feature = types.SimpleNamespace(
            name="tensor", type=types.SimpleNamespace(multiArrayType=tensor, WhichOneof=lambda _: "multiArrayType"),
        )
        fake.get_spec = lambda: types.SimpleNamespace(
            description=types.SimpleNamespace(input=[in_feature], output=[out_feature]),
        )
        namespaces = types.SimpleNamespace(
            ImageFeatureType=types.SimpleNamespace(RGB=20),
            ArrayFeatureType=types.SimpleNamespace(FLOAT32=65568),
        )
        stock_coreml = types.SimpleNamespace(proto=types.SimpleNamespace(FeatureTypes_pb2=namespaces))
        with patch.dict(sys.modules, {"coremltools": stock_coreml}):
            pool = ModelPool([fake])

        def predict(inputs):
            self.assertIsInstance(inputs["image"], Image.Image)
            return ExampleModel.predict(fake, inputs)

        fake.predict = predict
        with serving({("stock", "ALL"): pool}) as path:
            client = connect_resident_model(path, "stock", "ALL")
            try:
                rgb = np.arange(36, dtype=np.uint8).reshape((3, 4, 3))
                np.testing.assert_array_equal(client.predict({"image": rgb})["tensor"],
                                              ExampleModel.predict(fake, {"image": rgb})["tensor"])
            finally:
                client.close()

    def test_parent_eof_reaps_worker_while_serving_or_still_loading(self):
        bootstrap = r"""
import sys
import time
import types
from pathlib import Path
from test_resident_coreml import ExampleModel
from resident_coreml import main
socket, stage = sys.argv[1:3]
def load(source, units):
    Path(socket + '.loading').touch()
    if stage == 'loading':
        time.sleep(30)
    return ExampleModel()
sys.modules['coreml_rgb_runtime'] = types.SimpleNamespace(coreml_model_revision=lambda p:
    None if p == 'missing' else 'available', load_local_coreml_model=load)
models = ['--model', 'available', 'ALL', '1']
if stage == 'degraded':
    models.extend(['--model', 'missing', 'ANE', '2'])
raise SystemExit(main(['--socket', socket, *models]))
"""
        for stage, marker in (("ready", READY_LINE), ("degraded", DEGRADED_LINE), ("loading", None)):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory(dir="/tmp") as directory:
                path = Path(directory) / "worker.sock"
                command = [sys.executable, "-u", "-c", bootstrap, str(path), stage]
                with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) as process:
                    expected = Path(str(path) + ".loading") if stage == "loading" else path
                    try:
                        deadline = time.monotonic() + 8
                        while not expected.exists() and process.poll() is None and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertTrue(expected.exists())
                        if marker:
                            client = connect_resident_model(path, "available", "ALL")
                            self.assertIsNotNone(client)
                            client.close()
                        output, _ = process.communicate(timeout=5)
                        self.assertEqual(process.returncode, 0, output)
                        if marker:
                            self.assertIn(marker, output.splitlines())
                    finally:
                        if process.poll() is None:
                            process.kill()
                    self.assertFalse(path.exists())
