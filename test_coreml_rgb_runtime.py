import ctypes
import itertools
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import coreml_rgb_runtime as runtime


class CompiledCoreMLProperties(unittest.TestCase):
    def test_resident_selection_requires_a_socket_matching_revision_and_compute_units(self):
        from resident_coreml import SOCKET_ENV

        for socket, revision, units, available in itertools.product(
            (None, "/tmp/test-coreml.sock"), (None, "revision"), ("ANE", "ALL", "GPU"), (False, True),
        ):
            with self.subTest(socket=socket, revision=revision, units=units, available=available):
                remote = object() if available else None
                env = {SOCKET_ENV: socket} if socket else {}
                eligible = bool(socket and revision and units in {"ANE", "ALL"})
                with patch.dict(os.environ, env, clear=True), \
                        patch.object(runtime, "coreml_model_revision", return_value=revision), \
                        patch("resident_coreml.connect_resident_model", return_value=remote) as connect, \
                        patch.object(runtime, "load_local_coreml_model") as local:
                    result = runtime.load_coreml_model("model.mlpackage", units)
                if eligible:
                    connect.assert_called_once_with(socket, revision, units)
                else:
                    connect.assert_not_called()
                if eligible and available:
                    local.assert_not_called()
                    self.assertIs(result, remote)
                else:
                    local.assert_called_once_with("model.mlpackage", units)
                    self.assertIs(result, local.return_value)

    def test_cache_tracks_package_content_and_file_identity(self):
        for change, reusable in (
            ("none", True),
            ("rewrite_manifest", True),
            ("finder_metadata", True),
            ("edit_manifest", False),
            ("replace_weight", False),
            ("edit_weight", False),
            ("add_weight", False),
        ):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                cache = Path(temp) / "cache"
                model = Path(temp) / "model.mlpackage"
                model.mkdir()
                manifest, weight = model / "Manifest.json", model / "weight.bin"
                manifest.write_text("{}")
                weight.write_bytes(b"old")
                original = runtime._model_directory(cache, model)
                if change == "rewrite_manifest":
                    manifest.unlink()
                    manifest.write_text("{}")
                elif change == "finder_metadata":
                    (model / ".DS_Store").touch()
                elif change == "edit_manifest":
                    manifest.write_text('{"updated":true}')
                elif change == "replace_weight":
                    weight.rename(model / "temporary")
                    weight.write_bytes(b"old")
                    (model / "temporary").unlink()
                elif change == "edit_weight":
                    weight.write_bytes(b"new data")
                elif change == "add_weight":
                    (model / "extra.bin").touch()
                self.assertEqual(runtime._model_directory(cache, model) == original, reusable)

    def test_cache_requires_supported_units_successful_install_and_working_bridge(self):
        for units, marker, native_error, use_native, mapped in (
            ("ANE", "CPU_AND_NE", False, True, "CPU_AND_NE"),
            ("ALL", "ALL", False, True, "ALL"),
            ("ANE", "ALL", False, False, "CPU_AND_NE"),
            ("ALL", None, False, False, "ALL"),
            ("ALL", "ALL", True, False, "ALL"),
            ("CPU", "CPU_ONLY", False, False, "CPU_ONLY"),
            ("GPU", "CPU_AND_GPU", False, False, "CPU_AND_GPU"),
        ):
            with self.subTest(units=units, marker=marker, native_error=native_error), tempfile.TemporaryDirectory() as temp:
                cache = Path(temp)
                source = cache / "model.mlpackage"
                source.mkdir()
                (source / "Manifest.json").write_text("{}")
                bridge = cache / "bridge.dylib"
                bridge.touch()
                entry = runtime._model_directory(cache, source)
                entry.mkdir()
                if marker:
                    (entry / f"{marker}.ready").touch()
                fallback = Mock(return_value=object())
                fake = SimpleNamespace(models=SimpleNamespace(MLModel=fallback),
                                       ComputeUnit=SimpleNamespace(**{mapped: mapped}))
                failure = RuntimeError("unusable native model") if native_error else None
                with patch.dict(os.environ, {"TENNIS_COREML_CACHE_DIR": temp}), \
                        patch.dict("sys.modules", {"coremltools": fake}), \
                        patch.object(runtime, "_supported_host", return_value=True), \
                        patch.object(runtime, "_bridge_path", return_value=bridge), \
                        patch.object(runtime, "CachedRGBModel", side_effect=failure) as native:
                    output = runtime.load_coreml_model(source, units)
                if use_native:
                    self.assertIs(output, native.return_value)
                    native.assert_called_once_with(bridge, entry / "model.mlmodelc", mapped)
                    fallback.assert_not_called()
                else:
                    self.assertIs(output, fallback.return_value)
                    fallback.assert_called_once_with(source, compute_units=mapped)
                    self.assertEqual(native.call_count, int(native_error))

    def test_noncontiguous_rgb_inputs_and_output_shape_preserve_every_value(self):
        for width, height, shape in ((4, 2, (1, 3, 2)), (7, 3, (1, 2, 4)), (2, 5, (2, 1, 3))):
            with self.subTest(width=width, height=height, shape=shape):
                source = np.arange(height * 2 * width * 3, dtype=np.uint8).reshape(height, 2 * width, 3)
                rgb = source[:, ::2]
                description = {"input": {"name": "image", "width": width, "height": height},
                               "output": {"name": "result", "shape": shape}}

                def describe(_, buffer, *_args):
                    buffer.value = json.dumps(description).encode()
                    return 1

                def predict(_, data, length, output, count, *_args):
                    self.assertEqual(ctypes.string_at(data, length), rgb.tobytes())
                    values = (ctypes.c_float * count).from_address(output)
                    values[:] = list(range(count))
                    return 1

                bridge = SimpleNamespace(tennis_coreml_open=Mock(return_value=1),
                                         tennis_coreml_describe=describe, tennis_coreml_predict=predict,
                                         tennis_coreml_close=Mock())
                with patch.object(runtime, "_bridge", return_value=bridge):
                    model = runtime.CachedRGBModel("bridge", "model", "ALL")
                try:
                    actual = model.predict({"image": rgb})["result"]
                    np.testing.assert_array_equal(actual, np.arange(np.prod(shape)).reshape(shape))
                    self.assertEqual(actual.dtype, np.float32)
                    for invalid in ({"other": rgb}, {"image": rgb[:, :, 0]}, {"image": rgb.astype(float)}):
                        with self.assertRaises(ValueError):
                            model.predict(invalid)
                finally:
                    model.close()
                bridge.tennis_coreml_close.assert_called_once_with(1)
