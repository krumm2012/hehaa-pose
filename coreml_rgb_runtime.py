"""Load validated, locally installed RGB Core ML models in a fresh process."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import time
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np


_SOURCE = Path(__file__).with_name("coreml_rgb_bridge.m")
_UNIT_NAMES = {"ANE": "CPU_AND_NE", "ALL": "ALL", "CPU": "CPU_ONLY", "GPU": "CPU_AND_GPU"}
_NATIVE_UNITS = {"CPU_AND_NE", "ALL"}


def _supported_host():
    return sys.platform == "darwin" and os.uname().machine == "arm64"


def _cache_directory():
    override = os.environ.get("TENNIS_COREML_CACHE_DIR")
    return Path(override).expanduser() if override else Path.home() / "Library/Caches/TennisAnalyzer/CoreML"


def _cache_key(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _bridge_path(cache):
    host = os.uname()
    key = _cache_key([host.release, host.machine, hashlib.sha256(_SOURCE.read_bytes()).hexdigest()])
    return cache / f"bridge-{key}.dylib"


def coreml_model_revision(source):
    source = Path(source).resolve()
    if source.suffix not in {".mlpackage", ".mlmodel"} or not source.exists():
        return None
    paths = sorted(path for path in source.rglob("*") if path.is_file() and path.name != ".DS_Store")
    if source.is_file():
        paths = [source]
    if not paths:
        return None
    revision = []
    for path in paths:
        name = path.relative_to(source).as_posix()
        if path == source / "Manifest.json":
            revision.append([name, hashlib.sha256(path.read_bytes()).hexdigest()])
        else:
            stats = path.stat()
            revision.append([name, stats.st_dev, stats.st_ino, stats.st_size,
                             stats.st_mtime_ns, stats.st_ctime_ns])
    host = os.uname()
    return _cache_key([host.release, host.machine, str(source), revision])


def _model_directory(cache, source):
    revision = coreml_model_revision(source)
    return cache / revision if revision else None


@lru_cache(maxsize=2)
def _bridge(path):
    lib = ctypes.CDLL(str(path))
    address, string, size = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
    lib.tennis_coreml_open.argtypes = [string, string, address, size]
    lib.tennis_coreml_open.restype = address
    lib.tennis_coreml_describe.argtypes = [address, address, size, address, size]
    lib.tennis_coreml_describe.restype = ctypes.c_int
    lib.tennis_coreml_predict.argtypes = [address, address, size, address, size, address, size]
    lib.tennis_coreml_predict.restype = ctypes.c_int
    lib.tennis_coreml_close.argtypes = [address]
    lib.tennis_coreml_close.restype = None
    return lib


class CachedRGBModel:
    def __init__(self, bridge, compiled, units):
        self._bridge = _bridge(bridge)
        error = ctypes.create_string_buffer(512)
        self._handle = self._bridge.tennis_coreml_open(os.fsencode(compiled), units.encode(), error, len(error))
        if not self._handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        self.close = weakref.finalize(self, self._bridge.tennis_coreml_close, self._handle)
        description = ctypes.create_string_buffer(2048)
        try:
            if not self._bridge.tennis_coreml_describe(self._handle, description, len(description), error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            schema = json.loads(description.value)
            input_spec, output_spec = schema["input"], schema["output"]
            self.input_name = input_spec["name"]
            self.input_size = (input_spec["width"], input_spec["height"])
            self.output_name = output_spec["name"]
            self.output_shape = tuple(output_spec["shape"])
        except BaseException:
            self.close()
            raise

    def predict(self, inputs):
        if set(inputs) != {self.input_name}:
            raise ValueError("Cached RGB model expects one named RGB image")
        rgb = np.ascontiguousarray(inputs[self.input_name])
        width, height = self.input_size
        if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise ValueError("Image shape or dtype does not match the cached RGB model")
        output = np.empty(self.output_shape, dtype=np.float32)
        error = ctypes.create_string_buffer(512)
        if not self._bridge.tennis_coreml_predict(
            self._handle, rgb.ctypes.data, rgb.nbytes, output.ctypes.data, output.size, error, len(error)
        ):
            raise RuntimeError(error.value.decode(errors="replace"))
        return {self.output_name: output}


def load_local_coreml_model(source, units):
    units = _UNIT_NAMES.get(units.upper(), "ALL")
    if units in _NATIVE_UNITS and _supported_host():
        cache = _cache_directory()
        try:
            bridge = _bridge_path(cache)
            directory = _model_directory(cache, Path(source)) if bridge.is_file() else None
            if directory and (directory / f"{units}.ready").is_file():
                started = time.perf_counter()
                model = CachedRGBModel(bridge, directory / "model.mlmodelc", units)
                elapsed_ms = (time.perf_counter() - started) * 1000
                print(f"[Core ML] 已加载本地编译模型: {Path(source).name} | {units} | {elapsed_ms:.1f}ms")
                return model
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"[Core ML] 本地编译模型不可用: {exc}")

    import coremltools as ct

    return ct.models.MLModel(source, compute_units=getattr(ct.ComputeUnit, units))


def load_coreml_model(source, units):
    from resident_coreml import SOCKET_ENV, connect_resident_model

    socket_path = os.environ.get(SOCKET_ENV)
    if socket_path and units.upper() in {"ANE", "ALL"}:
        try:
            revision = coreml_model_revision(source)
        except OSError:
            revision = None
        if revision is not None:
            model = connect_resident_model(socket_path, revision, units.upper())
            if model is not None:
                print(f"[Core ML] 使用常驻模型: {Path(source).name} | {units.upper()}")
                return model
    return load_local_coreml_model(source, units)


def is_rgb_model(model):
    from resident_coreml import ResidentRGBModel

    return isinstance(model, (CachedRGBModel, ResidentRGBModel))


def _install_bridge(cache):
    import subprocess
    from tempfile import TemporaryDirectory

    bridge = _bridge_path(cache)
    if not bridge.is_file():
        with TemporaryDirectory(dir=cache) as work:
            candidate = Path(work) / bridge.name
            subprocess.run([
                "xcrun", "clang", "-O3", "-fobjc-arc", "-dynamiclib", "-mmacosx-version-min=13.0",
                "-framework", "Foundation", "-framework", "CoreML", "-framework", "CoreVideo",
                str(_SOURCE), "-o", str(candidate),
            ], check=True)
            os.replace(candidate, bridge)
    return bridge


def _install_model(cache, bridge, source, units):
    import subprocess
    from tempfile import TemporaryDirectory

    source = Path(source).resolve()
    directory = _model_directory(cache, source)
    if directory is None:
        raise FileNotFoundError(source)
    compiled = directory / "model.mlmodelc"
    ready = directory / f"{units}.ready"
    if not compiled.is_dir():
        with TemporaryDirectory(dir=cache) as work:
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(source), work], check=True)
            candidate = Path(work) / f"{source.stem}.mlmodelc"
            [metadata] = json.loads((candidate / "metadata.json").read_text())
            [image] = metadata["inputSchema"]
            if image.get("colorspace") != "RGB":
                raise ValueError(f"{source.name} must explicitly declare RGB")
            if _model_directory(cache, source) != directory:
                raise RuntimeError(f"{source.name} changed during compilation")
            directory.mkdir(exist_ok=True)
            try:
                os.rename(candidate, compiled)
            except OSError:
                if not compiled.is_dir():
                    raise
    model = CachedRGBModel(bridge, compiled, units)
    try:
        width, height = model.input_size
        values = model.predict({model.input_name: np.zeros((height, width, 3), dtype=np.uint8)})
        if not np.isfinite(values[model.output_name]).all():
            raise RuntimeError(f"{source.name} produced a nonfinite result during installation")
    finally:
        model.close()
    ready.touch()
    print(f"[Core ML] 已安装本地编译模型: {source.name} | {units}")


def main():
    import argparse

    import yaml

    from racket_model_profiles import EXPERIMENT_640_PATH

    parser = argparse.ArgumentParser(description="Install device-local Core ML inference assets")
    parser.add_argument("--config", default="configs/yolo26_tennis_config.yaml")
    args = parser.parse_args()
    if not _supported_host():
        parser.error("the native Core ML runtime requires Apple Silicon")
    config = yaml.safe_load(Path(args.config).read_text())
    detector = config["unified_detection"]
    if detector.get("compute_units") != "ANE" or config.get("pose_compute_units") != "ALL":
        parser.error("install with the detector set to ANE and pose set to ALL")
    cache = _cache_directory()
    cache.mkdir(parents=True, exist_ok=True)
    bridge = _install_bridge(cache)
    models = [(detector["model_path"], "CPU_AND_NE"), (config["yolo_pose_model_path"], "ALL")]
    models.extend((path, "ALL") for path in ("yolo26n-pose.mlpackage", "yolo26m-pose.mlpackage", EXPERIMENT_640_PATH)
                  if Path(path).exists())
    for path, units in dict.fromkeys(models):
        _install_model(cache, bridge, path, units)


if __name__ == "__main__":
    main()
