"""Panel-owned Core ML models served over a private local socket."""

import argparse
import json
import math
import os
import queue
import socket
import socketserver
import stat
import struct
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SOCKET_ENV = "TENNIS_RESIDENT_COREML_SOCKET"
READY_LINE = "TENNIS_RESIDENT_READY"
DEGRADED_LINE = "TENNIS_RESIDENT_DEGRADED"
_UNITS = {"ANE", "ALL"}
_MAX_HEADER = 4096
_MAX_TENSOR = 32 * 1024 * 1024
_HEADER_SIZE = struct.Struct("!I")
_WAIT_SECONDS = 60
_OK = b"\x00"
_ERROR = b"\x01"


def _read_into(stream, buffer, allow_eof=False):
    target = memoryview(buffer).cast("B")
    offset = 0
    while offset < len(target):
        count = stream.recv_into(target[offset:])
        if not count:
            if allow_eof and not offset:
                return False
            raise EOFError("Resident Core ML connection closed")
        offset += count
    return True


def _read_json(stream):
    prefix = bytearray(_HEADER_SIZE.size)
    _read_into(stream, prefix)
    length, = _HEADER_SIZE.unpack(prefix)
    if not 0 < length <= _MAX_HEADER:
        raise ValueError("Invalid resident Core ML header length")
    payload = bytearray(length)
    _read_into(stream, payload)
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("Invalid resident Core ML header")
    return value


def _send_json(stream, value):
    payload = json.dumps(value, separators=(",", ":")).encode()
    if len(payload) > _MAX_HEADER:
        raise ValueError("Resident Core ML header is too large")
    stream.sendall(_HEADER_SIZE.pack(len(payload)) + payload)


@dataclass(frozen=True)
class ModelSchema:
    input_name: str
    input_size: tuple
    output_name: str
    output_shape: tuple

    def __post_init__(self):
        if not _valid_name(self.input_name) or not _valid_name(self.output_name):
            raise ValueError("Invalid resident Core ML feature name")
        if len(self.input_size) != 2 or not 1 <= len(self.output_shape) <= 8:
            raise ValueError("Invalid resident Core ML tensor rank")
        if any(type(n) is not int or n < 1 for n in (*self.input_size, *self.output_shape)):
            raise ValueError("Invalid resident Core ML tensor dimension")
        if math.prod(self.input_size) * 3 > _MAX_TENSOR or math.prod(self.output_shape) * 4 > _MAX_TENSOR:
            raise ValueError("Resident Core ML tensor exceeds its size limit")

    def as_header(self):
        return {
            "input_name": self.input_name,
            "input_size": self.input_size,
            "output_name": self.output_name,
            "output_shape": self.output_shape,
        }


def _valid_name(name):
    return isinstance(name, str) and 0 < len(name) <= 256


def _stock_schema(model):
    from coremltools import proto

    description = model.get_spec().description
    if len(description.input) != 1 or len(description.output) != 1:
        raise ValueError("Resident Core ML requires one image and one tensor output")
    image_feature = description.input[0]
    tensor_feature = description.output[0]
    if (image_feature.type.WhichOneof("Type") != "imageType"
            or tensor_feature.type.WhichOneof("Type") != "multiArrayType"):
        raise ValueError("Resident Core ML requires an RGB image and a float32 output")
    image = image_feature.type.imageType
    tensor = tensor_feature.type.multiArrayType
    if (image.colorSpace != proto.FeatureTypes_pb2.ImageFeatureType.RGB
            or image.WhichOneof("SizeFlexibility") is not None
            or tensor.dataType != proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
            or tensor.WhichOneof("ShapeFlexibility") is not None):
        raise ValueError("Resident Core ML requires fixed-size RGB and float32 tensors")
    return ModelSchema(image_feature.name, (image.width, image.height), tensor_feature.name, tuple(tensor.shape))


class _ModelReplica:
    def __init__(self, model):
        self.model = model
        self.stock = hasattr(model, "get_spec")
        if self.stock:
            self.schema = _stock_schema(model)
        else:
            self.schema = ModelSchema(model.input_name, model.input_size, model.output_name, model.output_shape)

    def predict(self, rgb):
        if self.stock:
            from PIL import Image

            image = Image.fromarray(rgb)
        else:
            image = rgb
        value = self.model.predict({self.schema.input_name: image})[self.schema.output_name]
        result = np.asarray(value)
        if result.shape != self.schema.output_shape or result.dtype != np.float32:
            raise ValueError("Resident Core ML output does not match the negotiated schema")
        return np.ascontiguousarray(result)


class ModelPool:
    def __init__(self, models):
        replicas = [_ModelReplica(model) for model in models]
        self.schema = replicas[0].schema
        self.available = queue.Queue()
        width, height = self.schema.input_size
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for replica in replicas:
            if replica.schema != self.schema:
                raise ValueError("Resident Core ML replicas have different schemas")
            if not np.isfinite(replica.predict(image)).all():
                raise ValueError("Resident Core ML warm-up returned nonfinite values")
            self.available.put(replica)

    def predict(self, rgb):
        replica = self.available.get(timeout=_WAIT_SECONDS)
        try:
            return replica.predict(rgb)
        finally:
            self.available.put(replica)


class ResidentRGBModel:
    """Same RGB prediction contract as a locally loaded Core ML model."""

    def __init__(self, stream, schema):
        self.input_name = schema.input_name
        self.input_size = schema.input_size
        self.output_name = schema.output_name
        self.output_shape = schema.output_shape
        self._stream = stream
        self._lock = threading.Lock()
        self.close = weakref.finalize(self, stream.close)

    def predict(self, inputs):
        if set(inputs) != {self.input_name}:
            raise ValueError("Resident Core ML expects one named RGB image")
        rgb = np.ascontiguousarray(inputs[self.input_name])
        width, height = self.input_size
        if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise ValueError("Image shape or dtype does not match the resident Core ML model")
        output = np.empty(self.output_shape, dtype=np.float32)
        with self._lock:
            try:
                self._stream.sendall(memoryview(rgb).cast("B"))
                if self._stream.recv(1) != _OK:
                    raise RuntimeError("Resident Core ML prediction failed")
                _read_into(self._stream, output)
            except (EOFError, OSError) as exc:
                self.close()
                raise RuntimeError("Resident Core ML inference connection failed") from exc
            except RuntimeError:
                self.close()
                raise
        return {self.output_name: output}


def connect_resident_model(socket_path, revision, units):
    if not isinstance(revision, str) or not revision or units not in _UNITS:
        return None
    stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        stream.settimeout(1.0)
        stream.connect(os.fspath(socket_path))
        _send_json(stream, {"revision": revision, "units": units})
        values = _read_json(stream)
        schema = ModelSchema(
            values["input_name"], tuple(values["input_size"]),
            values["output_name"], tuple(values["output_shape"]),
        )
        stream.settimeout(_WAIT_SECONDS)
        return ResidentRGBModel(stream, schema)
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        stream.close()
        return None


class _ModelRequest(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            self._serve()
        except (EOFError, OSError, ValueError):
            return

    def _serve(self):
        stream = self.request
        stream.settimeout(2.0)
        metadata = _read_json(stream)
        revision, units = metadata.get("revision"), metadata.get("units")
        if not isinstance(revision, str) or not isinstance(units, str):
            return
        model = self.server.models.get((revision, units))
        if model is None:
            return
        _send_json(stream, model.schema.as_header())
        width, height = model.schema.input_size
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        stream.settimeout(None)
        while _read_into(stream, rgb, allow_eof=True):
            try:
                output = model.predict(rgb)
            except Exception:
                stream.sendall(_ERROR)
                return
            stream.sendall(_OK)
            stream.sendall(memoryview(output).cast("B"))


class ResidentServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, address, models):
        path = Path(address)
        permissions = path.parent.stat()
        if permissions.st_uid != os.getuid() or permissions.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PermissionError("Resident Core ML socket requires a private owner-only directory")
        self.models = models
        self._capacity = threading.BoundedSemaphore(16)
        super().__init__(os.fspath(path), _ModelRequest)
        path.chmod(0o600)

    def process_request(self, request, client_address):
        if not self._capacity.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._capacity.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._capacity.release()


def load_model_pools(specifications, model_revision, load_model):
    pools = {}
    all_loaded = True
    for source, units, copies in specifications:
        try:
            revision = model_revision(source)
            if revision is None:
                raise ValueError("Core ML asset is missing")
            pool = ModelPool([load_model(source, units) for _ in range(copies)])
            if model_revision(source) != revision:
                raise ValueError("Core ML asset changed during model startup")
            pools[(revision, units)] = pool
            print(f"[Resident Core ML] {Path(source).name} | {units} | {copies} ready")
        except Exception as exc:
            all_loaded = False
            print(f"[Resident Core ML] {Path(source).name} unavailable ({exc.__class__.__name__})", file=sys.stderr)
    return pools, all_loaded


def main(argv=None):
    from coreml_rgb_runtime import coreml_model_revision, load_local_coreml_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--model", action="append", nargs=3, metavar=("SOURCE", "UNITS", "COPIES"), required=True)
    args = parser.parse_args(argv)
    specifications = []
    for source, units, copies in args.model:
        try:
            count = int(copies)
        except ValueError:
            parser.error("invalid Core ML replica count")
        if units not in _UNITS or not 1 <= count <= 2:
            parser.error("resident Core ML model requires ANE or ALL and one or two replicas")
        specifications.append((source, units, count))

    state = {}

    parent_pipe = sys.stdin.fileno()

    def wait_for_parent():
        while os.read(parent_pipe, 4096):
            pass
        server = state.get("server")
        if server is None:
            os._exit(0)  # The parent shut down during native model initialization.
        server.shutdown()

    threading.Thread(target=wait_for_parent, daemon=True).start()
    models, all_loaded = load_model_pools(specifications, coreml_model_revision, load_local_coreml_model)
    if not models:
        return 1
    with ResidentServer(args.socket, models) as server:
        state["server"] = server
        try:
            print(READY_LINE if all_loaded else DEGRADED_LINE, flush=True)
            server.serve_forever(poll_interval=0.1)
        finally:
            args.socket.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
