"""Verify frozen camera selection and the provenance emitted by benchmark runs."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from camera_geometry import applied_camera_geometry
from dual_view_manager import DualViewManager
from ground_reference import GroundReference
from pipeline import effective_config as ec
from roi_stream_config import resolve_roi_stream_profile
from scripts.bench import benchmark_geometry as geometry, run_benchmark
from test_ground_reference import calibration


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "benchmarks/manifest.json"


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.video = self.manifest["videos"][0]
        self.live = ec.load_yaml(ROOT / "configs/yolo26_tennis_config.yaml")

    def test_frozen_geometry_ignores_live_paths_and_roi_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            self.live["roi_settings"].update(roi_config_path="absent", enabled=False)
            self.live["algo2_dual_view"] = {"config_path": "absent"}
            self.live["ground_reference"] = {"calibration": {"unexpected": "live-only"}}
            settings, _ = geometry.load_pinned_geometry(MANIFEST, self.manifest)
            record = geometry.prepare_geometry(self.live, MANIFEST, self.manifest, Path(temp), False)
            snapshot = geometry.expected_geometry(self.video, self.live)
            self.assertEqual(record["mode"], "pinned")
            self.assertEqual(record["roi_settings"], settings)
            self.assertEqual(snapshot["status"], "resolved")
            self.assertEqual(snapshot["stream_id"], "court01-main")
            self.assertEqual(snapshot["frame_size"], [2560, 1440])
            self.assertEqual(snapshot["roi"]["points_px"][0], [562, 526])
            self.assertTrue(snapshot["dual_view"]["mirror_view"]["horizontal_flip"])
            self.assertIsNone(snapshot["ground_reference"])
            geometry.verify_run_geometry(Path(temp), {"geometry_inputs": record})
            (Path(temp) / "geometry/roi.yaml").write_text("{}")
            with self.assertRaisesRegex(ValueError, "does not match"):
                geometry.verify_run_geometry(Path(temp), {"geometry_inputs": record})

    def test_manifest_rejects_wrong_hash_or_camera_identity(self):
        self.manifest["geometry"]["roi"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            geometry.load_pinned_geometry(MANIFEST, self.manifest)
        self.manifest = json.loads(MANIFEST.read_text())
        self.manifest["videos"][0]["stream_id"] = "unknown-camera"
        with self.assertRaisesRegex(ValueError, "missing for"):
            geometry.load_pinned_geometry(MANIFEST, self.manifest)

    def test_experiment_is_credential_free_and_does_not_reuse_frozen_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pinned = copy.deepcopy(self.live)
            geometry.prepare_geometry(pinned, MANIFEST, self.manifest, root / "frozen", False)
            old = geometry.expected_geometry(self.video, pinned)
            roi = yaml.safe_load(Path(pinned["roi_settings"]["roi_config_path"]).read_text())
            candidate = roi["streams"][0]
            candidate["stream_source"] = "rtsp://user:password@camera/private?token=secret"
            candidate["front_view"]["api_key"] = "another-secret"
            candidate["roi_points"][0][0] += 20
            source = root / "private.yml"
            source.write_text(yaml.safe_dump(roi))
            self.live["roi_settings"]["roi_config_path"] = str(source)
            record = geometry.prepare_geometry(self.live, MANIFEST, self.manifest, root / "trial", True)
            published = (root / "trial/geometry/roi.yaml").read_text()
            self.assertEqual(record["mode"], "experiment")
            self.assertNotIn("password", published)
            self.assertNotIn("secret", published)
            self.assertNotEqual(geometry.expected_geometry(self.video, self.live)["sha256"], old["sha256"])

    def test_actual_run_records_and_verifies_reported_geometry(self):
        def simulate_video(_path, *, config_path, output_dir, **_kwargs):
            config = ec.load_yaml(config_path)
            observed = geometry.expected_geometry(self.video, config)
            if change_geometry:
                observed["stream_id"] = "wrong-camera"
            target = output_dir / "staged.json"
            target.write_text(json.dumps({"session": {"camera_geometry": observed}, "events": []}))
            return SimpleNamespace(target_json=target, status="ok", error=None, events_count=0, elapsed_s=0)

        with tempfile.TemporaryDirectory() as temp:
            runner = SimpleNamespace(process_video=simulate_video)
            argv = ["--only", self.video["id"], "--skip-verify", "--python", "/fake/python"]
            parser = run_benchmark.build_parser()
            with patch.object(run_benchmark, "RUNS_DIR", Path(temp)), patch.object(
                run_benchmark, "load_batch_module", return_value=runner,
            ):
                change_geometry = False
                run = run_benchmark.run_benchmark(parser.parse_args(["--run-id", "verified", *argv]))
                result = run["results"][0]
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["geometry_sha256"], result["expected_geometry_sha256"])
                change_geometry = True
                run = run_benchmark.run_benchmark(parser.parse_args(["--run-id", "bad", *argv]))
                self.assertEqual(run["results"][0]["status"], "failed")
                self.assertIsNone(run["results"][0]["events_file"])

    def test_same_camera_digest_does_not_depend_on_ground_source_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            geometry.prepare_geometry(self.live, MANIFEST, self.manifest, Path(temp), False)
            profile = resolve_roi_stream_profile(self.live, "test.mp4", (600, 540), self.video["stream_id"])
            manager = DualViewManager(config_path=self.live["algo2_dual_view"]["config_path"],
                                      stream_profile=profile)
            doc = calibration()
            ground_a = GroundReference(doc, doc["binding"], (600, 540))
            doc["binding"]["source_id"] = "b" * 64
            ground_b = GroundReference(doc, doc["binding"], (600, 540))
            snap_a = applied_camera_geometry(profile, self.live, manager, ground_a)
            snap_b = applied_camera_geometry(profile, self.live, manager, ground_b)
            self.assertNotEqual(ground_a.calibration["calibration_id"], ground_b.calibration["calibration_id"])
            self.assertEqual(snap_a["sha256"], snap_b["sha256"])
            self.assertEqual(snap_a["ground_reference"]["views"]["front"]["points_px"],
                             ground_a.calibration["views"]["front"]["points"])
            self.assertNotIn("source_id", json.dumps(snap_b))

    def test_unmapped_source_records_default_geometry_as_unresolved(self):
        with tempfile.TemporaryDirectory() as temp:
            geometry.prepare_geometry(self.live, MANIFEST, self.manifest, Path(temp), False)
            profile = resolve_roi_stream_profile(self.live, "unmapped.mp4", (2560, 1440))
            snapshot = applied_camera_geometry(profile, self.live)
            self.assertTrue(snapshot["roi"]["enabled"])
            self.assertEqual(snapshot["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
