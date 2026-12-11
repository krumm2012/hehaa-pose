import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from pipeline import effective_config as ec
from pipeline.cli import main_cli


class EffectiveConfigTests(unittest.TestCase):
    def test_deep_merge_recurses_and_replaces_non_dicts(self):
        base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
        merged = ec.deep_merge(base, {"a": {"y": [9]}, "c": 3})
        self.assertEqual(merged, {"a": {"x": 1, "y": [9]}, "b": 1, "c": 3})
        self.assertEqual(base["a"]["y"], [1, 2])  # input not mutated

    def test_parse_override_nested_and_typed(self):
        self.assertEqual(
            ec.parse_override("unified_detection.ball_confidence_threshold=0.62"),
            {"unified_detection": {"ball_confidence_threshold": 0.62}},
        )
        self.assertEqual(ec.parse_override("a.b=true"), {"a": {"b": True}})
        with self.assertRaises(ValueError):
            ec.parse_override("novalue")

    def test_canonical_hash_is_order_independent(self):
        self.assertEqual(ec.canonical_sha256({"a": 1, "b": 2}), ec.canonical_sha256({"b": 2, "a": 1}))
        self.assertNotEqual(ec.canonical_sha256({"a": 1}), ec.canonical_sha256({"a": 2}))

    def test_record_contains_hashes_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text("k: 1\nn: {m: 2}\n", encoding="utf-8")
            overlay = Path(tmp) / "ov.yaml"
            overlay.write_text("n: {m: 3}\n", encoding="utf-8")
            config = ec.apply_overrides(ec.load_effective(base, [overlay]), ["k=5"])
            record = ec.build_record(config, base_path=base, overlays=[overlay], overrides=["k=5"], argv=["x"])
            self.assertEqual(record["config"], {"k": 5, "n": {"m": 3}})
            self.assertEqual(record["effective_config_sha256"], ec.canonical_sha256(config))
            self.assertEqual(record["base_config"]["sha256"], ec.file_sha256(base))
            out = ec.write_record(Path(tmp) / "sub" / "effective_config.json", record)
            self.assertEqual(json.loads(out.read_text())["schema"], ec.SCHEMA)


class CliEffectiveConfigTests(unittest.TestCase):
    def test_cli_uses_effective_input_when_base_config_omits_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text("{}\n", encoding="utf-8")
            overlay = Path(tmp) / "overlay.yaml"
            overlay.write_text("video_input_path: overlay.mp4\n", encoding="utf-8")
            cases = [([], "data/16.10.mp4"),
                     (["--config-overlay", str(overlay)], "overlay.mp4"),
                     (["--set", "video_input_path=override.mp4"], "override.mp4"),
                     (["--config-overlay", str(overlay), "--input", "explicit.mp4"], "explicit.mp4")]
            for cli_args, expected in cases:
                with self.subTest(cli_args=cli_args):
                    pipeline_class = mock.Mock()
                    main_cli(["--config", str(base), *cli_args], pipeline_cls=pipeline_class)
                    args, kwargs = pipeline_class.call_args
                    config = ec.load_yaml(args[0])
                    self.assertEqual(kwargs["input_path"] or config["video_input_path"], expected)

    @mock.patch("main_pipe.MultiprocessPipeline")
    def test_cli_merges_overlay_and_writes_record(self, pipeline_class):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text("video_input_path: a.mp4\nthr: 0.7\n", encoding="utf-8")
            overlay = Path(tmp) / "ov.yaml"
            overlay.write_text("thr: 0.6\n", encoding="utf-8")
            out_json = Path(tmp) / "out" / "x_swing_events.json"
            seen = {}

            def capture(config_path, **kwargs):
                seen["cfg"] = yaml.safe_load(Path(config_path).read_text())
                return mock.Mock(run=mock.Mock())

            pipeline_class.side_effect = capture
            main_cli(["--config", str(base), "--config-overlay", str(overlay), "--set", "thr=0.5",
                      "--swing-output-json", str(out_json)])
            self.assertEqual(seen["cfg"]["thr"], 0.5)
            record = json.loads((out_json.parent / "effective_config.json").read_text())
            self.assertEqual(record["config"]["thr"], 0.5)
            self.assertEqual(record["overrides"], ["thr=0.5"])

    @mock.patch("main_pipe.MultiprocessPipeline")
    def test_cli_without_overlays_passes_original_path(self, pipeline_class):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text("video_input_path: a.mp4\n", encoding="utf-8")
            main_cli(["--config", str(base)])
            self.assertEqual(pipeline_class.call_args.args[0], str(base))


if __name__ == "__main__":
    unittest.main()
