import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "bench"))

import accept_baseline  # noqa: E402
import bench_common as bc  # noqa: E402
import build_manifest  # noqa: E402
import build_reference  # noqa: E402
import compare_runs  # noqa: E402
import sweep  # noqa: E402
from pipeline import effective_config as ec  # noqa: E402

GATES = bc.read_json(ROOT / "benchmarks" / "gates.json")


class ManifestSelectionTests(unittest.TestCase):
    def test_even_selection_includes_single_clip_and_empty_pool(self):
        pool = ["first", "middle", "last"]
        self.assertEqual(build_manifest.pick_even(pool, 0), [])
        self.assertEqual(build_manifest.pick_even([], 1), [])
        self.assertEqual(build_manifest.pick_even(pool, 1), ["middle"])
        self.assertEqual(build_manifest.pick_even(pool, 2), ["first", "last"])


def make_event(eid, contact, ts, stroke="Forehand", validity="candidate", value=40.0):
    return {
        "event_id": eid, "start_frame": contact - 9, "contact_frame": contact, "peak_frame": contact + 5,
        "end_frame": contact + 30, "stroke_type": stroke, "contact_status": "candidate", "confidence": 0.9,
        "peak_energy": 500.0,
        "swing_validity": {"status": validity},
        "contact_recheck": {"status": "candidate"},
        "phase_timing": {"basis": "media_pts", "status": "reported_media_time",
                         "anchors": {"contact_frame": {"source_frame_id": contact, "timestamp_seconds": ts}}},
        "analysis_metrics": [{"key": "shoulder_turn_change", "value": value}],
    }


def analysis_of(*events):
    frames = {f for e in events for f in (e["start_frame"], e["contact_frame"], e["peak_frame"], e["end_frame"])}
    return {"schema_version": 1, "events": list(events),
            "frame_trace": [{"frame": f} for f in sorted(frames)]}


def reference_of(analysis):
    rows = bc.normalize_events(analysis)
    for row in rows:
        row.update(tier="frozen_output", reference_contact_frame=row["contact_frame"],
                   reference_contact_ts=row["contact_ts"])
    return {"fps_avg": 25.0, "events": rows}


class MatchTests(unittest.TestCase):
    def test_match_is_one_to_one_by_nearest_time(self):
        cand = [{"contact_frame": 10, "contact_ts": 0.40}, {"contact_frame": 50, "contact_ts": 2.0}]
        ref = [{"contact_frame": 11, "contact_ts": 0.44}, {"contact_frame": 90, "contact_ts": 3.6}]
        pairs, extra, missing = bc.match_events(cand, ref, 25.0, 0.5)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(extra[0]["contact_frame"], 50)
        self.assertEqual(missing[0]["contact_frame"], 90)

    def test_falls_back_to_frame_over_fps_when_no_pts(self):
        pairs, _, _ = bc.match_events([{"contact_frame": 25}], [{"contact_frame": 26}], 25.0, 0.5)
        self.assertAlmostEqual(pairs[0][2], 0.04)


class ContractTests(unittest.TestCase):
    def test_valid_analysis_has_no_violations(self):
        self.assertEqual(bc.contract_violations(analysis_of(make_event(1, 40, 1.6))), [])

    def test_out_of_order_anchor_is_reported(self):
        event = make_event(1, 40, 1.6)
        event["peak_frame"] = 999
        self.assertTrue(any("anchors out of order" in p or "not in frame_trace" in p
                            for p in bc.contract_violations(analysis_of(event))))

    def test_reported_time_without_timestamp_is_reported(self):
        event = make_event(1, 40, 1.6)
        event["phase_timing"]["anchors"] = {}
        self.assertTrue(any("missing qualified source PTS" in p for p in bc.contract_violations(analysis_of(event))))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.base = analysis_of(make_event(1, 40, 1.60), make_event(2, 120, 4.80))
        self.ref = reference_of(self.base)
        self.entry = {"id": "v1"}

    def run_gate(self, analysis):
        return compare_runs.compare_video(self.entry, self.ref, analysis, GATES)

    def test_identical_run_passes(self):
        result = self.run_gate(copy.deepcopy(self.base))
        self.assertEqual(result["hard"], [])
        self.assertEqual(result["soft"], [])

    def test_contact_shift_beyond_tolerance_blocks(self):
        shifted = copy.deepcopy(self.base)
        shifted["events"][0]["phase_timing"]["anchors"]["contact_frame"]["timestamp_seconds"] += 0.2
        gates = [h["gate"] for h in self.run_gate(shifted)["hard"]]
        self.assertIn("contact_tolerance", gates)

    def test_contact_shift_within_tolerance_passes(self):
        shifted = copy.deepcopy(self.base)
        shifted["events"][0]["phase_timing"]["anchors"]["contact_frame"]["timestamp_seconds"] += 0.04
        self.assertEqual(self.run_gate(shifted)["hard"], [])

    def test_missing_or_unqualified_candidate_pts_blocks(self):
        for timing in ({}, {"status": "unavailable"}, {"basis": "nominal_fps"}):
            with self.subTest(timing=timing):
                changed = copy.deepcopy(self.base)
                changed["events"][0]["phase_timing"] = timing
                result = self.run_gate(changed)
                self.assertIn("contract", [gate["gate"] for gate in result["hard"]])
                self.assertEqual([item["event_id"] for item in result["matched"]], [2])

    def test_invalid_reference_pts_blocks(self):
        for timestamp in (None, -1.0, float("nan"), True):
            with self.subTest(timestamp=timestamp):
                self.ref["events"][0]["reference_contact_ts"] = timestamp
                result = self.run_gate(self.base)
                self.assertTrue(result["hard"])
                self.assertEqual([item["event_id"] for item in result["matched"]], [2])

    def test_dropped_event_blocks_on_count_and_unmatched(self):
        gates = {h["gate"] for h in self.run_gate(analysis_of(self.base["events"][0]))["hard"]}
        self.assertTrue({"event_count", "unmatched_events"} <= gates)

    def test_metric_drift_warns_without_blocking(self):
        drifted = copy.deepcopy(self.base)
        drifted["events"][0]["analysis_metrics"][0]["value"] = 80.0
        result = self.run_gate(drifted)
        self.assertEqual(result["hard"], [])
        self.assertTrue(any(s["gate"] == "metric_drift" for s in result["soft"]))

    def test_stroke_flip_warns(self):
        flipped = copy.deepcopy(self.base)
        flipped["events"][1]["stroke_type"] = "Backhand"
        self.assertTrue(any(s["gate"] == "stroke_flip" for s in self.run_gate(flipped)["soft"]))

    def test_small_metric_change_under_floor_is_ignored(self):
        tiny = copy.deepcopy(self.base)
        tiny["events"][0]["analysis_metrics"][0]["value"] = 40.5
        self.assertEqual(self.run_gate(tiny)["soft"], [])


class SweepTests(unittest.TestCase):
    def test_grid_is_cartesian_product(self):
        grid = sweep.parse_grid(["a.b=1,2", "c=x,y"])
        self.assertEqual(len(grid), 4)
        self.assertIn(["a.b=2", "c=y"], grid)

    def test_bad_param_exits(self):
        with self.assertRaises(SystemExit):
            sweep.parse_grid(["novalue"])


class ReferenceLockTests(unittest.TestCase):
    def test_tamper_detected_and_skipped_when_clean(self):
        import build_reference as br
        from pipeline import effective_config as ec
        with tempfile.TemporaryDirectory() as tmp:
            original = bc.REFERENCE_DIR
            bc.REFERENCE_DIR = Path(tmp)
            try:
                ref = bc.write_json(Path(tmp) / "v1.json", {"x": 1})
                bc.write_json(Path(tmp) / "reference.lock.json", {"files": {"v1.json": ec.file_sha256(ref)}})
                self.assertEqual(br.verify_lock(), [])
                ref.write_text('{"x": 2}', encoding="utf-8")
                self.assertEqual(br.verify_lock(), ["v1.json"])
            finally:
                bc.REFERENCE_DIR = original


class BenchmarkWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        paths = mock.patch.multiple(bc, RUNS_DIR=root / "runs", REFERENCE_DIR=root / "ref",
                                    BASELINE_DIR=root / "baseline")
        paths.start()
        self.addCleanup(paths.stop)
        self.run_dir = bc.RUNS_DIR / "test-run"
        self.manifest = {"videos": [{"id": vid, "sha256": vid, "stream_id": vid, "fps": 25.0}
                                    for vid in ("v1", "v2")]}
        self.manifest_path = bc.write_json(root / "manifest.json", self.manifest)
        analysis = analysis_of(make_event(1, 40, 1.6), make_event(2, 120, 4.8), make_event(3, 200, 8.0))
        analysis["features"] = [
            {"frame_id": frame, "source_time": {
                "schema_version": "tennis.source-time.v1", "source_frame_id": frame,
                "source_kind": "video_file", "basis": "media_pts", "quality": "reported",
                "timestamp_seconds": ts,
            }}
            for frame, ts in ((41, 1.64), (121, 4.84))
        ]
        results = []
        for vid, payload in (("v1", analysis), ("v2", analysis_of())):
            events_path = Path("events") / f"{vid}.json"
            bc.write_json(self.run_dir / events_path, payload)
            results.append({"id": vid, "status": "ok", "events_file": str(events_path)})
        self.run_data = {"run_id": "test-run", "manifest_path": str(self.manifest_path),
                         "manifest_sha256": ec.file_sha256(self.manifest_path),
                         "effective_config_sha256": "test-config", "results": results}
        self.write_run()
        build_reference.main(["--run-id", "test-run"])
        self.lock_path = bc.REFERENCE_DIR / "reference.lock.json"

    def write_run(self, **changes):
        bc.write_json(self.run_dir / "run.json", {**self.run_data, **changes})

    def compare_run(self):
        return compare_runs.compare("test-run", compare_runs.DEFAULT_GATES)

    def test_compare_blocks_empty_partial_duplicate_and_truncated_runs(self):
        first = self.run_data["results"][0]
        for changes in ({"results": []}, {"results": [first]}, {"results": [first, first]}, {"max_frames": 60}):
            with self.subTest(changes=changes):
                self.write_run(**changes)
                self.assertEqual(self.compare_run()["verdict"], "BLOCK")

    def test_compare_requires_videos_in_the_frozen_reference(self):
        bc.write_json(self.manifest_path, {"videos": self.manifest["videos"][:1]})
        self.write_run(results=self.run_data["results"][:1], manifest_sha256=ec.file_sha256(self.manifest_path))
        self.assertEqual(self.compare_run()["verdict"], "BLOCK")

    def test_accept_blocks_incomplete_run_even_with_a_saved_pass(self):
        self.assertEqual(self.compare_run()["verdict"], "PASS")
        before = self.lock_path.read_bytes()
        self.write_run(results=[])
        with self.assertRaises(SystemExit):
            accept_baseline.main(["--run-id", "test-run", "--reason", "reviewed", "--confirm"])
        self.assertEqual(self.lock_path.read_bytes(), before)
        self.assertFalse((bc.BASELINE_DIR / "ACCEPTED.jsonl").exists())

    def test_accept_writes_audit_for_full_run(self):
        self.assertEqual(self.compare_run()["verdict"], "PASS")
        self.assertEqual(accept_baseline.main(["--run-id", "test-run", "--reason", "reviewed", "--confirm"]), 0)
        audit = bc.read_json(bc.BASELINE_DIR / "ACCEPTED.jsonl")
        self.assertEqual(audit["run_id"], "test-run")
        self.assertEqual(build_reference.verify_lock(), [])

    def test_reference_rebuild_blocks_partial_or_failed_runs_before_writing(self):
        paths = [self.lock_path, bc.REFERENCE_DIR / "v1.json", bc.REFERENCE_DIR / "CHANGELOG.jsonl"]
        before = [path.read_bytes() for path in paths]
        first, last = self.run_data["results"]
        for results in ([first], [first, {**last, "status": "failed"}]):
            with self.subTest(results=results):
                self.write_run(results=results)
                with self.assertRaises(SystemExit):
                    build_reference.main(["--run-id", "test-run", "--force"])
                self.assertEqual([path.read_bytes() for path in paths], before)

    def test_explicit_human_anchors_replace_old_tiers_and_keep_unedited_anchors(self):
        anchors = self.run_dir / "human.json"
        bc.write_json(anchors, {"v1": {"1": 40, "3": 200}})
        rebuild = ["--run-id", "test-run", "--force", "--human-anchors", str(anchors)]
        with mock.patch.object(build_reference, "llm_select_contacts", return_value={"chosen": {2: 120}}):
            build_reference.main([*rebuild, "--llm-review"])

        bc.write_json(anchors, {"v1": {"1": 41, "2": 121}})
        build_reference.main(rebuild)
        events = bc.read_json(bc.REFERENCE_DIR / "v1.json")["events"]
        self.assertEqual([(e["tier"], e["reference_contact_frame"], e["reference_contact_ts"]) for e in events],
                         [("human", 41, 1.64), ("human", 121, 4.84), ("human", 200, 8.0)])


if __name__ == "__main__":
    unittest.main()
