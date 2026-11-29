import json
import tempfile
import unittest
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

from manual_review_workflow import (
    auto_calibrate_manual_review,
    discover_session_paths,
    process_manual_review,
)
from test_auto_calibrate_manual_review import _frame


def _event(event_id=1, start=8, contact=30, end=55, **fields):
    return {
        "event_id": event_id,
        "start_frame": start,
        "contact_frame": contact,
        "peak_frame": contact,
        "end_frame": end,
        "stroke_type": "Forehand",
        "confidence": 0.92,
        "peak_energy": 0.0,
        **fields,
    }


def _frames(*, shift=0, step=24, ball_at=(), fps=25):
    for relative in range(64):
        fid = shift + relative
        x = 300 + step * min(max(relative - 19, 0), 17)
        ball = [x + 10, 260] if relative in ball_at else None
        racket = [x - 20, 230, x + 40, 290]
        frame = _frame(fid, x, 260, ball=ball, racket=racket)
        frame["source_time"] = {
            "schema_version": "tennis.source-time.v1",
            "source_kind": "video_file",
            "source_frame_id": fid,
            "timestamp_seconds": fid / fps,
            "basis": "media_pts",
            "quality": "reported",
        }
        yield frame


def _by_source(result, event_id=1):
    return next(row for row in result["annotations"]["events"] if row["source_event_id"] == event_id)


def _completion(reviews):
    return {"choices": [{"message": {"content": json.dumps({"reviews": reviews})}}]}


class ManualReviewProperties(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (root / "demo_swing_events.json").touch()
        (root / "demo_frames.jsonl").touch()
        (root / "demo_swing_report.html").touch()
        self.paths = discover_session_paths(root)
        self.config = root / "config" / "review.yaml"
        self.config.parent.mkdir()
        self.config.write_text(json.dumps({"manual_review": {"llm": {
            "model": "property-review-model",
            "base_url": "https://provider.example.test/v1",
            "api_key_env": "TENNIS_PROPERTY_TEST_KEY",
            "timeout_seconds": 3.5,
        }}}), encoding="utf-8")
        stack.enter_context(patch.dict("os.environ", {"TENNIS_PROPERTY_TEST_KEY": "synthetic-test-key"}))
        self.provider = stack.enter_context(patch("manual_review_llm.UrllibDeepSeekTransport.complete"))

    def _write_session(self, events, frames):
        self.paths["events"].write_text(json.dumps({"events": events}), encoding="utf-8")
        self.paths["frames"].write_text("".join(f"{json.dumps(frame)}\n" for frame in frames), encoding="utf-8")

    def _save(self, *rows):
        self.paths["annotations"].write_text(json.dumps({"events": rows}), encoding="utf-8")

    def _calibrate(self, **payload):
        return auto_calibrate_manual_review(self.paths, payload, config_path=self.config)

    def _assert_contact_unavailable(self, result):
        row = _by_source(result)
        self.assertIsNone(row["frames"]["contact"])
        self.assertTrue(row["needs_review"])
        self.assertIn("contact_timing", row["issue_tags"])
        self.assertIn("contact_anchor_unavailable", result["item_diffs"]["1"]["review_reasons"])

    def test_supported_anchor_survives_trimming_on_either_side(self):
        for shift, relative_anchor in product((0, 73), (8, 10, 53, 55)):
            with self.subTest(shift=shift, relative_anchor=relative_anchor):
                anchor = shift + relative_anchor
                event = _event(start=shift + 8, contact=anchor, end=shift + 55)
                self._write_session([event], _frames(shift=shift, ball_at=(30,)))
                control = self._calibrate()
                control_frames = _by_source(control)["frames"]
                self._assert_contact_unavailable(control)
                self.assertTrue(anchor < control_frames["start"] or anchor > control_frames["end"])

                self._write_session([event], _frames(shift=shift, ball_at=(relative_anchor, 30)))
                supported = _by_source(self._calibrate())["frames"]
                self.assertEqual(supported["contact"], anchor)
                self.assertLessEqual(supported["start"], anchor)
                self.assertLessEqual(anchor, supported["end"])
                if anchor < control_frames["start"]:
                    self.assertLess(supported["end"], event["end_frame"])
                else:
                    self.assertGreater(supported["start"], event["start_frame"])

    def test_absent_contact_evidence_never_borrows_an_observed_neighbor(self):
        for anchor, gap in product((25, 28, 32), ("single_frame", "journal_missing")):
            with self.subTest(anchor=anchor, gap=gap):
                self.provider.reset_mock()
                event = _event(contact=anchor, stroke_type="Backhand", confidence=0.4)
                frames = list(_frames(ball_at=(anchor - 1, anchor, anchor + 1)))
                self._write_session([event], frames)
                self.assertEqual(_by_source(self._calibrate())["frames"]["contact"], anchor)

                if gap == "single_frame":
                    self._write_session([event], (frame for frame in frames if frame["frame_id"] != anchor))
                else:
                    self.paths["frames"].unlink()
                result = self._calibrate(use_llm=True)
                self._assert_contact_unavailable(result)
                self.assertEqual(result["llm_review"]["status"], "no_candidates")
                self.provider.assert_not_called()

    def test_missing_model_frame_declarations_stay_blank(self):
        for field, representation in product(("start", "contact", "end"), ("top_level", "legacy")):
            with self.subTest(field=field, representation=representation):
                self.provider.reset_mock()
                event = _event(stroke_type="Backhand", confidence=0.4)
                if representation == "legacy":
                    event["frames"] = {name: event.pop(f"{name}_frame") for name in ("start", "contact", "end")}
                    event["frames"][field] = None
                else:
                    event[f"{field}_frame"] = None
                self._write_session([event], _frames(ball_at=(25, 30, 33)))

                result = self._calibrate(use_llm=True)
                self.assertIsNone(_by_source(result)["frames"][field])
                self.assertTrue(_by_source(result)["needs_review"])
                self.assertIn("missing_source_anchor", result["item_diffs"]["1"]["review_reasons"])
                self.assertEqual(result["llm_review"]["status"], "no_candidates")
                self.provider.assert_not_called()

    def test_partial_neighbor_boundary_rules_apply_to_saved_and_current_drafts(self):
        for side, location, shape, delta in product(
            ("previous", "next"), ("saved", "current"), ("nested", "top_level", "null_contact"), (-2, 0, 2),
        ):
            with self.subTest(side=side, location=location, shape=shape, delta=delta):
                self.paths["annotations"].unlink(missing_ok=True)
                target = _event()
                neighbor = _event(99, 0, 3, 6) if side == "previous" else _event(99, 57, 59, 62)
                boundary_name = "end" if side == "previous" else "start"
                boundary = target["contact_frame"] + delta
                protected = {"source_event_id": 99, "annotation_origin": "human"}
                if shape == "top_level":
                    protected[f"{boundary_name}_frame"] = boundary
                else:
                    protected["frames"] = {boundary_name: boundary}
                    if shape == "null_contact":
                        protected["frames"]["contact"] = None
                self._write_session([target, neighbor], _frames(ball_at=(27, 30, 33)))

                if location == "saved":
                    self._save(protected)
                    result = self._calibrate()
                else:
                    result = self._calibrate(current_annotations={"events": [protected]})
                self.assertEqual(_by_source(result, 99), protected)
                frames = _by_source(result)["frames"]
                if side == "previous":
                    self.assertGreater(frames["start"], boundary)
                else:
                    self.assertLess(frames["end"], boundary)
                if (side == "previous" and delta < 0) or (side == "next" and delta > 0):
                    self.assertEqual(frames["contact"], target["contact_frame"])
                else:
                    self._assert_contact_unavailable(result)

    def test_human_choices_win_over_automatic_suggestions(self):
        self._write_session([_event()], _frames(ball_at=(30,)))
        for decision, origin in product((False, True), ("human", "legacy", "explicit", "model_prefill", "auto_calibration")):
            with self.subTest(decision=decision, origin=origin):
                saved = {
                    "source_event_id": 1,
                    "annotation_origin": "human",
                    "actual_stroke_type": "Serve",
                    "note": "saved decision",
                    "valid_hit": not decision,
                    "needs_review": decision,
                    "contact_review": "unreviewed" if decision else "confirmed",
                    "frames": {"start": 18, "contact": 24, "end": 40},
                }
                current = {**saved, "note": "current decision", "actual_stroke_type": "Volley", "valid_hit": decision}
                if origin == "legacy":
                    current.pop("annotation_origin")
                else:
                    current["annotation_origin"] = "model_prefill" if origin == "explicit" else origin
                self._save(saved)
                payload = {"current_annotations": {"events": [current]}}
                if origin == "explicit":
                    payload["edited_event_ids"] = [1]

                result = self._calibrate(use_llm=True, **payload)
                expected = saved if origin in ("model_prefill", "auto_calibration") else current
                self.assertEqual(_by_source(result), {**expected, "annotation_origin": "human"})
                self.assertEqual(result["summary"]["preserved_manual_count"], 1)
                self.assertEqual(result["summary"]["pending_review_count"], int(decision))
                self.assertEqual(result["llm_review"]["status"], "no_candidates")
                self.provider.assert_not_called()

    def test_motion_without_ball_separates_strong_swings_from_noise(self):
        for fps, step in product((25, 50), (0, 2, 18, 26)):
            with self.subTest(fps=fps, step=step):
                self._write_session([_event()], _frames(step=step, fps=fps))
                result = self._calibrate()
                row, diff = _by_source(result), result["item_diffs"]["1"]
                strong = step >= 18
                self.assertEqual(row["valid_hit"], strong)
                self.assertEqual(row["count_correct"], strong)
                self.assertTrue(row["needs_review"])
                self.assertFalse(diff["has_ball_evidence"])
                self.assertIn("missing_ball_evidence", diff["review_reasons"])
                if strong:
                    self.assertGreater(diff["peak_energy"], 12)
                else:
                    self.assertLess(diff["peak_energy"], 8.5)

    def test_clear_automatic_draft_requires_human_timeline_confirmation(self):
        for contact in (25, 30, 32):
            with self.subTest(contact=contact):
                self._write_session([_event(contact=contact)], _frames(ball_at=(contact,)))
                result = self._calibrate(current_annotations={"timeline_review_complete": True, "events": []})
                draft = result["annotations"]
                self.assertEqual(result["summary"]["pending_review_count"], 0)
                self.assertFalse(draft["timeline_review_complete"])
                self.paths["manual_events"].unlink(missing_ok=True)
                state = process_manual_review(self.paths, draft)
                summary = state["evaluation"]["summary"]
                self.assertTrue(summary["provisional"])
                self.assertFalse(summary["metrics_finalized"])
                self.assertIn("timeline_review_incomplete", summary["provisional_reasons"])
                self.assertIsNone(summary["precision"])
                self.assertFalse(self.paths["manual_events"].exists())
                final = process_manual_review(self.paths, {**draft, "timeline_review_complete": True})
                self.assertTrue(final["evaluation"]["summary"]["metrics_finalized"])
                self.assertTrue(self.paths["manual_events"].exists())

    def test_provider_gets_only_bounded_candidates_and_cannot_move_supported_anchor(self):
        alternatives = (20, 25, 27, 28, 32, 34, 35, 40)
        for shift, supported in product((0, 118), (False, True)):
            with self.subTest(shift=shift, supported=supported):
                event = _event(417, shift + 8, shift + 30, shift + 55, stroke_type="Backhand", confidence=0.4)
                ball_at = (*alternatives, 30) if supported else alternatives
                self._write_session([event], _frames(shift=shift, ball_at=ball_at))
                local = _by_source(self._calibrate(), 417)
                selected = ["stroke:1"] if supported else ["stroke:1", "contact:1"]
                self.provider.return_value = _completion([{"event_id": 1, "candidate_ids": selected}])
                result = self._calibrate(use_llm=True, current_annotations={"events": [{
                    "source_event_id": 417, "annotation_origin": "model_prefill", "note": "private editor text",
                }]})

                kwargs = self.provider.call_args.kwargs
                self.assertEqual(kwargs["base_url"], "https://provider.example.test/v1")
                self.assertEqual(kwargs["timeout"], 3.5)
                content = kwargs["payload"]["messages"][-1]["content"]
                self.assertNotIn("private editor text", content)
                self.assertNotIn(self.paths["events"].name, content)
                case, = json.loads(content)["cases"]
                self.assertEqual(case["event_id"], 1)
                choices = case["choices"]
                contacts = [choice for choice in choices.values() if choice["field"] == "contact"]
                expected_contact = local["frames"]["contact"]
                if supported:
                    self.assertEqual(contacts, [])
                    self.assertEqual(expected_contact, shift + 30)
                else:
                    self.assertEqual(len(contacts), 3)
                    draft_contact = local["frames"]["contact"]
                    for choice in contacts:
                        self.assertNotIn("value", choice)
                        offset = choice["evidence"]["offset_from_draft_contact"]
                        self.assertNotEqual(offset, 0)
                        source = draft_contact + offset
                        self.assertIn(source - shift, alternatives)
                        self.assertLessEqual(abs(source - (shift + 30)), 8)
                        self.assertLessEqual(local["frames"]["start"], source)
                        self.assertLessEqual(source, local["frames"]["end"])
                    expected_contact += choices["contact:1"]["evidence"]["offset_from_draft_contact"]

                row = _by_source(result, 417)
                self.assertEqual(row["actual_stroke_type"], "Forehand")
                self.assertEqual(row["frames"]["contact"], expected_contact)
                self.assertEqual(row["llm_suggestion"]["model"], "property-review-model")
                self.assertEqual(row["contact_review"], "unreviewed")
                self.assertTrue(row["needs_review"])
                self.assertFalse(result["annotations"]["timeline_review_complete"])
                self.assertFalse(self.paths["annotations"].exists())

    def test_invalid_provider_selections_leave_rule_draft_unchanged(self):
        self._write_session([_event(417, stroke_type="Backhand", confidence=0.4)], _frames(ball_at=(25, 27, 32, 35)))
        local = self._calibrate()
        for event_id, ids in (
            (417, ["stroke:1"]), (True, ["stroke:1"]), (1, ["contact:99"]),
            (1, ["stroke:1", "contact:99"]), (1, ["contact:1", "contact:2"]), (1, ["stroke:1", "stroke:1"]),
        ):
            with self.subTest(event_id=event_id, ids=ids):
                self.provider.return_value = _completion([{"event_id": event_id, "candidate_ids": ids}])
                result = self._calibrate(use_llm=True)
                self.assertEqual(result["llm_review"]["status"], "invalid_response")
                self.assertEqual(result["llm_review"]["applied_count"], 0)
                self.assertEqual(result["annotations"], local["annotations"])
                self.assertEqual(result["item_diffs"], local["item_diffs"])

    def test_provider_result_is_discarded_if_a_session_source_changes(self):
        events = [_event(417, stroke_type="Backhand", confidence=0.4)]
        for source in ("events", "frames", "annotations"):
            with self.subTest(source=source):
                self._write_session(events, _frames(ball_at=(25, 27, 32, 35)))
                self._save()
                self.provider.reset_mock()

                def complete(**_kwargs):
                    path = self.paths[source]
                    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                    return _completion([{"event_id": 1, "candidate_ids": ["stroke:1"]}])

                self.provider.side_effect = complete
                result = self._calibrate(use_llm=True)
                self.provider.assert_called_once()
                self.assertEqual(result["llm_review"]["status"], "stale")
                self.assertNotIn("annotations", result)
                self.assertEqual(json.loads(self.paths["annotations"].read_text(encoding="utf-8")), {"events": []})

    def test_llm_batch_is_bounded_and_prioritizes_low_confidence(self):
        self.provider.return_value = _completion([{"event_id": 1, "candidate_ids": ["stroke:1"]}])
        for event_count in (1, 12, 15):
            with self.subTest(event_count=event_count):
                self.provider.reset_mock()
                events, frames = [], []
                for index in range(event_count):
                    shift = 64 * index
                    events.append(_event(417 + index, shift + 8, shift + 30, shift + 55,
                                         stroke_type="Backhand", confidence=(event_count - index) / 100))
                    frames.extend(_frames(shift=shift, ball_at=(30,)))
                self._write_session(events, frames)
                result = self._calibrate(use_llm=True)

                self.provider.assert_called_once()
                content = self.provider.call_args.kwargs["payload"]["messages"][-1]["content"]
                cases = json.loads(content)["cases"]
                batch_size = min(event_count, 12)
                self.assertEqual([case["event_id"] for case in cases], list(range(1, batch_size + 1)))
                self.assertEqual([case["facts"]["model_confidence"] for case in cases],
                                 [rank / 100 for rank in range(1, batch_size + 1)])
                self.assertEqual(result["llm_review"]["candidate_count"], batch_size)
                self.assertEqual(result["llm_review"]["applied_count"], 1)
                suggested = [row for row in result["annotations"]["events"] if "llm_suggestion" in row]
                self.assertEqual([row["source_event_id"] for row in suggested], [events[-1]["event_id"]])


if __name__ == "__main__":
    unittest.main()
