import json
import sys
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from coach_rule_contract import OBSERVABLE_2D_THRESHOLDS, evaluate_2d_observable_diagnostics
from control_panel.player_review import generate_player_global_review
from control_panel.player_review_evidence import REVIEW_METRICS, build_player_review_evidence, has_review_observation
from joint_racket_2d_analysis import summarize_event_2d_diagnostics
from metric_contracts import metric_contract


def metric_row(key, value, contact, **changes):
    _, unit, method, _ = REVIEW_METRICS[key]
    frames = [contact - 1, contact]
    metric = {
        'key': key, 'value': value, 'unit': unit, 'observability': method,
        'coach_eligible': True, 'source_frames': frames, 'sample_count': len(frames),
        'window_evidence': {
            'basis': 'media_pts', 'source_time_qualified': True, 'source_frame_ids': frames,
            'requested_window': {'anchor_frame_id': contact},
        },
    }
    return {**metric, 'contract': metric_contract(key, metric), **changes}


def swing(session, event_id, value=None):
    contact = 10 * event_id
    return {
        'session_id': f'private-session-{session}', 'event_id': event_id, 'timestamp': session,
        'start_frame': contact - 2, 'contact_frame': contact, 'end_frame': contact + 2,
        'contact_status': 'confirmed', 'event_revision_id': f'private-revision-{session}',
        'metric_evidence': {'arm_extension': metric_row('arm_extension', value, contact)} if value is not None else {},
        'display_time': 'private-date', 'source_name': 'private-source.mp4',
        'arm_extension': 155., 'racket_max_speed': 9000., 'hip_shoulder_separation': 11.,
    }


class ObservableDiagnosticsTests(unittest.TestCase):
    def test_empty_and_partial_are_explicit_and_preserve_real_zero(self):
        empty = evaluate_2d_observable_diagnostics({})
        self.assertEqual(empty['overall_status'], 'insufficient_evidence')
        self.assertEqual(empty['evaluated_rules'], [])
        self.assertEqual(empty['approved_rule_count'], 0)
        partial = evaluate_2d_observable_diagnostics({
            'brush_angle_deg': float('nan'), 'drop_depth_ratio': 0.,
            'contact_elbow_deg': True, 'shoulder_spine_contraction_delta': '0.7',
            'whip_amplification_ratio': 3., 'wrist_to_racket_sequential': None,
        })
        self.assertEqual(partial['overall_status'], 'partial_evidence')
        self.assertEqual(partial['complete_rule_count'], 0)
        rules = partial['evaluated_rules']
        self.assertEqual(rules[0]['value'], '— / 0.00×')
        self.assertEqual(rules[1]['status'], 'insufficient_evidence')
        self.assertIn('—', rules[1]['value'])

    def test_arm_reference_uses_135_degree_boundary(self):
        for val, status in ((134.9, 'review_reference'), (135., 'within_reference'), (148.4, 'within_reference')):
            with self.subTest(val=val):
                result = evaluate_2d_observable_diagnostics({'contact_elbow_deg': val})
                self.assertEqual(result['evaluated_rules'][0]['status'], status)
                self.assertEqual(result['overall_status'], 'partial_evidence')

    def test_absent_declared_anchor_cannot_borrow_neighbor(self):
        frames = [{'frame_id': 2, 'source_seconds': .08}]
        for contact in (None, 1):
            result = summarize_event_2d_diagnostics(frames, {
                'start_frame': 0, 'end_frame': 2, 'contact_frame': contact, 'contact_status': 'candidate',
            })
            self.assertEqual(result['coach_evaluation']['overall_status'], 'insufficient_evidence')
            self.assertNotIn('contact_anchor_frame', result)


class HistoricalEvidenceTests(unittest.TestCase):
    def test_metric_local_halves_labels_and_unqualified_projection(self):
        swings = [swing(2, 3, 156.), swing(1, 2, 148.4), swing(2, 1),
                  swing(1, 1, 101.), swing(2, 2, 130.), swing(1, 3)]
        swings[2]['metric_evidence']['hip_shoulder_separation'] = metric_row(
            'hip_shoulder_separation', 11., 10, coach_eligible=False)
        result, refs = build_player_review_evidence(swings, 'forehand')
        self.assertEqual(sum(map(has_review_observation, swings)), result['swings_with_qualified_metrics'])
        m = result['metrics']['arm_extension']
        self.assertEqual((m['sample_count'], m['total_swings']), (4, 6))
        self.assertEqual(m['reference_labels'], ['S0001', 'S0002', 'S0005', 'S0006'])
        self.assertEqual(m['chronological_halves'], {
            'earlier_count': 2, 'later_count': 2, 'earlier_median': 124.7, 'later_median': 143.,
        })
        self.assertEqual(m['screening_reference']['value'], OBSERVABLE_2D_THRESHOLDS['min_arm_extension_deg'])
        self.assertEqual(m['screening_reference']['reference_labels'], ['S0001', 'S0005'])
        self.assertIs(refs['S0005'], swings[4])
        self.assertEqual(result['metrics']['hip_shoulder_separation']['sample_count'], 0)
        self.assertEqual(result['metrics']['racket_max_speed']['sample_count'], 0)
        self.assertNotIn('private', json.dumps(result))

    def test_rejects_ineligible_contracts_and_peak_fallback(self):
        input_rows = [swing(1, i, 140.) for i in range(1, 9)]
        input_rows[0]['contact_status'] = 'candidate'
        rows = [record['metric_evidence']['arm_extension'] for record in input_rows]
        rows[1]['observability'] = 'swing_peak_window_2d'
        rows[2]['contract']['window_evidence']['source_time_qualified'] = False
        rows[3]['contract']['window_evidence']['requested_window']['anchor_frame_id'] = 0
        rows[4]['contract']['source_frames'] = [501]
        rows[5]['coach_eligible'] = 1
        rows[6]['value'] = float('inf')
        result, _ = build_player_review_evidence(input_rows, 'backhand')
        m = result['metrics']['arm_extension']
        self.assertEqual(m['reference_labels'], ['S0008'])
        self.assertNotIn('screening_reference', m)


class GlobalReviewRouteTests(unittest.TestCase):
    def setUp(self):
        self.record = swing(1, 1, 148.4)
        self.references = Mock(return_value=[{
            'session_id': self.record['session_id'], 'event_id': 1, 'clip_url': '/ref.mp4',
        }])
        self.store = SimpleNamespace(save_coach_review=Mock(return_value={'review_id': 'rev_test'}))
        self.controller = SimpleNamespace(
            get_player_global_profile=Mock(return_value={
                'player': {'player_id': 'private-player'},
                'forehand': {'total_swings': 1, 'swings': [self.record]},
            }),
            config_path=Mock(),
            workspace=Path('/private/workspace'),
            training_history=SimpleNamespace(
                review_references=self.references, catalogue=SimpleNamespace(records=lambda: []),
            ),
            _session_store=self.store,
        )
        self.controller.config_path.read_text.return_value = '{}'

    @patch('control_panel.player_review.load_local_environment_variable')
    def test_explicit_astra_model_routes_to_responses_and_archives_label(self, env):
        reply = {'metric_id': 'arm_extension', 'reference_labels': ['S0001'], 'next_step': 'review_frames'}
        transport = Mock(return_value=(reply, {'model': 'gpt-6.3-astra-test'}))
        with patch.dict(sys.modules, {'astra_transport': SimpleNamespace(responses=transport)}):
            result = generate_player_global_review(self.controller, {'provider': 'openai', 'model': 'gpt-6.3-astra'})
        facts = transport.call_args[0][1]
        self.assertNotIn('private', json.dumps(facts))
        self.assertEqual(result['model'], 'gpt-6.3-astra-test')
        self.assertIn('S0001 148.4', result['review_text'])
        self.assertEqual(result['swing_refs'][0]['reference_label'], 'S0001')
        saved = self.store.save_coach_review.call_args.kwargs
        self.assertEqual(saved['event_revisions'], {'private-session-1': 'private-revision-1'})
        self.assertEqual(saved['evidence_packet']['model_call']['protocol'], 'responses')
        self.assertEqual(saved['evidence_packet']['evidence_reference_index']['S0001']['event_id'], 1)

    @patch('control_panel.player_review._provider_selection')
    def test_no_remote_call_or_store_when_evidence_is_missing(self, provider):
        self.record['contact_status'] = 'candidate'
        result = generate_player_global_review(self.controller, {'provider': 'openai', 'model': 'gpt-6.3-astra'})
        self.assertEqual(result['review_status'], 'insufficient_evidence')
        self.assertIn('0/1', result['review_text'])
        provider.assert_not_called()
        self.store.save_coach_review.assert_not_called()

    @patch('control_panel.player_review._provider_selection')
    def test_invalid_model_claims_cannot_be_published(self, provider):
        provider.return_value = (
            {'metric_id': 'arm_extension', 'reference_labels': ['S9999'], 'next_step': 'review_frames'},
            'gpt-6.3-astra', {},
        )
        with self.assertRaisesRegex(RuntimeError, '合格观测'):
            generate_player_global_review(self.controller, {'model': 'gpt-6.3-astra'})
        self.store.save_coach_review.assert_not_called()

    @patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'test-value'})
    @patch('control_panel.player_review.load_local_environment_variable')
    @patch('deepseek_realtime_coach.UrllibDeepSeekTransport.complete')
    def test_explicit_chat_error_does_not_fall_back(self, complete, env):
        complete.side_effect = urllib.error.HTTPError('https://example.invalid', 404, 'unavailable', {}, None)
        with self.assertRaisesRegex(RuntimeError, 'deepseek-chat.*404'):
            generate_player_global_review(self.controller, {'provider': 'deepseek', 'model': 'deepseek-chat'})
        self.assertEqual(complete.call_count, 1)
        self.store.save_coach_review.assert_not_called()


if __name__ == '__main__':
    unittest.main()
