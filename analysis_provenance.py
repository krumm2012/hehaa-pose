"""Identify newly generated analysis without rewriting historical records."""
import hashlib
from pathlib import Path

from kinematic_sequence import POLICY_VERSION as KINEMATIC_POLICY
from metric_contracts import VERSION as METRIC_CONTRACT
from osd_evidence import POLICY as OBSERVATION_POLICY
from swing_coach_calibration import CALIBRATION_POLICY_VERSION
from event_source_timing import POLICY_VERSION as PHASE_TIME_POLICY
from coach_rule_contract import POLICY_VERSION as AUTOMATIC_COACH_POLICY
from motion_time_contract import POLICY_VERSION as MOTION_TIME_POLICY
from metric_source_windows import POLICY_VERSION as BODY_WINDOW_POLICY
from swing_event_classifier import POLICY_VERSION as CLASSIFICATION_POLICY
from image_motion_measurements import POLICY_VERSION as IMAGE_MOTION_POLICY
from observation_policy import POSE_POLICY
from racket_identity import IDENTITY_POLICY
from racket_pose_regions import SPEED_REGION_POLICY
from swing_event_segmenter import PHASE_POLICY_VERSION, MANUAL_ANCHOR_POLICY_VERSION
from manual_annotation_contract import POLICY_VERSION as MANUAL_ANNOTATION_POLICY
from evaluation_reference_policy import POLICY_VERSION as EVALUATION_REFERENCE_POLICY
from evaluation_identity_contract import POLICY_VERSION as EVALUATION_IDENTITY_POLICY
from report_identity_contract import POLICY_VERSION as REPORT_IDENTITY_POLICY
from ground_reference import POLICY_VERSION as GROUND_REFERENCE_POLICY
from ground_camera_profiles import POLICY_VERSION as GROUND_CAMERA_POLICY
from racket_projection import POLICY_VERSION as RACKET_PROJECTION_POLICY
from image_motion_measurements import INTERVAL_POLICY

_FILES = ('swing_event_analyzer.py','swing_biomechanics.py','kinematic_sequence.py',
          'osd_evidence.py','realtime_swing_pipeline.py','swing_motion_features.py',
          'analysis_metric_delivery.py','metric_contracts.py')
_FILES += ('ball_observation_contract.py','frame_processor.py','main_pipe.py','yolo26n_unified_detector.py')
_FILES += ('event_source_timing.py','local_realtime_coach.py',
           'swing_coach_data_collector.py','coach_evidence_policy.py','deepseek_evidence_view.py')
_FILES += ('coach_rule_contract.py', 'swing_report_builder.py', 'analysis_provenance.py',
           'deepseek_realtime_coach.py')
_FILES += ('manual_review_workflow.py',)
_FILES += ('swing_event_segmenter.py', 'swing_event_classifier.py',
           'motion_time_contract.py', 'image_motion_measurements.py')
_FILES += ('session_evidence_bundle.py', 'swing_quality_policy.py')
_FILES += ('metric_source_windows.py',)
_FILES += ('observation_policy.py', 'dual_view_biomechanics.py', 'local_control_panel.html', 'manual_annotation_contract.py')
_FILES += ('swing_evaluation.py', 'evaluation_reference_policy.py')
_FILES += ('evaluation_identity_contract.py',)
_FILES += ('report_identity_contract.py',)
_FILES += ('ground_reference.py', 'ground_calibration_store.py', 'ground_calibration.html')
_FILES += ('dual_view_renderer.py',)
_FILES += ('player_depth.py', 'templates/reports/mirror_stance.html.j2')
_FILES += ('mirror_depth_visualization.py', 'report_rendering.py')
_FILES += ('swing_camera.py', 'validation/court01_camera_geometry_reference_20261214.json')
_FILES += ('ground_camera_profiles.py', 'racket_projection.py', 'camera_geometry.py')
_FILES += ('racket_pose_regions.py', 'racket_pose_runtime.py', 'racket_pose_detector.py', 'session_speed_trend.py')
_FILES += ('dual_view_manager.py', 'dual_pose_front_candidates.py', 'dual_pose_estimator.py',
           'racket_identity.py', 'racket_resolution.py', 'racket_temporal_tracker.py',
           'joint_racket_2d_analysis.py', 'pipeline/inference_worker.py', 'pipeline/analyzer_worker.py')
_HASHES = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in _FILES}


def analysis_build_info():
    return {'schema':'tennis.analysis-build.v1', 'code_sha256':dict(_HASHES),
            'ground_reference_policy': GROUND_REFERENCE_POLICY,
            'ground_camera_profile_policy': GROUND_CAMERA_POLICY,
            'hash_semantics':'source files at provenance module import; restart required after source edits',
            'metric_contract':METRIC_CONTRACT,'kinematic_policy':KINEMATIC_POLICY,
            'observation_policy':OBSERVATION_POLICY,'scoring_policy':CALIBRATION_POLICY_VERSION,
            'window_policy':'realtime_source_time_and_capacity_separated_v3',
            'ball_observation_contract':'tennis.ball-observation.v1',
            'phase_time_policy':PHASE_TIME_POLICY,
            'automatic_coach_policy':AUTOMATIC_COACH_POLICY,
            'motion_time_policy':MOTION_TIME_POLICY,
            'body_window_policy':BODY_WINDOW_POLICY,
            'classification_policy':CLASSIFICATION_POLICY,
            'image_motion_policy':IMAGE_MOTION_POLICY,
            'source_interval_policy':INTERVAL_POLICY,
            'racket_projection_policy':RACKET_PROJECTION_POLICY,
            'pose_measurement_policy':POSE_POLICY,
            'racket_identity_policy':IDENTITY_POLICY,
            'racket_speed_region_policy':SPEED_REGION_POLICY,
            'phase_candidate_policy':PHASE_POLICY_VERSION,
            'manual_anchor_policy':MANUAL_ANCHOR_POLICY_VERSION,
            'manual_annotation_policy':MANUAL_ANNOTATION_POLICY,
            'evaluation_reference_policy':EVALUATION_REFERENCE_POLICY,
            'evaluation_identity_policy':EVALUATION_IDENTITY_POLICY,
            'report_identity_policy':REPORT_IDENTITY_POLICY,
            'historical_outputs_rewritten':False, 'accuracy_validated':False}
