#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-./venv_yolo26/bin/python}"

echo "[1/3] Checking frontend JS syntax..."
for file in static/js/*.js; do
  node -c "$file"
done

echo "[2/3] Running frontend CJS unit tests..."
node --test tests/*.cjs

echo "[3/3] Running fast Python unit tests..."
"$PYTHON_BIN" -m unittest \
  test_local_control_panel.py \
  test_control_panel_preparation.py \
  test_video_context.py \
  test_recording_time.py \
  test_control_panel_p0.py \
  test_mirror_depth_visualization.py \
  test_calibrate_mirror.py \
  test_control_racket_models.py \
  test_racket_identity.py \
  test_racket_temporal_tracker.py \
  test_coreml_rgb_runtime.py \
  test_resident_coreml.py \
  test_resident_panel_lifecycle.py \
  test_ground_reference.py \
  test_physical_speed_homography.py \
  test_player_depth.py \
  test_swing_camera.py \
  test_motion_3d.py \
  test_file_motion.py \
  test_pose_review.py \
  test_live_3d.py \
  test_racket_speed_quality.py \
  test_racket_speed_region.py \
  test_control_panel_kinematic_display.py \
  test_analysis_metric_delivery.py \
  test_swing_evaluation.py \
  test_swing_biomechanics.py \
  test_swing_report_builder.py \
  test_swing_session_summary.py \
  test_main_pipe_cli.py \
  test_manual_review_properties.py \
  test_manual_annotation_frontend.py \
  test_practice_scoring.py \
  test_historical_metrics_properties.py \
  test_historical_vision_properties.py \
  test_history_panel_properties.py \
  test_player_history_workflow.py \
  test_training_history_catalog.py \
  test_player_stroke_history.py \
  test_history_tracking_properties.py \
  test_ball_track_selector.py \
  test_interframe_pipeline.py \
  test_pipeline_start_gate.py \
  test_shadow_preview_startup.py \
  test_startup_shadow_analyzer.py \
  test_pipeline_supervision.py \
  test_pipeline_runtime_optimizations.py \
  test_reader_runtime.py \
  test_realtime_swing_runtime.py \
  test_realtime_coach_providers.py \
  test_deepseek_realtime_coach.py \
  test_deepseek_evidence_view.py \
  test_processed_video_display.py \
  test_queued_video_display.py \
  test_pipeline_performance_controls.py \
  test_effective_config.py \
  test_astra_review.py \
  test_live_review_media.py \
  test_coach_practice.py \
  test_review_progress.py \
  test_effective_swing_events.py \
  test_player_review_evidence.py \
  test_benchmark_camera_geometry.py \
  test_ground_camera_profiles.py \
  test_bench_regression.py

if [[ "${1:-}" == "--bench" ]]; then
  echo "[bench] Reference integrity + full benchmark vs frozen reference (hard gates block)..."
  TENNIS_PYTHON="$PYTHON_BIN" ./scripts/bench.sh check
  TENNIS_PYTHON="$PYTHON_BIN" ./scripts/bench.sh full "fast-$(date +%Y%m%d-%H%M%S)"
fi

echo "All fast tests passed."
