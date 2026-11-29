import unittest
from unittest.mock import patch

from main_pipe import build_argument_parser, main_cli


class MainPipeCliTests(unittest.TestCase):
    def test_no_save_video_flag_is_supported(self):
        parser = build_argument_parser()

        args = parser.parse_args(["--no-save-video"])

        self.assertTrue(args.no_save_video)

    def test_hdmi_output_options_are_supported(self):
        parser = build_argument_parser()

        args = parser.parse_args([
            "--hdmi-output",
            "--display-origin",
            "1512",
            "0",
        ])

        self.assertTrue(args.hdmi_output)
        self.assertEqual(args.display_origin, [1512, 0])

    def test_swing_analysis_options_are_supported(self):
        parser = build_argument_parser()

        args = parser.parse_args([
            '--analyze-swings',
            '--dominant-hand', 'left',
            '--min-peak-energy', '12.5',
            '--active-energy', '6.25',
            '--min-event-frames', '10',
            '--max-internal-gap', '4',
            '--min-event-gap', '24',
            '--refractory-frames', '22',
            '--min-wrist-sweep', '135.0',
            '--min-arm-extension-range', '70.0',
        ])

        self.assertTrue(args.analyze_swings)
        self.assertEqual(args.dominant_hand, 'left')
        self.assertEqual(args.min_peak_energy, 12.5)
        self.assertEqual(args.active_energy, 6.25)
        self.assertEqual(args.min_event_frames, 10)
        self.assertEqual(args.max_internal_gap, 4)
        self.assertEqual(args.min_event_gap, 24)
        self.assertEqual(args.refractory_frames, 22)
        self.assertEqual(args.min_wrist_sweep, 135.0)
        self.assertEqual(args.min_arm_extension_range, 70.0)

    def test_realtime_swing_output_options_are_supported(self):
        parser = build_argument_parser()

        args = parser.parse_args([
            '--live-mode',
            '--realtime-swing-events',
            '--realtime-swing-json', 'data/live/events.json',
            '--realtime-swing-html', 'data/live/index.html',
            '--realtime-swing-clips-dir', 'data/live/clips',
            '--realtime-swing-event-log', 'data/live/events.jsonl',
            '--realtime-analysis-interval', '4',
            '--realtime-settle-frames', '12',
            '--realtime-window-frames', '180',
            '--realtime-clip-workers', '2',
            '--realtime-frame-output',
            '--realtime-frame-jsonl', 'data/live/frames.jsonl',
            '--realtime-frame-snapshot-json', 'data/live/frames_latest.json',
            '--realtime-frame-snapshot-size', '120',
            '--realtime-frame-flush-interval', '4',
            '--realtime-coach',
            '--realtime-coach-max-chars', '12',
            '--realtime-coach-max-suggestions', '2',
            '--realtime-coach-min-confidence', '0.6',
            '--deepseek-coach',
            '--deepseek-model', 'deepseek-v4-flash',
            '--deepseek-base-url', 'http://127.0.0.1:9000/v1',
            '--deepseek-api-key-env', 'TEST_DEEPSEEK_KEY',
            '--deepseek-timeout-seconds', '2.5',
            '--deepseek-workers', '3',
            '--deepseek-coach-max-chars', '13',
            '--realtime-coach-tts',
            '--realtime-coach-tts-model', 'mlx-community/test-qwen3-tts',
            '--realtime-coach-tts-voice', 'Vivian',
            '--realtime-coach-tts-no-playback',
            '--realtime-open-report',
            '--session-id', 'court01-20260729',
            '--session-output-root', 'data/sessions',
            '--evidence-manifest', 'data/live/evidence.json',
        ])

        self.assertTrue(args.live_mode)
        self.assertTrue(args.realtime_swing_events)
        self.assertEqual(args.realtime_swing_json, 'data/live/events.json')
        self.assertEqual(args.realtime_swing_html, 'data/live/index.html')
        self.assertEqual(args.realtime_swing_clips_dir, 'data/live/clips')
        self.assertEqual(args.realtime_swing_event_log, 'data/live/events.jsonl')
        self.assertEqual(args.realtime_analysis_interval, 4)
        self.assertEqual(args.realtime_settle_frames, 12)
        self.assertEqual(args.realtime_window_frames, 180)
        self.assertEqual(args.realtime_clip_workers, 2)
        self.assertTrue(args.realtime_frame_output)
        self.assertEqual(args.realtime_frame_jsonl, 'data/live/frames.jsonl')
        self.assertEqual(args.realtime_frame_snapshot_json, 'data/live/frames_latest.json')
        self.assertEqual(args.realtime_frame_snapshot_size, 120)
        self.assertEqual(args.realtime_frame_flush_interval, 4)
        self.assertTrue(args.realtime_coach)
        self.assertEqual(args.realtime_coach_max_chars, 12)
        self.assertEqual(args.realtime_coach_max_suggestions, 2)
        self.assertEqual(args.realtime_coach_min_confidence, 0.6)
        self.assertTrue(args.deepseek_coach)
        self.assertEqual(args.deepseek_model, 'deepseek-v4-flash')
        self.assertEqual(args.deepseek_base_url, 'http://127.0.0.1:9000/v1')
        self.assertEqual(args.deepseek_api_key_env, 'TEST_DEEPSEEK_KEY')
        self.assertEqual(args.deepseek_timeout_seconds, 2.5)
        self.assertEqual(args.deepseek_workers, 3)
        self.assertEqual(args.deepseek_coach_max_chars, 13)
        self.assertTrue(args.realtime_coach_tts)
        self.assertEqual(args.realtime_coach_tts_model, 'mlx-community/test-qwen3-tts')
        self.assertEqual(args.realtime_coach_tts_voice, 'Vivian')
        self.assertTrue(args.realtime_coach_tts_no_playback)
        self.assertTrue(args.realtime_open_report)
        self.assertEqual(args.session_id, 'court01-20260729')
        self.assertEqual(args.session_output_root, 'data/sessions')
        self.assertEqual(args.evidence_manifest, 'data/live/evidence.json')

    @patch('main_pipe.MultiprocessPipeline')
    def test_main_cli_passes_swing_analysis_options_to_pipeline(self, pipeline_class):
        main_cli([
            '--input', 'data/example.mp4',
            '--analyze-swings',
            '--realtime-swing-events',
            '--realtime-swing-event-log', 'data/live/events.jsonl',
            '--realtime-frame-output',
            '--realtime-coach',
            '--deepseek-coach',
            '--realtime-coach-tts',
            '--hdmi-output',
            '--display-origin', '1512', '0',
            '--dominant-hand', 'left',
            '--min-peak-energy', '11.0',
            '--session-id', 'court01-test',
            '--session-output-root', 'data/sessions',
            '--evidence-manifest', 'data/live/evidence.json',
        ])

        pipeline_class.assert_called_once()
        kwargs = pipeline_class.call_args.kwargs
        self.assertTrue(kwargs['analyze_swings'])
        self.assertTrue(kwargs['realtime_swing_events'])
        self.assertEqual(
            kwargs['realtime_swing_event_log'],
            'data/live/events.jsonl',
        )
        self.assertTrue(kwargs['realtime_frame_output'])
        self.assertTrue(kwargs['realtime_coach'])
        self.assertTrue(kwargs['deepseek_coach_options']['enabled'])
        self.assertTrue(kwargs['coach_tts_options']['enabled'])
        self.assertTrue(kwargs['hdmi_output'])
        self.assertEqual(kwargs['display_origin'], [1512, 0])
        self.assertIsNone(kwargs['deepseek_coach_options']['model'])
        self.assertEqual(kwargs['dominant_hand'], 'left')
        self.assertEqual(kwargs['min_peak_energy'], 11.0)
        self.assertEqual(kwargs['session_id'], 'court01-test')
        self.assertEqual(kwargs['session_output_root'], 'data/sessions')
        self.assertEqual(kwargs['evidence_manifest'], 'data/live/evidence.json')
        pipeline_class.return_value.run.assert_called_once_with()

    @patch('main_pipe.MultiprocessPipeline')
    def test_headless_and_model_override_flags_are_forwarded(self, pipeline_class):
        main_cli([
            '--input', 'data/example.mp4',
            '--no-render',
            '--pose-model', 'yolo26n-pose.mlpackage',
            '--racket-pose-mode', 'shadow',
            '--racket-model-profile', '640_shadow',
            '--det-workers', '2',
            '--shm-slots', '10',
            '--analyze-swings',
        ])

        pipeline_class.assert_called_once()
        kwargs = pipeline_class.call_args.kwargs
        self.assertTrue(kwargs['headless'])
        self.assertEqual(kwargs['pose_model'], 'yolo26n-pose.mlpackage')
        self.assertEqual(kwargs['racket_model_profile'], '640_shadow')
        self.assertEqual(kwargs['det_workers'], 2)
        self.assertEqual(kwargs['shm_slots'], 10)

    def test_headless_mode_disables_render_and_realtime_sidecars(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from main_pipe import MultiprocessPipeline

        fake_cap = SimpleNamespace(
            isOpened=lambda: True,
            get=lambda prop: 2560 if prop == 3 else (1440 if prop == 4 else 25.0),
            release=lambda: None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / 'merged.mp4')
            candidate_path = Path(tmp) / 'candidate.mlpackage'
            candidate_path.mkdir()
            with patch('racket_model_profiles.EXPERIMENT_640_PATH', str(candidate_path)), \
                    patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=True,
                    analyze_swings=True,
                    pose_model='yolo26n-pose.mlpackage',
                    racket_pose_mode='shadow',
                    racket_model_profile='640_shadow',
                )
            self.assertTrue(pipe.headless)
            self.assertFalse(pipe.config['save_video'])
            self.assertFalse(pipe.realtime_swing_events)
            self.assertFalse(pipe.realtime_coach)
            self.assertFalse(pipe.config['pipeline_perf']['dual_view_enabled'])
            self.assertFalse(pipe.config['pipeline_perf']['async_display_enabled'])
            self.assertIsNone(pipe.config['pipeline_perf']['json_dump_indent'])
            self.assertEqual(pipe.config['yolo_pose_model_path'], 'yolo26n-pose.mlpackage')
            self.assertEqual(pipe.racket_pose_config['model_path'], str(candidate_path.resolve()))
            self.assertEqual(pipe.racket_pose_config['imgsz'], 640)
            self.assertEqual(pipe.racket_pose_config['mode'], 'shadow')
            self.assertEqual(pipe.det_workers, 0)
            self.assertEqual(pipe.shm_num, 4)

            # Auto det_workers & tight headless shm_num selection for offline headless legacy dual-view
            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe_auto_n = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=True,
                    analyze_swings=True,
                    pose_model='yolo26n-pose.mlpackage',
                    racket_pose_mode='legacy',
                )
            self.assertEqual(pipe_auto_n.det_workers, 2)
            self.assertEqual(pipe_auto_n.shm_num, 8)

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe_auto_m = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=True,
                    analyze_swings=True,
                    pose_model='yolo26m-pose.mlpackage',
                    racket_pose_mode='legacy',
                )
            self.assertEqual(pipe_auto_m.det_workers, 1)
            self.assertEqual(pipe_auto_m.shm_num, 6)

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe_custom_slots = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=True,
                    analyze_swings=True,
                    pose_model='yolo26n-pose.mlpackage',
                    racket_pose_mode='legacy',
                    shm_slots=10,
                )
            self.assertEqual(pipe_custom_slots.shm_num, 10)

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                with self.assertRaises(ValueError):
                    MultiprocessPipeline(
                        'configs/yolo26_tennis_config.yaml',
                        input_path='data/example.mp4',
                        output_path=out_path,
                        processing_mode='offline',
                        algo2_dual_view=True,
                        headless=True,
                        pose_model='yolo26n-pose.mlpackage',
                        racket_pose_mode='legacy',
                        det_workers=2,
                        shm_slots=5,
                    )

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe_non_headless = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=False,
                    analyze_swings=True,
                    pose_model='yolo26n-pose.mlpackage',
                    racket_pose_mode='legacy',
                )
            self.assertEqual(pipe_non_headless.det_workers, 0)

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                pipe_interframe = MultiprocessPipeline(
                    'configs/yolo26_tennis_config.yaml',
                    input_path='data/example.mp4',
                    output_path=out_path,
                    processing_mode='offline',
                    algo2_dual_view=True,
                    headless=True,
                    analyze_swings=True,
                    racket_pose_mode='legacy',
                    inference_schedule='interframe',
                )
            self.assertEqual(pipe_interframe.inference_schedule, 'interframe')
            self.assertEqual(pipe_interframe.processing_mode, 'offline')
            self.assertEqual(pipe_interframe.det_workers, 0)

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                with self.assertRaises(ValueError):
                    MultiprocessPipeline(
                        'configs/yolo26_tennis_config.yaml',
                        input_path='data/example.mp4',
                        output_path=out_path,
                        processing_mode='offline',
                        algo2_dual_view=True,
                        racket_pose_mode='exclusive',
                        det_workers=2,
                    )

            with patch.object(MultiprocessPipeline, '_open_capture', return_value=fake_cap):
                with self.assertRaises(ValueError):
                    MultiprocessPipeline(
                        'configs/yolo26_tennis_config.yaml',
                        input_path='data/example.mp4',
                        output_path=out_path,
                        processing_mode='offline',
                        racket_pose_mode='exclusive',
                        racket_model_profile='640_shadow',
                    )


if __name__ == "__main__":
    unittest.main()
