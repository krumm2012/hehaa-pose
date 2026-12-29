# Tennis Analyzer 项目工程指南

本仓库在 Apple Silicon 本机运行。室内单机位同时采集正面与后墙镜面视角，供实时指导、离线分析和人工复核使用。

## 按任务找入口

| 任务 | 入口 |
| --- | --- |
| 实时或离线分析 | `main_pipe.py`、`pipeline/`。双视角和挥拍逻辑从 `dual_pose_estimator.py`、`dual_view_biomechanics.py`、`realtime_swing_runtime.py` 进入。 |
| 控制面板、训练记录与报告 | `local_control_panel.py`、`control_panel/`、`local_control_panel.html`、`player_compare.html`、`static/js/`、`templates/reports/`。 |
| 人工复核与校准 | `manual_review_workflow.py`、`scripts/serve_joint_racket_2d_review.py`。机位 ROI 与镜面配置使用 `configs/roi_config*.yaml`。 |

主配置为 `configs/yolo26_tennis_config.yaml`。新功能从上述入口接入。`legacy/main.py`、`legacy/ball_tracker.py` 和 `ARCHITECTURE.md` 的旧架构章节仅供历史查阅。

## 必须保留的分析契约

- **Core ML** 保持检测器用 ANE、姿态用 `ALL`。禁止将 YOLO26 Core ML 切到 `CPU_AND_GPU` 或 `CPU_ONLY`。崩溃条件与真机耗时见[实测记录](docs/agents/pose-coreml-lessons.md)。
- **双视角测量** 保持 `pose_resize_policy: direct_source`、`pose_preprocess_mode: letterbox` 和浮点亚像素坐标，禁止用 `int()` 截断测量坐标。默认 `pose_stitched_single_pass: true`，拼接正面与镜面视角并复用零拷贝缓冲。设为 `false` 可回退双实例并发。
- **镜面姿态缓存** 在 `dual_pose_estimator.py` 的拼图与独立推理路径中，背面姿态写入缓存前均须执行 `_enforce_backview_anatomical_consistency` 和 `_suppress_backview_foreground_occluded_ankles`，避免单帧错误污染后续帧。
- **源媒体时间** 处理帧记录、切片、事件或回放时遵守[源媒体时间契约](docs/adr/0003-source-media-time-contract.md)。保留源帧身份与时间来源。接收时钟仅用于运行延迟，测量窗口按契约处理缺失或无效的源时间。
- **指标与教练规则** 修改挥拍指标、分段、评分或教练规则前先读[指标计算契约](docs/METRIC_CALCULATION_CONTRACT.md)。保留镜面补点的 `allow_recovered` / `is_recovered` 溯源与资格限制，以及缺失值的 `null` 语义。报告沿用契约定义的坐标系、单位和证据质量口径。

## 运行与验收

- 主链路和单测一律用 `./venv_yolo26/bin/python`（Python 3.9）。独立 TTS 模块用 `./venv_qwen3_tts/bin/python`（Python 3.11）。禁止用系统 `python3` 跑主链路或单测。
- 改代码后先跑 `./scripts/run_fast_tests.sh`，覆盖前端语法、Node 测试和核心 Python 单测。再按修改模块补充定向测试，例如姿态拼图或坐标映射改动运行 `./venv_yolo26/bin/python -m unittest test_stitched_dual_pose`。
- 改模型推理、几何、阈值或算法时，按[基准回归指南](docs/BENCHMARK_LOOP.md)用固定视频做同条件对照，记录生效配置。冻结参考集仅用于判断一致性与漂移。
- 修改服务端 Python 后须重启受影响的服务。控制面板重启后通过 `GET /api/status` 核对 `service_build` 中的加载时间和源码哈希，哈希在导入时计算。校准与报告页面须通过 HTTP 完成受影响的交互验收。

| 本地服务 | 从仓库根目录启动 |
| --- | --- |
| 控制面板 | `./venv_yolo26/bin/python local_control_panel.py --port 8766` |
| CLI 会话复核 | `./venv_yolo26/bin/python manual_review_workflow.py --session-dir "会话目录" --port 8767` |
| 2D 联合复核 | `./venv_yolo26/bin/python scripts/serve_joint_racket_2d_review.py --directory "含 dataset.json 的目录" --port 8770` |

## 数据与 Git

- 禁止将 `.env.local`、`.camera-credentials.local.env`、RTSP 凭据或 LLM API Key 写入代码、日志、命令示例或提交记录。
- 禁止提交 `data/analysis_results/` 下的运行产物。未经用户明确要求，禁止修改或重导受 Git 跟踪的 `.mlpackage` 或 `.pt` 权重。
- 仅在用户明确授权时执行 `git commit` 或 `git push`。提交采用 Conventional Commits 的 `<type>(<scope>): <subject>` 格式。

## 按需查阅

- [系统设计](docs/SYSTEM_DESIGN.md)与[架构决策](docs/adr/)记录模块边界、缓冲与共享内存设计。
- [运维手册](docs/OPERATIONS.md)提供 CLI 视频验收、会话重放和本地排障流程。
- [地面标定](docs/GROUND_REFERENCE.md)定义原图坐标、机位标定和测量资格。
- [需求基线](docs/REQUIREMENTS_BASELINE.md)记录功能范围和验收条件。
