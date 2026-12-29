# 本地运行与运维手册

三维功能及验证范围见[本次版本总结](PROJECT_REVIEW_20261230.md)。[640 Shadow 正式版](releases/640-shadow-stable-20261019.md)的性能记录对应 `0b5f4e5`。运行前阅读[系统设计](SYSTEM_DESIGN.md)与[需求基线](REQUIREMENTS_BASELINE.md)。

## 1. 环境与启动检查

当前视频环境为 `venv_yolo26`（Python 3.9），TTS 独立使用 `venv_qwen3_tts`（Python 3.11）。推荐 Apple Silicon Mac；模型、音频设备和摄像头权限需在运行机器就绪。

```bash
cd /Users/krum5539/Documents/tennis_analyzer
git status -sb
venv_yolo26/bin/python --version
venv_yolo26/bin/python main_pipe.py --help
venv_yolo26/bin/python local_control_panel.py --help
```

模型检查主配置 `configs/yolo26_tennis_config.yaml`：默认 exp004 Core ML 球/拍模型与 yolo26m-pose。检查实际模型文件、manifest 和加载日志。部分 Core ML 文件已受 Git 跟踪，`.gitignore` 中的 `*.mlpackage/` 不会取消既有跟踪；不能只看忽略规则判断模型是否分发。

首次安装 TTS 可运行 `scripts/setup_qwen3_tts_mlx.sh`；MLX-Audio 已固定到本机验证的 commit `6a92a1f20b033b7a2a6caa30db30146e58cca322`。安装前记录环境版本，首次模型下载和加载可能较慢。

## 2. 推荐：控制面板

已完成的场次可以从「训练复盘 → 3D 动作复盘」打开[镜面双目离线回放](OFFLINE_3D_REPLAY.md)。其中包含复盘条件、离线导出方法和示例验收结果。

分析本地视频时，点工作台顶栏的「3D 文件分析」即可选片。工作台已有视频时，顶栏和侧栏的「全窗 3D 动作分析」都指向当前原片。安装、逐帧对照和复核重算见[本地视频全窗 3D 分析](LOCAL_FILE_3D.md)。

**离线姿态复核**默认选「持拍臂精修与稳迹」，复用原始记录，按需调用 YOLO26-M 与 RTMPose-X。选择「M 复核 · X 精修」可复现上一版。选择「仅原始记录」可关闭姿态重测。X 需单独安装，工作台不会联网下载。见[安装、降级与同源视频对照](OFFLINE_POSE_REVIEW.md)。

**实时三维骨架**默认关闭。选定有七点机位标定和镜面区域的球场，展开右侧「镜面与遮挡标定」，勾选「同时分析真人与镜中动作」和「实时三维骨架预览」，再启动分析。画面顶部可旋转查看骨架、左右臂缺测原因和源帧号。历史标定、未绑定的录像或画幅不符时可能只有二维。请勿为获得三维预览而套用与原片不符的机位。参见[接入、验收和降级说明](REALTIME_3D_UPGRADE.md#第一阶段实时预览)。

Apple Silicon 上，控制面板启动时会加载并预热常驻检测和人体姿态模型，就绪后提供 HTTP 服务。面板启动时间包含模型加载。随后可在 Standard 或 Lite 中选择本地视频并直接开始。会话结束后模型仍可复用，关闭面板时释放。

安装本机编译缓存可以缩短面板启动。首次部署或更新 macOS、模型、Core ML 桥接源码后，可在项目根目录运行以下命令。命令使用 Xcode 的 `xcrun` 编译现有模型，并用合成输入完成一次设备专用化。

```bash
./venv_yolo26/bin/python -m coreml_rgb_runtime
```

编译产物保存在 `~/Library/Caches/TennisAnalyzer/CoreML`。分析日志中的「使用常驻模型」表示本次会话复用了面板模型。缺少编译缓存时，模型进程可通过 Core ML Tools 加载原模型。模型文件更新或常驻模型不可用时，会话使用本地加载流程。

本地离线双视角分析关闭录像时，如果 Standard 的七点影子模型仍在加载，窗口先显示球、球拍和人体主链路的首帧结果。该帧的七点诊断按同一源帧编号补齐后写入记录，后续帧照常显示诊断叠画。

```bash
cd /Users/krum5539/Documents/tennis_analyzer
venv_yolo26/bin/python local_control_panel.py --port 8766 --open
```

访问 http://127.0.0.1:8766/ 。未指定`--port`时程序默认仍为8765，本文显式使用8766。页面选 Court 或自定义流，临时填写凭据，检查 ROI 预览，再启动。也可预先设置 `TENNIS_RTSP_USERNAME` 和 `TENNIS_RTSP_PASSWORD` 环境变量。DeepSeek 密钥使用 `DEEPSEEK_API_KEY`；控制台支持从 `.env.local` 读取所配置的密钥变量。不要将真实凭据写入提交或排障记录。

`GET /api/status` 的 `service_build` 记录控制进程 PID、模块加载时间、控制入口源码哈希，以及
`control_module_sha256` 中按仓库路径索引的 `control_panel/*.py` 哈希。重启后将改动文件与此快照比对。
`analysis_build` 记录指标、时序、观测和评分策略及其源文件哈希。分析会话状态见顶层 `state` 与 `pid`。

初次排障可逐项开启DeepSeek、TTS、HDMI和录像以定位开销；这不能作为关闭既有能力后的完整性能验收。正式验收的旁路组合与范围见[版本说明](releases/640-shadow-stable-20261019.md)。记录每次实际生效配置。

基础默认仍是`legacy`、`buffered`、`barrier`、`queue`；旧版不加载七点。使用正式640需在原控制面板显式选`640_shadow`/`shadow`、连续处理、同帧并行和共享源帧，人体缩放保持`legacy`。本地视频绑定实际机位后应用相应ROI/镜面；未绑定时不套摄像头ROI。七点模型不输出人体，不能替代双人体推理。

640的25FPS资格限已验收M5/32GiB、配置和CPU资源可用条件。active/exclusive仍未取得该模型的检测质量授权，不能仅修改mode绕过；首次安装、独立CLI YAML与收据核验见[正式版安装说明](releases/640-shadow-stable-20261019.md)。

停止分析使用页面“停止”，等待进程结束并检查证据清单。关闭控制服务使用其终端 Ctrl+C。TTS 关闭会取消待播请求并回收 worker；停止后的最后一条语音可能被中断，文字结果保留。

## 3. 命令行视频与 RTSP 验证

本地视频路径为占位符，替换为存在的干净原视频。每次使用新的输出目录。

```bash
venv_yolo26/bin/python main_pipe.py \
  --config configs/yolo26_tennis_config.yaml \
  --input '/绝对路径/测试视频.mp4' \
  --processing-mode buffered --racket-pose-mode legacy \
  --output data/analysis_results/manual_check_001/output.mp4 \
  --no-save-video \
  --realtime-swing-events --realtime-coach \
  --realtime-analysis-interval 5 --realtime-settle-frames 15 \
  --evidence-manifest data/analysis_results/manual_check_001/evidence_manifest.json
```

`--no-save-video` 关闭整段标注录像，独立挥拍片段仍可能生成。RTSP 测试将 input 替换为可达地址，例如 `rtsp://127.0.0.1:8554/16-10`，保持`--processing-mode buffered`逐帧处理；该地址要求本地已有推流服务，不由本项目创建。只有显式接受丢帧时才用旧`realtime`策略；`buffered`会覆盖旧丢帧标志，不能把`--drop-stale-frames`当作默认优化。

同一机位的命令行运行可附加 `--stream-id court01-main --algo2-dual-view --live-3d-preview`。请按素材替换机位。启动后会原子更新 `<output_stem>_3d_latest.json`。网页只显示由该工作台启动的当前会话。预览本身无需启用逐帧文件或证据包，要复验完整时间线时请保留证据包。

语音参数为 `--realtime-coach-tts`；只保存音频增加 `--realtime-coach-tts-no-playback`。DeepSeek 使用 `--deepseek-coach`。不要将 API Key 写在命令参数中。

## 4. 产物与人工校准

控制台会话位于 `data/analysis_results/control_panel/<session_id>/`。保留事件 JSON、逐帧 JSONL、事件 JSONL、证据 manifest、人工标注与评估；报告、片段和音频便于复核。音频位于 `*_coach_audio/`。

从控制面板的报告链接进入人工校准，完成整段复核、处理待复核项，再导入或评估标注。只运行 `swing_evaluation.py` 不会自动执行全部 Coach 重算流程。完整闭环需要逐帧证据，页面下载 JSON 本身不会训练模型。

CLI 产生的已结束会话可单独启动兼容工作流服务，使用不同端口避免冲突：

```bash
venv_yolo26/bin/python manual_review_workflow.py \
  --session-dir data/analysis_results/manual_check_001 \
  --port 8767 --open
```

历史会话文件命名需能被 `discover_session_paths()` 识别；缺少事件或帧日志时先核对产物路径。不要用 `file://` 页面替代 HTTP 校准入口。

### 学员训练历史

场次索引写入失败时，`GET /api/sessions` 中的 `index_status` 为 `deferred`。该场次暂时退出成长、对比和画像统计。重新读取会重试同步。分析文件缺失或不可读时显示 `unavailable`，请核对文件后刷新。

从控制面板进入学员对比页，选择学员后查看「训练历史」。学员 ID 区分同名记录，并用于保存训练归属和报告。统计卡同时显示当前筛选和去重设置下的总场次，以及包含所选动作的场次。

1. 点击「重新扫描」补登 `data/analysis_results` 内可识别的会话。重复扫描保留现有归属和事件标识。在「归档」查看保留的分析，点击「恢复并入库」恢复单场训练。恢复的未分配会话可在「待认领」指定学员。同源视频仍按去重设置统计。缺文件的数据库记录仍可查看状态。
2. 切到「待认领」，对照学员头像、训练截图和相邻会话时间后确认归属。邻近时间是分析记录时间线索。历史文件名或文件修改时间可能反映分析或复制时间。
3. 在已确认归属的训练中把一张可用截图设为头像。需要纠正归属时，在该场记录点击「重新指定学员」，选择新学员后确认。如果打开确认后原归属发生变化，刷新后重新确认。
4. 分别打开正手、反手（原始记录未标为双反）和双反。旧「反手合计」链接继续按原口径显示。逐拍指标按实战挥拍展示，和视频按会话 ID 与挥拍 ID 关联。每条有文件的会话可打开报告、可用视频及证据清单。
5. 在当前动作视图浏览已保存的 AI 总评。新生成的总评记录模型、生成时间和所引用的会话与挥拍。早期报告保留其原有证据范围。

标记为「训练文件缺失」的记录，以及同时无会话视频和截图的 0 拍记录或待认领记录，可以通过「删除记录」移入「已删除」。删除后该场训练移出日常历史和统计。原有报告、逐拍指标和事件文件仍可查看，恢复后重新计入统计。
要永久移除文件缺失的空记录，在「已删除」使用单条「彻底删除」或顶部的批量入口并确认。批量清理只处理无关联数据的缺失记录。

要清理仍有视频的场次，在「全部训练记录」找到对应行，选择「彻底删除」。核对学员、时间、拍数和分析文件大小，点击「永久删除本场分析」确认，无需输入文字。此操作跳过回收站，移除本场数据库记录、分析视频、报告、截图、逐拍文件和复核任务缓存。即使是 0 拍也会清除完整分析目录。

上传原片默认保留。只有系统能核对本机上传路径、原片摘要和独占归属时，才可勾选「同时删除上传原片」。勾选后按钮会改为「永久删除分析和原片」。共享原片与外部文件会保留。正在处理的场次，以及关联头像、复核版本、教练报告或复测的场次会受保护。若提示文件或学员发生变化，刷新后再核对。

## 5. 故障定位

| 现象 | 核查与处理 |
| --- | --- |
| 端口占用 | `lsof -nP -iTCP:8766 -sTCP:LISTEN`核对本文端口；省略`--port`时另查8765。优先复用已有控制台，其他服务改用8767等空闲端口 |
| RTSP 无画面 | 先用预览验证地址、凭据、网络及推流服务；随后检查 Reader 连接/读取超时和重连日志 |
| 启动失败 | 找第一个子进程异常及完整 traceback；最终 PipelineProcessError 是汇总结果 |
| Torch/LibreSSL 警告 | 与致命 traceback 分开；记录环境版本，勿据警告直接判定模型失败 |
| DeepSeek unavailable | 检查密钥是否存在、旁路错误原因、网络和接口配置；本地建议应继续生效 |
| TTS pending / 无声音 | 检查独立 Python、模型缓存和音频设备；首请求默认 120 秒、后续 30 秒，可通过 coach_tts 配置修改 |
| 声音断续 | 检查 coach_tts 的 first_audio_ms、audio_underflows 和 playback_error；生成与播放已独立，持续生成过慢仍会欠载 |
| 报告不更新 | 先恢复自动刷新，再核对修改时间；写线程错误会通过运行时健康检查上报并停止异常会话 |
| 控制令牌无效 | 刷新控制面板并重新从报告入口进入，获取新令牌 |
| 评估 provisional | 确认整段已检查、待复核项已处理及标注完整；不要手改指标状态 |
| 七点Shadow退出/超时 | 连续Shadow本轮失败；保留原因后停止，再单独启动legacy。DeepSeek/TTS旁路失败与此策略不同 |
| 关闭慢 | 核查片段编码、TTS 请求、队列排空与清单哈希；强制终止可能留下不完整产物 |

## 6. 回归、备份与版本回退

```bash
venv_yolo26/bin/python -m unittest -q \
  test_runtime_resilience \
  test_qwen3_tts_sidecar test_realtime_swing_runtime \
  test_realtime_swing_pipeline test_local_control_panel \
  test_manual_review_workflow test_pipeline_supervision \
  test_local_realtime_coach test_deepseek_realtime_coach

venv_yolo26/bin/python replay_evidence_bundle.py \
  data/analysis_results/manual_check_001/evidence_manifest.json --verify-only
venv_yolo26/bin/python replay_evidence_bundle.py \
  data/analysis_results/manual_check_001/evidence_manifest.json
```

重放从 FrameRecord 开始，不重新推理视频。CLI 返回 2 表示最低重放集合不可用，3 表示重放语义不一致；还要查看打印的 `valid` 和具体文件校验结果，不能只依据退出码判断所有补充产物完整。

升级前记录 Git commit、生效配置、模型 manifest、Python 和依赖版本，并保留一份成功会话。回退时停止当前会话，在独立目录准备已验证代码及匹配模型/依赖，运行上述回归和固定视频验证后再切换。不要对有未提交变更的仓库做强制重置。

备份应包含必需JSONL、事件、人工标注、manifest及引用的外部视频；只备份manifest不足以重放。先停会话、核对保留清单；已验证成功的工程编码副本可在SHA256和解码帧数核验后清理，附省略回执。人工审核、标注、失败视频、逐帧日志和最终验收记录保留，原生成manifest仍是历史记录，不代表已清理视频仍在本地。

### 保存本机训练历史后清理

1. 在控制面板确认无分析或预载任务。用 SQLite 备份接口保存 `data/tennis_sessions.db`，并验证备份库的 `PRAGMA integrity_check` 返回 `ok`。
2. 将 `data/`、当前标定和证据引用的可定位外部原视频保存到仓库外的本机备份目录。归档中的 `data/tennis_sessions.db` 使用步骤 1 的 SQLite 副本。macOS 可使用 `~/Library/Application Support/Tennis Analyzer/Backups/`。在清单记录归档路径、文件 SHA-256、外部原视频原路径和缺失引用。
3. 清理前逐个核对归档文件的 SHA-256，并提取数据库副本验证可恢复。训练会话和归档训练继续保留原路径，供页面读取报告和逐拍数据。
4. 把确认可重建的缓存或字节相同的重复副本移至 `quarantine/`，保留相对路径和哈希。要恢复文件，先确认原位置空闲，再按清单移回。清理后对照训练历史、待认领、归档和已删除的记录清单。

完整恢复时，先解包到独立目录。解包会改变会话文件的 inode，可能让文件仍在磁盘上的已删除记录重回历史列表。如果备份附带 `restore-history-state.py` 和 `deleted-history.json`，将 `tennis_backup_dir` 和 `tennis_restore_dir` 分别设为备份目录和解包目录。在项目根目录运行以下命令，再启动恢复目录的服务。

```bash
PYTHONPATH="$PWD" ./venv_yolo26/bin/python "$tennis_backup_dir/restore-history-state.py" "$tennis_restore_dir"
```

对照备份前的历史清单，并按清单核对外部视频原路径。

2026-10-20本机清理后，分析产物约8.07GiB、项目约15GiB；目录体积会继续变化。文件系统透明压缩保持原字节和路径，普通读取/HTTP继续可用；`*.jsonl.gz`或`*.journals.tar.gz`则需按回执无损恢复后重放，不要把压缩文件直接当JSONL传入。清理不要直接套用根目录`cleanup.sh`，它会递归删除缓存并涉及历史分析目录。
