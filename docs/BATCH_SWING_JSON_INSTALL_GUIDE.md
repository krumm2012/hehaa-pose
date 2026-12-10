# `batch-swing-json` 跨机安装与使用指南

本指南用于在另一台 Mac 上部署并启用 `batch-swing-json` 技能（Skill），实现批量离线无渲染分析网球视频并在每个视频同目录下直接导出 `<video_stem>_swing_events.json`。

---

## 1. 适用范围与硬件前提

- **功能定位**：基于 `tennis_analyzer` 离线无渲染 Core ML 主链路（`--algo2-dual-view --processing-mode offline --headless --racket-pose-mode legacy --pose-model yolo26n-pose.mlpackage --analyze-swings`）批量分析单个视频或目录内全部视频（`.mp4` / `.mov` / `.mkv` / `.avi`），仅在源视频所在目录输出 `<video_stem>_swing_events.json`，不污染源目录（临时视频/中间产物在系统临时目录生成并在完成后自动清理）。
- **硬件要求**：**Apple Silicon Mac（M1–M5，macOS）**，依赖 Apple Neural Engine（ANE）运行 Core ML `.mlpackage` 模型；Linux、Windows 及 Intel Mac 不适用。
- **基础工具**：`git`、`python3`（推荐 Python 3.9–3.11，本机验证版本 `3.9.6`），可选 `jq`（用于核验输出 JSON）。
- **模型分发**：默认所需的 Core ML 模型已直接由 Git 跟踪，**无需配置或使用 Git LFS**。

---

## 2. 第一步：拉取仓库与核对核心文件

### 2.1 克隆或更新仓库

新机器首次拉取：

```bash
git clone https://github.com/krumm2012/hehaa-pose.git tennis_analyzer
cd tennis_analyzer
```

若目标机器已有本地仓库，更新至包含 commit `245226a` 及之后的版本：

```bash
cd /path/to/tennis_analyzer
git pull
git log --max-count=3 --oneline
```

### 2.2 核对核心文件就绪

```bash
ls -ld \
  .agents/skills/batch-swing-json/SKILL.md \
  .agents/skills/batch-swing-json/scripts/batch_swing_json.py \
  yolo26n-pose.mlpackage \
  models/detectors/tennis-yolo26n-exp004-960-fp16/model.mlpackage \
  configs/yolo26_tennis_config.yaml \
  configs/roi_config.yaml \
  configs/dual_view_config.yaml
```

确认以上 7 项全部存在（无 `No such file or directory`）。

---

## 3. 第二步：创建 `venv_yolo26` 虚拟环境并安装依赖

`batch_swing_json.py` 默认解析仓库根目录下的 `./venv_yolo26/bin/python`（禁止使用系统 `python3` 运行主链路或单测）。

```bash
cd /path/to/tennis_analyzer
python3 -m venv venv_yolo26
./venv_yolo26/bin/python -m pip install --upgrade pip
./venv_yolo26/bin/pip install \
  coremltools==9.0 \
  ultralytics==8.4.8 \
  torch==2.8.0 \
  torchvision==0.23.0 \
  opencv-python==4.13.0.90 \
  numpy==2.0.2 \
  scipy==1.13.1 \
  pillow==11.3.0 \
  PyYAML==6.0.3 \
  psutil==7.2.2 \
  matplotlib==3.9.4 \
  tqdm==4.67.1
```

> **重要提示**
> - 仓库根目录的 `requirements.txt` 为历史依赖清单，缺少 `coremltools` 和 `psutil`，**不要仅运行 `pip install -r requirements.txt`**。
> - 若新机器使用的是 Python 3.10 / 3.11 且个别精确小版本没有对应 wheel，可去掉 `==版本号` 安装兼容版本，但必须确保 `coremltools`、`ultralytics`、`torch`、`torchvision`、`opencv-python`、`numpy`、`scipy`、`pillow`、`PyYAML`、`psutil` 全部安装成功。

---

## 4. 第三步：在 AI Agent 中安装 / 注册 Skill

### 方式 A：项目级自动发现（推荐，零额外配置）

直接在 **Antigravity**、**Codex** 或 **Claude Code** 中将 `tennis_analyzer` 仓库打开为工作区，Agent 会自动识别并加载仓库内的 `.agents/skills/batch-swing-json/SKILL.md`。

### 方式 B：全局注册（任意工作区可用，必须用软链接）

如果需要在打开其他目录/工作区时也能直接调用 `batch-swing-json`，请将下面命令中的 `<REPO_ABS_PATH>` 替换为仓库真实绝对路径（例如 `$HOME/Documents/tennis_analyzer`），按所使用的客户端执行对应软链接命令：

- **通用 / `~/.agents/skills`**：
  ```bash
  mkdir -p ~/.agents/skills && ln -sfn "<REPO_ABS_PATH>/.agents/skills/batch-swing-json" ~/.agents/skills/batch-swing-json
  ```
- **Antigravity 用户级目录（`~/.gemini/config/skills`）**：
  ```bash
  mkdir -p ~/.gemini/config/skills && ln -sfn "<REPO_ABS_PATH>/.agents/skills/batch-swing-json" ~/.gemini/config/skills/batch-swing-json
  ```
- **Claude Code（`~/.claude/skills`）**：
  ```bash
  mkdir -p ~/.claude/skills && ln -sfn "<REPO_ABS_PATH>/.agents/skills/batch-swing-json" ~/.claude/skills/batch-swing-json
  ```
- **Codex（`~/.codex/skills`）**：
  ```bash
  mkdir -p ~/.codex/skills && ln -sfn "<REPO_ABS_PATH>/.agents/skills/batch-swing-json" ~/.codex/skills/batch-swing-json
  ```

> **严禁使用 `cp -r` 复制！必须使用软链接 `ln -sfn`！**
> `batch_swing_json.py` 通过 `Path(__file__).resolve().parents[4]` 自动向上定位仓库根目录、`main_pipe.py` 与 `./venv_yolo26/bin/python`。使用软链接时 `resolve()` 会准确解析回仓库内路径；若直接复制目录，脚本将无法找到 `main_pipe.py` 和虚拟环境。
> 创建软链接后，重启或新建一次 Agent 会话即可生效。

---

## 5. 第四步：安装验收（三步自检）

### 检查 1：验证核心 Python 包导入

```bash
./venv_yolo26/bin/python -c "import coremltools, torch, ultralytics, cv2, numpy, yaml, scipy, psutil; print('ENV OK')"
```

预期输出：`ENV OK`。

### 检查 2：运行 Skill 与离线管道单元测试

```bash
./venv_yolo26/bin/python -m unittest test_batch_swing_json_skill.py test_det_worker_pool.py test_main_pipe_cli.py
```

预期结果：16 个测试全部 `OK`。

### 检查 3：Dry-Run 预览与短帧实跑冒烟

1. **Dry-Run 预览待处理文件**：
   ```bash
   ./venv_yolo26/bin/python .agents/skills/batch-swing-json/scripts/batch_swing_json.py "/path/to/videos" --dry-run
   ```
2. **单视频短帧冒烟**（仅跑前 60 帧验证 Core ML ANE 推理与 JSON 输出）：
   ```bash
   ./venv_yolo26/bin/python .agents/skills/batch-swing-json/scripts/batch_swing_json.py "/path/to/sample.mp4" --max-frames 60 --force
   ```
3. **校验输出与目录卫生**：
   ```bash
   jq '.events | length' "/path/to/sample_swing_events.json"
   ls -la "/path/to"
   ```
   确认生成了可读的 `sample_swing_events.json`，且视频目录内**没有**多出 `.mp4`、`.jpg`、`.html`、`.csv` 或 `_diagnostics.json` 等中间文件。

---

## 6. 第五步：日常使用与常用参数

### 6.1 对话式触发（在 Agent 中使用）

- 打开工作区或完成全局软链接后，直接对 Agent 发出指令即可，例如：
  - “用 `batch-swing-json` 帮我批量分析 `/path/to/videos` 目录下的网球视频并导出 swing JSON。”
  - “先 dry-run 看一下 `/path/to/videos` 里还有哪些视频没导出 `_swing_events.json`。”

### 6.2 命令行直接调用

```bash
# 批量递归扫描目录（默认跳过已存在有效 *_swing_events.json 的视频）
./venv_yolo26/bin/python .agents/skills/batch-swing-json/scripts/batch_swing_json.py "/path/to/videos"

# 仅分析单个视频文件
./venv_yolo26/bin/python .agents/skills/batch-swing-json/scripts/batch_swing_json.py "/path/to/match.mp4"
```

### 6.3 常用参数速查

| 参数 | 说明 |
| --- | --- |
| `--dry-run` | 仅预览待处理 / 已跳过清单，不执行推理 |
| `--no-recursive` | 仅扫描目标目录第一层，不递归子目录 |
| `--force` | 强制重新分析并覆盖已存在的 `*_swing_events.json` |
| `--pose-model <path>` | 指定姿态模型（默认 `yolo26n-pose.mlpackage`） |
| `--stream-id <id>` | 显式指定 `configs/roi_config.yaml` 中的球场机位 / 镜面配置 |
| `--det-workers N` | 覆盖独立 Core ML 检测子进程数（默认离线 headless 自动配置 saturate ANE） |
| `--shm-slots N` | 覆盖共享内存帧缓冲槽数 |
| `--max-frames N` | 每个视频最多处理帧数（适合快速冒烟测试） |
| `--quiet` | 静默子进程日志，仅打印批处理进度与汇总 |

> **姿态模型精度切换提示**：默认使用仓库根目录下的 `yolo26n-pose.mlpackage`。如需切换更重的 `yolo26m-pose` 获取更高姿态精度，可使用 `--pose-model models/yolo26m-pose.mlpackage`（或先解压根目录的 `yolo26m-pose.mlpackage.zip` 后再传 `--pose-model yolo26m-pose.mlpackage`）。

---

## 7. 第六步：避坑与常见故障排查

- **严禁修改 Core ML 计算单元为 `CPU_AND_GPU` 或 `CPU_ONLY`**：在 Apple Silicon（尤其是 macOS 26.x）上会触发 `MPSGraphExecutable` MLIR `SIGABRT` 崩溃或慢 4.3×，全线保持默认的 `Det(ANE) + Pose(ALL)`。
- **忽略已知非致命启动警告**：控制台出现 `Torch version 2.8.0 has not been tested with coremltools` 或 `NotOpenSSLWarning (LibreSSL)` 属于正常兼容提示，不影响推理与导出。
- **首次运行偏慢**：新机器首次加载 `.mlpackage` 时 macOS 会编译并缓存 ANE 执行计划，属正常现象；第二次起恢复正常吞吐。
- **不要多开终端并发跑批**：脚本内部通过串行调度视频配合多进程 `det-workers` 已能打满单机 ANE，多开并发进程会导致 ANE 抢占与吞吐下降。
- **跨球场 / 跨机位视频校对**：若新机器分析的视频并非原默认机位，请检查 `configs/roi_config.yaml` 中的机位配置并通过 `--stream-id <id>` 指定；必要时先在目标机位完成 ROI 与镜面标定。
- **全局调用提示找不到 `main_pipe.py` 或模块缺失**：检查 `~/.agents/skills/batch-swing-json`（或对应客户端目录）是否为指向仓库内 `.agents/skills/batch-swing-json` 的**软链接**（用 `ls -la` 核对），避免误用 `cp -r` 复制。
