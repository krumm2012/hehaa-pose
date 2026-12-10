# Tennis Analyzer 本机启动指南

2026-12-09 核对，GitHub `main` 与本机原工作区均为 `4b3a141`。本机球检测阈值为 `0.620`。请在同一个终端窗口中执行下面的命令。

## 选择 Python 环境

进入原工作区并查询虚拟环境的 Python 版本。

```bash
cd "/Users/krum5539/Documents/tennis_analyzer"
tennis_python="$PWD/venv_yolo26/bin/python"
"$tennis_python" --version
```

如果命令报找不到文件，检查是否能使用 Command Line Tools 的 Python。此次核对时，原虚拟环境指向已移除的 Xcode 路径，Command Line Tools 的 Python 3.9.6 可以使用。

```bash
tennis_base_python="$(xcrun --find python3)"
"$tennis_base_python" --version
```

确认版本为 Python 3.9.6 后，创建临时虚拟环境并复用原环境的依赖。

```bash
tennis_temp_venv="$(mktemp -d "${TMPDIR:-/tmp}/tennis-launch.XXXXXX")/venv_yolo26"
"$tennis_base_python" -m venv --without-pip "$tennis_temp_venv"
printf '%s\n' "$PWD/venv_yolo26/lib/python3.9/site-packages" > \
  "$tennis_temp_venv/lib/python3.9/site-packages/existing-deps.pth"
tennis_python="$tennis_temp_venv/bin/python"
"$tennis_python" --version
```

## 启动控制面板

```bash
"$tennis_python" local_control_panel.py --port 8766 --open
```

面板会先加载常驻模型。打开 [控制面板](http://127.0.0.1:8766/)，选择本地视频和实际拍摄机位，点击「启动分析」。停止分析时使用页面的「停止」。关闭控制面板服务时，在启动它的终端按 `Ctrl+C`。

## 批量分析视频

用下面的命令预览当前目录和子目录里计划重跑的视频。示例视频来自 Court 01。

```bash
video_dir="$HOME/Desktop/学员12月"
batch_script=".agents/skills/batch-swing-json/scripts/batch_swing_json.py"
"$tennis_python" "$batch_script" "$video_dir" \
  --stream-id court01-main --force --dry-run
```

执行分析。默认跳过已有有效 JSON 的视频。要重新生成这批视频的结果，加上 `--force`。首轮分析和补检成功后才会替换已有结果。

```bash
"$tennis_python" "$batch_script" "$video_dir" \
  --stream-id court01-main --quiet
```

每段视频的输出保存在原视频旁，文件名为 `<视频名>_swing_events.json`。自动补检随批处理执行。用 `summary.contact_recheck.counts` 查看候选与证据不足的拍数，用 `events[].contact_recheck.suggested_frame` 查看补检建议帧。

## 打开挥拍对比页

直接打开 [挥拍对比页](http://127.0.0.1:8771/)。如果本地服务已停止，在终端重新启动它。

```bash
comparison_dir="$HOME/Library/Application Support/Tennis Analyzer/Backups/batch-swing-json.zxB0ED/comparison"
"$tennis_python" "$comparison_dir/serve.py" "$HOME/Desktop/学员12月" --port 8771
```

## 本机核对

使用临时 Python 环境验证了依赖导入、控制面板的 `--help` 和批处理的 `--dry-run`。批处理预览列出 21 段视频。对比页已返回 HTTP 200。
