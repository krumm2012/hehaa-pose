# `batch-swing-json` 命令行指南

用 `batch-swing-json` 批量离线分析网球视频。每段视频的结果写到同一目录下的 `<视频名>_swing_events.json`。

## 准备

进入仓库根目录，把 `video_dir` 换成你的视频目录。以下示例使用 Court 01 的 ROI 和镜面标定。视频来自其他机位时，把 `court01-main` 换成对应的机位 ID。

```bash
cd /path/to/tennis_analyzer
video_dir="$HOME/Videos/tennis"
batch_script=".agents/skills/batch-swing-json/scripts/batch_swing_json.py"
```

首轮分析读取所选配置中的 `unified_detection.ball_confidence_threshold`。仓库默认配置 `configs/yolo26_tennis_config.yaml` 使用 `0.692`。要复现 `0.620` 的回归批次，可在自己的配置中设为 `0.620`，再在命令中加上 `--config /path/to/config.yaml`。

## 预览和重跑

先列出计划重跑的视频和输出路径。

```bash
./venv_yolo26/bin/python "$batch_script" "$video_dir" \
  --stream-id court01-main --force --dry-run
```

确认清单后，运行整批分析。

```bash
./venv_yolo26/bin/python "$batch_script" "$video_dir" \
  --stream-id court01-main --force --quiet
```

`--force` 会在首轮分析和必要的补检均成功后替换旧 JSON。省略 `--force` 时，已有有效 JSON 的视频会被跳过。目录默认递归扫描。只需处理当前目录时，加上 `--no-recursive`。

要重跑单个视频，把目录参数换成视频路径。

```bash
./venv_yolo26/bin/python "$batch_script" "$video_dir/example.mp4" \
  --stream-id court01-main --force --quiet
```

## 查看补检结果

启用自动补检无需额外参数。当首轮球阈值高于 `0.550`，且视频里有带合格源时间的待确认触球时，批处理会用临时 `0.550` 阈值补检一次。同一颗球接近已检测到的球拍并离开的轨迹可支持新的触球候选。

使用 `jq` 查看触球统计和有建议帧的拍。

```bash
jq '{
  counts: .summary.contact_recheck.counts,
  suggestions: [
    .events[]
    | select(.contact_recheck.suggested_frame != null)
    | {event_id, contact_frame, suggested_frame: .contact_recheck.suggested_frame}
  ]
}' "$video_dir/example_swing_events.json"
```

- `candidate` 是触球候选的拍数。
- `insufficient` 是触球证据不足的拍数。这些拍保留在 `events` 中，并从触球候选统计中排除。
- `contact_frame` 是首轮分析的原始触球锚点。`contact_recheck.suggested_frame` 是单独保存的补检建议。

如果旧导出缺少 `contact_recheck`，使用 `--force` 更新该视频的 JSON。
