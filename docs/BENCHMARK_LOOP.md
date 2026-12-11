# 基准回归闭环（参数 → 指标 → 事件 → 评分）

目的：每次改参数、阈值或算法，都能用同一批固定视频跑出可复现的前后对比，而不是靠肉眼看报告。

> [!IMPORTANT]
> 参考集分三档 `human` / `llm_assisted` / `frozen_output`。当前参考集几乎全部是 `frozen_output`（冻结的当时输出），
> 它只能说明"与冻结基线一致或漂移"，**不能说明准确率**。报告里不要写"准确率"，除非对应事件是 `human` 档。

## 目录与文件

| 路径 | 作用 | 入库 |
| --- | --- | --- |
| `benchmarks/manifest.json` | 固定视频清单：路径、SHA-256、分辨率、平均帧率、stream-id | 是 |
| `benchmarks/gates.json` | 门禁阈值（硬/软） | 是 |
| `benchmarks/reference/` | 冻结参考集 + `reference.lock.json` 哈希锁 + `CHANGELOG.jsonl` | 是 |
| `benchmarks/baseline/ACCEPTED.jsonl` | 每次接受新基线的理由 | 是 |
| `benchmarks/runs/<run_id>/` | 运行产物：`effective_config.{yaml,json}`、`events/`、`run.json`、`diff.{json,html}` | 否（`.gitignore`） |
| `configs/overlays/` | 实验用覆盖层；`configs/legacy/` 为归档配置 | 是 |
| `docs/experiments/EXP-*.md` | `sweep` 自动生成的实验记录骨架 | 是 |

## 解释器

`./venv_yolo26/bin/python` 目前指向已移除的 Xcode 路径。`scripts/bench.sh` 依次尝试 `$TENNIS_PYTHON`、可运行的 `venv_yolo26`、
`~/.venvs/tennis_yolo26/bin/python`（用 Command Line Tools 的 Python 3.9.6 建 `--without-pip` 环境，并用 `.pth` 复用原环境依赖，见 `LOCAL_STARTUP_GUIDE.md`）。

## 日常用法

```bash
scripts/bench.sh full                      # 跑 10 段视频并与冻结参考对比（约 2–3 分钟）
scripts/bench.sh compare <run-id>          # 只重新对比
scripts/bench.sh check                     # 参考集哈希完整性 + 基准单测，不跑模型
./scripts/run_fast_tests.sh --bench        # 快测 + 完整基准
```

改参数的三种方式（都会写入 `effective_config.json`，任何一次运行可由它复现）：

```bash
scripts/bench.sh run exp1 --set unified_detection.ball_confidence_threshold=0.55
scripts/bench.sh run exp2 --overlay configs/overlays/ball_threshold_exp004.yaml
scripts/bench.sh sweep --name ball-thr --param unified_detection.ball_confidence_threshold=0.45,0.62,0.9
```

`main_pipe.py` 也支持同样的 `--config-overlay` / `--set` / `--effective-config-out`；指定 `--swing-output-json` 时默认在其目录写 `effective_config.json`。

## 门禁

| 级别 | 规则 | 结果 |
| --- | --- | --- |
| 硬 | 清单与参考锁的视频一致，每段视频完整运行一次且成功。源 SHA-256 一致，契约违规为 0，事件数一致且全部匹配。候选与参考的触球均须有有效源 PTS，偏差 ≤ 80 ms。 | `BLOCK`，退出码 2 |
| 软 | 指标相对漂移 >15% 且绝对差 >1（`peak_energy` 另设）；正反手标签翻转；有效性标签翻转 >1 | `WARN`，退出码 0（`--strict-soft` 为 3） |

学员视频平均帧率约 25.0–25.2 fps 且并非恒定，所以容差用毫秒。比对时事件按最近触球时间做一对一匹配（窗口 0.5 s）。

## 更新基线

```bash
scripts/bench.sh accept <run-id> --reason "原因" --confirm
```

先运行 `compare` 并查看 `diff.html`。接受操作要求硬门禁无失败，且报告对应当前 `run.json` 和参考锁。旧报告或任一输入变化后，重新比较并确认。
接受时会保留已匹配事件的 `human` / `llm_assisted` 档位，并写入 `CHANGELOG.jsonl` 和 `ACCEPTED.jsonl`。

## 补充人工/LLM 参考

- 人工标注使用带源 PTS 的触球帧。准备 `{video_id: {event_id: contact_frame}}` 的 JSON，再运行 `scripts/bench.sh ref <run> --force --human-anchors file.json --reason ...`。本次显式人工锚点优先于旧参考。
- LLM：`--llm-review` 调用 `manual_review_llm`（按 `manual_review.llm` 配置与环境变量中的 key），只发送数值事实，不发送画面、路径或密钥。
  它只对"有重检候选帧"的事件起作用；当前基线没有此类事件，所以首次冻结没有产生 `llm_assisted` 事件。

## 发布

```bash
python3 scripts/bench/release_notes.py --run-id <run-id> --title "说明"   # 生成 docs/releases/bench-<run-id>.md
```

PR 使用 `.github/pull_request_template.md`，其中的基准摘要是算法类改动的必填项。分支命名 `codex/<topic>`，提交遵循 Conventional Commits。

## 结构拆分的保护规则

重构类 PR（如 `db_store.py` → `db_common.py` / `db_analytics.py`，`local_control_panel.py` → `player_review.py` / `command_builder.py` / `roi_preview.py`）
合并条件：`./scripts/run_fast_tests.sh` 通过，且涉及流水线的改动还要 `scripts/bench.sh full` 为 `PASS` 且无软漂移。
