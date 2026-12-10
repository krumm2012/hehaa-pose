<!-- Conventional Commits title: <type>(<scope>): <subject>  (e.g. fix(swing): ...). Branch: codex/<topic>. -->

## What & why

## Type of change
- [ ] Algorithm / parameters / metrics (benchmark section below is **required**)
- [ ] Pipeline performance
- [ ] Control panel / UI (browser-verified: layout, console, network, key interaction)
- [ ] Refactor with no behavior change (benchmark must be hard-gate PASS with zero soft drift)
- [ ] Docs / tooling only

## Benchmark summary (scripts/bench.sh full <run-id>)
- Run id:
- Effective config sha256 (first 12) / overlays / `--set` overrides:
- Verdict: PASS / WARN / BLOCK  (hard failures: _ , soft warnings: _ )
- Soft drift explained (metric, video, why acceptable), or "none":
- Baseline updated via `scripts/bench.sh accept`? yes / no  (reason logged in benchmarks/baseline/ACCEPTED.jsonl)
- Reference tiers touched (human / llm_assisted / frozen_output):

> Reference tiers measure agreement/drift, **not accuracy**. Do not write "accuracy" in this PR unless backed by human references.

## Checks
- [ ] `./scripts/run_fast_tests.sh` passes (set `PYTHON_BIN` if `venv_yolo26` is broken)
- [ ] `scripts/bench.sh check` passes
- [ ] No secrets, RTSP credentials, or API keys in diff, logs, or examples
- [ ] No tracked `.mlpackage` / `.pt` modified; no `CPU_ONLY` / `CPU_AND_GPU` for YOLO26 Core ML
- [ ] Server-side Python changed → service restarted and `/api/status` `service_build` verified
