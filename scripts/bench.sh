#!/usr/bin/env bash
# Benchmark regression loop front-end.
#   scripts/bench.sh manifest                 rebuild benchmarks/manifest.json (needs ffprobe)
#   scripts/bench.sh run <run-id> [args...]   run the manifest through the offline pipeline
#   scripts/bench.sh ref <run-id> [args...]   freeze the reference set from a run (--llm-review optional)
#   scripts/bench.sh compare <run-id> [args]  tiered gates; exit 2 = hard fail, 3 = soft (with --strict-soft)
#   scripts/bench.sh full [run-id]            run + compare against the frozen reference
#   scripts/bench.sh check                    reference and geometry integrity + bench unit tests (no model runs)
#   scripts/bench.sh accept <run-id> --reason "..." --confirm
#   scripts/bench.sh sweep --name N --param key=v1,v2 [...]
# Interpreter: $TENNIS_PYTHON, else ./venv_yolo26/bin/python if it runs, else ~/.venvs/tennis_yolo26/bin/python.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

pick_python() {
  if [[ -n "${TENNIS_PYTHON:-}" ]]; then echo "$TENNIS_PYTHON"; return; fi
  if ./venv_yolo26/bin/python -c "pass" >/dev/null 2>&1; then echo "$ROOT_DIR/venv_yolo26/bin/python"; return; fi
  echo "$HOME/.venvs/tennis_yolo26/bin/python"
}
PY="$(pick_python)"
export TENNIS_PYTHON="$PY"
cmd="${1:-}"; shift || true

case "$cmd" in
  manifest) python3 scripts/bench/build_manifest.py "$@" ;;
  run)      id="${1:?run-id required}"; shift; "$PY" scripts/bench/run_benchmark.py --run-id "$id" --python "$PY" "$@" ;;
  ref)      id="${1:?run-id required}"; shift; "$PY" scripts/bench/build_reference.py --run-id "$id" "$@" ;;
  compare)  id="${1:?run-id required}"; shift; "$PY" scripts/bench/compare_runs.py --run-id "$id" "$@" ;;
  full)     id="${1:-bench-$(date +%Y%m%d-%H%M%S)}"
            "$PY" scripts/bench/run_benchmark.py --run-id "$id" --python "$PY"
            "$PY" scripts/bench/compare_runs.py --run-id "$id" ;;
  check)    "$PY" scripts/bench/benchmark_geometry.py
            "$PY" -c "import sys; sys.path[:0]=['scripts/bench']; import build_reference as b; bad=b.verify_lock(); print('reference lock:', 'OK' if not bad else bad); sys.exit(1 if bad else 0)"
            "$PY" -m unittest test_bench_regression test_effective_config test_benchmark_camera_geometry ;;
  accept)   "$PY" scripts/bench/accept_baseline.py "$@" ;;
  sweep)    "$PY" scripts/bench/sweep.py --python "$PY" "$@" ;;
  *) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
