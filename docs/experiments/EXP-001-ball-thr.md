# EXP-001 ball-thr

- date: 2026-12-09
- params: `unified_detection.ball_confidence_threshold=0.45,0.9`
- videos: all manifest videos  max_frames: full
- runs: `benchmarks/runs/sweep-ball-thr-*` (not tracked; reproducible via each effective_config.json)

## Result

| run | overrides | videos ok | events | matched | median gap ms | hard | soft | verdict | s |
|---|---|---|---|---|---|---|---|---|---|
| sweep-ball-thr-1 | `unified_detection.ball_confidence_threshold=0.45` | 10/10 | 24 | 24 | 0.0 | 0 | 0 | PASS | 90.26 |
| sweep-ball-thr-2 | `unified_detection.ball_confidence_threshold=0.9` | 10/10 | 24 | 24 | 0.0 | 1 | 14 | BLOCK | 132.61 |

## Conclusion

_TODO: accept / reject, and why. Reference tiers are agreement/drift, not accuracy._
