"""Shared constants and small stroke/number helpers for the session database."""

from __future__ import annotations

import re
import statistics
from typing import Any, List, Optional, Tuple

DEFAULT_PLAYER_ID = "default"
DEFAULT_PLAYER_NAME = "默认球员"
MAX_PLAUSIBLE_RACKET_SPEED_PX_S = 5000.0
_PLAYER_ID_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")
_PLAYER_ID_MAX_LENGTH = 48
_SESSION_ID_SAFE_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
_BACKHAND_SUBTYPES = {
    "single_handed_backhand": "backhand",
    "two_handed_backhand": "two-handed backhand",
}
_STROKE_CATEGORY_BY_LABEL = {
    "forehand": "forehand",
    **{label: scope for scope, label in _BACKHAND_SUBTYPES.items()},
}
_EXACT_COMPARE_LABELS = {**_BACKHAND_SUBTYPES, "two-handed backhand": "two-handed backhand"}


def _stroke_sql_clause(stroke_filter: str, column: str = "stroke_type") -> Tuple[str, List[Any]]:
    token = str(stroke_filter or "").strip().lower()
    if not token or token == "all":
        return "", []
    if token == "forehand":
        return f" AND LOWER({column}) LIKE ?", ["%forehand%"]
    if token == "backhand":
        return f" AND LOWER({column}) LIKE ?", ["%backhand%"]
    if token in _EXACT_COMPARE_LABELS:
        return f" AND LOWER(TRIM({column})) = ?", [_EXACT_COMPARE_LABELS[token]]
    return f" AND LOWER({column}) = LOWER(?)", [stroke_filter]

def classify_stroke_category(stroke_type: Any) -> str:
    """Group persisted stroke labels for history without relabeling events."""
    return _STROKE_CATEGORY_BY_LABEL.get(str(stroke_type or "").strip().lower(), "other")

def normalize_stroke_side(stroke_side: str) -> str:
    side = str(stroke_side or "").strip().lower()
    if side in ("forehand", "backhand") or side in _BACKHAND_SUBTYPES:
        return side
    raise ValueError(f"不支持的击球类型: {stroke_side}")

def _review_swing_refs(evidence: Any) -> List[Any]:
    refs = evidence.get("swing_refs") if isinstance(evidence, dict) else None
    return refs if isinstance(refs, list) else []

def _classify_stroke_side(stroke_type: Any) -> str:
    lowered = str(stroke_type or "").strip().lower()
    if "forehand" in lowered:
        return "forehand"
    if "backhand" in lowered:
        return "backhand"
    return "other"

def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num == num else None

def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _compute_iqr(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    lower = ordered[:mid]
    upper = ordered[mid:] if n % 2 == 0 else ordered[mid + 1 :]
    q1 = statistics.median(lower) if lower else ordered[0]
    q3 = statistics.median(upper) if upper else ordered[-1]
    return round(float(q3 - q1), 2)

def _compute_quantiles(values: List[float]) -> Tuple[float, float, float, float, Optional[float]]:
    ordered = sorted(values)
    n = len(ordered)
    med = float(statistics.median(ordered))
    if n < 2:
        return round(med, 2), round(med, 2), round(med, 2), 0.0, None
    mid = n // 2
    lower = ordered[:mid]
    upper = ordered[mid:] if n % 2 == 0 else ordered[mid + 1 :]
    q1 = float(statistics.median(lower)) if lower else ordered[0]
    q3 = float(statistics.median(upper)) if upper else ordered[-1]
    iqr = max(0.0, q3 - q1)
    rel_disp = iqr / max(abs(med), 1.0)
    consistency = round(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, rel_disp / 0.65)))), 1)
    return round(q1, 2), round(med, 2), round(q3, 2), round(iqr, 2), consistency


_GLOBAL_METRIC_SPECS: List[Tuple[str, str, str, bool, str]] = [
    ("shoulder_turn_change", "转肩角度变化", "°", True, "all"),
    ("hip_shoulder_separation", "肩髋分离角", "°", True, "all"),
    ("arm_extension", "持拍侧肘伸展", "°", True, "all"),
    ("preparation_knee_flexion", "准备期屈膝角", "°", False, "all"),
    ("contact_lateral_distance", "触球离体距离", "bw", True, "all"),
    ("weight_transfer", "躯干重心横移", "bw", True, "all"),
    ("balance_drift", "回位期重心漂移", "bw", False, "all"),
    ("stance", "足部站位倾角", "°", True, "all"),
    ("leg_drive", "髋部上移蹬伸", "ratio", True, "all"),
    ("scapular_retraction", "正背肩宽比", "ratio", True, "dual_view_only"),
    ("takeback_depth", "镜面引拍深度比", "ratio", True, "dual_view_only"),
    ("racket_max_speed", "拍框峰值速度", "px/s", True, "all"),
]
