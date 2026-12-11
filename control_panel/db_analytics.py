"""Pure analytics helpers (swing patterns, video presets, fatigue, attribution)."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote
from control_panel.db_common import (
    _GLOBAL_METRIC_SPECS,
    MAX_PLAUSIBLE_RACKET_SPEED_PX_S,
    _VIDEO_SUFFIXES,
    _compute_iqr,
    _safe_float,
)


def _sanitize_racket_speeds(
    contact_val: Any,
    max_val: Any,
) -> Tuple[Optional[float], Optional[float]]:
    c = _safe_float(contact_val)
    m = _safe_float(max_val)
    if c is not None and (c <= 0 or c > MAX_PLAUSIBLE_RACKET_SPEED_PX_S):
        c = None
    if m is not None and (m <= 0 or m > MAX_PLAUSIBLE_RACKET_SPEED_PX_S):
        m = c
    return c, (m if m is not None else c)

def _extract_payload_media_urls(
    payload: Dict[str, Any],
    session_dir: Optional[Path],
    workspace_root: Path,
) -> Tuple[str, str]:
    if session_dir is None:
        return "", ""
    try:
        workspace = workspace_root.resolve()
        directory = (workspace / session_dir).resolve()
        if workspace not in directory.parents:
            return "", ""
    except (OSError, RuntimeError, ValueError):
        return "", ""

    def artifact_url(path_key, url_key, suffixes):
        options = [(directory, payload.get(path_key))]
        url = payload.get(url_key)
        if isinstance(url, str) and url.startswith("/artifacts/"):
            options.append((workspace, unquote(url[len("/artifacts/"):])))
        for root, value in options:
            if not isinstance(value, str) or not value:
                continue
            try:
                path = (root / value).resolve()
                if (directory in path.parents and path.suffix.lower() in suffixes and path.is_file()):
                    return "/artifacts/" + quote(path.relative_to(workspace).as_posix())
            except (OSError, RuntimeError, ValueError):
                continue
        return ""

    return (
        artifact_url("clip_path", "clip_url", _VIDEO_SUFFIXES),
        artifact_url("impact_freeze_path", "impact_freeze_url", {".jpg", ".jpeg", ".png", ".webp"}),
    )

def _extract_swing_warnings(
    payload: Dict[str, Any],
    ev_metrics: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Return (explicit_advice_messages, effective_warning_labels) for one swing."""
    advice_msgs: List[str] = []
    for adv in payload.get("coach_advices") or []:
        if isinstance(adv, dict):
            msg = str(adv.get("message") or adv.get("code") or "").strip()
            if msg:
                advice_msgs.append(msg)
    if advice_msgs:
        return advice_msgs, list(advice_msgs)

    derived: List[str] = []
    turn_v = _safe_float(ev_metrics.get("shoulder_turn_change"))
    ext_v = _safe_float(ev_metrics.get("arm_extension"))
    knee_v = _safe_float(ev_metrics.get("preparation_knee_flexion"))
    drift_v = _safe_float(ev_metrics.get("balance_drift"))
    if turn_v is not None and turn_v < 35.0:
        derived.append("转肩幅度不足 (<35°)")
    if ext_v is not None and ext_v < 110.0:
        derived.append("击球手臂未充分舒展 (<110°)")
    if knee_v is not None and knee_v > 164.0:
        derived.append("准备期直膝蓄力不足 (>164°)")
    if drift_v is not None and drift_v > 0.35:
        derived.append("回位期重心漂移偏大 (>0.35bw)")
    return advice_msgs, derived

def _analyze_side_patterns(
    swings: List[Dict[str, Any]],
    trend_series: List[Dict[str, Any]],
    metrics_out: Dict[str, Any],
    coach_warnings: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Detect cross-session commonalities and contradictions within a single stroke side."""
    total_sessions = len(trend_series)
    commonalities: List[Dict[str, Any]] = []
    contradictions: List[Dict[str, Any]] = []

    if not swings:
        return {"commonalities": commonalities, "contradictions": contradictions}

    # 1. Persistent warnings across multiple sessions
    warn_sessions: Dict[str, set] = {}
    for sw in swings:
        sid = sw["session_id"]
        for w in set(sw.get("warnings") or []):
            warn_sessions.setdefault(w, set()).add(sid)

    for w in coach_warnings:
        msg = w["message"]
        s_cnt = len(warn_sessions.get(msg, set()))
        if s_cnt >= 2 and (s_cnt / max(1, total_sessions) >= 0.5 or w["rate_pct"] >= 40.0):
            commonalities.append(
                {
                    "type": "persistent_flaw",
                    "label": msg,
                    "session_count": s_cnt,
                    "total_sessions": total_sessions,
                    "rate_pct": w["rate_pct"],
                    "summary": f"在 {s_cnt}/{total_sessions} 场训练中反复出现（累计占比 {w['rate_pct']}%）",
                }
            )

    # 2. Metric stability (commonalities) vs cross-session drift & reversals (contradictions)
    for m_key, lbl, unit, _higher_better, scope in _GLOBAL_METRIC_SPECS:
        m = metrics_out.get(m_key)
        if not m:
            continue
        med = float(m["median"])
        iqr = float(m["iqr"])
        c_score = m.get("consistency_score")
        sess_pts = [
            (pt["session_id"], pt["display_time"], float(pt[m_key]), int(pt.get("count") or 0))
            for pt in trend_series
            if pt.get(m_key) is not None
        ]
        if len(sess_pts) < 2:
            if m["count"] >= 3 and c_score is not None and c_score >= 65.0:
                commonalities.append(
                    {
                        "type": "stable_habit",
                        "key": m_key,
                        "label": lbl,
                        "unit": unit,
                        "view_scope": scope,
                        "median": med,
                        "iqr": iqr,
                        "consistency_score": c_score,
                        "session_count": len(sess_pts) or 1,
                        "total_sessions": total_sessions,
                        "summary": f"多拍稳定在 {med} {unit}（±{iqr}，定型度 {c_score}%）",
                    }
                )
            continue

        sess_vals = [p[2] for p in sess_pts]
        sess_iqr = _compute_iqr(sess_vals)
        denom = max(abs(med), 1.0)
        rel_sess_iqr = sess_iqr / denom

        min_pt = min(sess_pts, key=lambda p: p[2])
        max_pt = max(sess_pts, key=lambda p: p[2])
        delta = round(max_pt[2] - min_pt[2], 2)
        rel_spread = abs(delta) / denom
        is_drift = rel_spread >= 0.45 or (c_score is not None and c_score < 55.0 and abs(delta) > 0)

        if (not is_drift) and (
            (c_score is not None and c_score >= 60.0)
            or (c_score is None and len(sess_pts) >= 3 and rel_sess_iqr <= 0.22)
        ):
            commonalities.append(
                {
                    "type": "stable_habit",
                    "key": m_key,
                    "label": lbl,
                    "unit": unit,
                    "view_scope": scope,
                    "median": med,
                    "iqr": iqr,
                    "consistency_score": c_score,
                    "session_count": len(sess_pts),
                    "total_sessions": total_sessions,
                    "summary": f"跨越 {len(sess_pts)} 场稳定保持在 {med} {unit}（±{iqr}{f'，定型度 {c_score}%' if c_score is not None else ''}）",
                }
            )

        if is_drift:
            contradictions.append(
                {
                    "type": "session_drift",
                    "severity": "high" if (rel_spread >= 0.70 or (c_score is not None and c_score < 40.0)) else "medium",
                    "key": m_key,
                    "label": lbl,
                    "unit": unit,
                    "view_scope": scope,
                    "min_session": {"session_id": min_pt[0], "display_time": min_pt[1], "value": round(min_pt[2], 2)},
                    "max_session": {"session_id": max_pt[0], "display_time": max_pt[1], "value": round(max_pt[2], 2)},
                    "delta": delta,
                    "rel_spread_pct": round(rel_spread * 100.0, 1),
                    "consistency_score": c_score,
                    "summary": f"跨场基准明显不一致：{min_pt[1][:16]} 仅 {round(min_pt[2], 2)} {unit}，而 {max_pt[1][:16]} 达到 {round(max_pt[2], 2)} {unit}（极差 +{delta} {unit}）",
                }
            )

        # Early -> Mid -> Recent reversal check (V-shape or ^-shape)
        if len(sess_pts) >= 4:
            k3 = max(1, len(sess_pts) // 3)
            e_m = float(statistics.median([p[2] for p in sess_pts[:k3]]))
            m_m = float(statistics.median([p[2] for p in sess_pts[k3 : 2 * k3]]))
            l_m = float(statistics.median([p[2] for p in sess_pts[2 * k3 :]]))
            leg1 = round(m_m - e_m, 2)
            leg2 = round(l_m - m_m, 2)
            thresh = max(abs(med) * 0.15, abs(delta) * 0.25, 1e-3)
            if leg1 * leg2 < 0 and abs(leg1) >= thresh and abs(leg2) >= thresh:
                direction = "先升高后回落" if leg1 > 0 else "先下降后回升"
                contradictions.append(
                    {
                        "type": "trend_reversal",
                        "severity": "medium",
                        "key": m_key,
                        "label": lbl,
                        "unit": unit,
                        "view_scope": scope,
                        "early_median": round(e_m, 2),
                        "mid_median": round(m_m, 2),
                        "recent_median": round(l_m, 2),
                        "summary": f"前期到近期走势矛盾（{direction}）：早期 {round(e_m, 2)} → 中期 {round(m_m, 2)} → 近期 {round(l_m, 2)} {unit}",
                    }
                )

    dual_cnt = sum(1 for sw in swings if sw.get("view_mode") == "dual_view")
    single_cnt = len(swings) - dual_cnt
    if dual_cnt > 0 and single_cnt > 0:
        contradictions.append(
            {
                "type": "view_heterogeneity",
                "severity": "medium",
                "key": "view_mode",
                "label": "拍摄视角口径混杂",
                "summary": f"包含 {dual_cnt} 拍双视角与 {single_cnt} 拍单视角录像，部分单视角场次缺少镜面纵深指标且投影角略有差异。",
            }
        )

    commonalities.sort(
        key=lambda c: (0 if c["type"] == "persistent_flaw" else 1, -(c.get("session_count") or 0), -(c.get("consistency_score") or 0))
    )
    contradictions.sort(
        key=lambda c: (0 if c.get("severity") == "high" else 1, 0 if c["type"] == "session_drift" else 1, -(c.get("rel_spread_pct") or 0))
    )
    return {"commonalities": commonalities, "contradictions": contradictions}

def _select_video_presets(
    swings: List[Dict[str, Any]],
    contradictions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Select default 2x2 showcase candidates (best/worst, chronological 4, and cross-session conflict 4)."""
    with_media = [sw for sw in swings if sw.get("clip_url") or sw.get("impact_freeze_url")]
    pool = with_media if with_media else swings
    if not pool:
        return {"best": None, "worst": None, "timeline_4": [], "conflict_4": [], "conflict_metric_label": None}

    def _quality_score(sw: Dict[str, Any]) -> Tuple[int, float]:
        has_clip = 1 if sw.get("clip_url") else 0
        spd = _safe_float(sw.get("racket_max_speed_px_s")) or _safe_float(sw.get("racket_speed_px_s"))
        if spd is not None:
            return (has_clip, spd)
        ext = _safe_float(sw.get("arm_extension")) or 0.0
        turn = _safe_float(sw.get("shoulder_turn_change")) or 0.0
        return (has_clip, ext + turn)

    # Prefer items with clip_url and valid speed/posture metrics
    ranked = sorted(pool, key=_quality_score)
    best = ranked[-1]
    worst = ranked[0] if len(ranked) >= 2 else None
    if worst is not None and worst is best:
        worst = None

    n = len(pool)
    if n <= 4:
        indices = list(range(n))
    else:
        indices = [0, round((n - 1) / 3), round(2 * (n - 1) / 3), n - 1]
    timeline_4 = [
        {"session_id": pool[i]["session_id"], "event_id": pool[i]["event_id"]}
        for i in indices
    ]

    # Build cross-session conflict_4 (4 distinct sessions sorted by top conflicting metric)
    top_drift = next((c for c in (contradictions or []) if c.get("type") == "session_drift" and c.get("key")), None)
    sort_key = top_drift["key"] if top_drift else "shoulder_turn_change"
    sort_label = top_drift.get("label") if top_drift else "转肩角度变化"

    by_sess: Dict[str, List[Dict[str, Any]]] = {}
    for sw in pool:
        by_sess.setdefault(sw["session_id"], []).append(sw)

    sess_reps = []
    for sid, group in by_sess.items():
        vals = [float(sw[sort_key]) for sw in group if sw.get(sort_key) is not None]
        if vals:
            med_v = float(statistics.median(vals))
            rep = min(group, key=lambda sw: abs((_safe_float(sw.get(sort_key)) if sw.get(sort_key) is not None else med_v) - med_v))
            sess_reps.append((med_v, rep))
    if len(sess_reps) < 2:
        # Fallback to racket_max_speed_px_s or quality score
        sort_key = "racket_max_speed_px_s"
        sort_label = "拍框峰值速度"
        sess_reps = []
        for sid, group in by_sess.items():
            vals = [_quality_score(sw)[1] for sw in group]
            med_v = float(statistics.median(vals))
            rep = min(group, key=lambda sw: abs(_quality_score(sw)[1] - med_v))
            sess_reps.append((med_v, rep))

    sess_reps.sort(key=lambda item: item[0])
    if len(sess_reps) >= 4:
        m = len(sess_reps)
        c_indices = [0, round((m - 1) / 3), round(2 * (m - 1) / 3), m - 1]
        conflict_4 = [
            {"session_id": sess_reps[i][1]["session_id"], "event_id": sess_reps[i][1]["event_id"]}
            for i in c_indices
        ]
    else:
        picked = [item[1] for item in sess_reps]
        seen_pairs = {(sw["session_id"], sw["event_id"]) for sw in picked}
        for sw in ranked:
            if len(picked) >= 4:
                break
            pair = (sw["session_id"], sw["event_id"])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                picked.append(sw)
        conflict_4 = [{"session_id": sw["session_id"], "event_id": sw["event_id"]} for sw in picked[:4]]

    return {
        "best": {"session_id": best["session_id"], "event_id": best["event_id"]} if best else None,
        "worst": {"session_id": worst["session_id"], "event_id": worst["event_id"]} if worst else None,
        "timeline_4": timeline_4,
        "conflict_4": conflict_4,
        "conflict_metric_label": sort_label,
    }

def _compute_fatigue_split(swings: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(swings) < 4:
        return {"available": False, "reason": "单次有效挥拍不足4拍"}
    mid = len(swings) // 2
    first_half = swings[:mid]
    second_half = swings[mid:]

    def _med(items: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(statistics.median(vals)), 2) if vals else None

    spd1, spd2 = _med(first_half, "racket_max_speed_px_s"), _med(second_half, "racket_max_speed_px_s")
    turn1, turn2 = _med(first_half, "shoulder_turn_change"), _med(second_half, "shoulder_turn_change")
    knee1, knee2 = _med(first_half, "preparation_knee_flexion"), _med(second_half, "preparation_knee_flexion")
    ext1, ext2 = _med(first_half, "arm_extension"), _med(second_half, "arm_extension")

    spd_delta_pct = round(((spd2 - spd1) / max(abs(spd1), 1.0)) * 100.0, 1) if (spd1 and spd2) else None
    turn_delta = round(turn2 - turn1, 1) if (turn1 is not None and turn2 is not None) else None
    knee_delta = round(knee2 - knee1, 1) if (knee1 is not None and knee2 is not None) else None
    ext_delta = round(ext2 - ext1, 1) if (ext1 is not None and ext2 is not None) else None

    tags = []
    if knee_delta is not None and knee_delta > 6.0:
        tags.append(f"后半程屈膝变直 (+{knee_delta}°，下肢疲劳)")
    if turn_delta is not None and turn_delta < -6.0:
        tags.append(f"后半程转肩缩水 ({turn_delta}°)")
    if spd_delta_pct is not None and spd_delta_pct < -8.0:
        tags.append(f"后半程拍速下滑 ({spd_delta_pct}%)")
    if not tags:
        if spd_delta_pct is not None and spd_delta_pct > 5.0:
            tags.append(f"后半程渐入佳境 (拍速 +{spd_delta_pct}%)")
        else:
            tags.append("全程动作保持度良好")

    return {
        "available": True,
        "first_half_count": len(first_half),
        "second_half_count": len(second_half),
        "speed_delta_pct": spd_delta_pct,
        "turn_delta_deg": turn_delta,
        "knee_delta_deg": knee_delta,
        "extension_delta_deg": ext_delta,
        "summary": "；".join(tags),
    }

def _compute_personal_attribution(all_swings: List[Dict[str, Any]]) -> Dict[str, Any]:
    with_speed = [
        sw for sw in all_swings
        if (sw.get("racket_max_speed_px_s") or sw.get("racket_speed_px_s")) is not None
    ]
    if len(with_speed) < 4:
        return {"available": False, "sample_count": len(with_speed)}

    ranked = sorted(
        with_speed,
        key=lambda sw: float(sw.get("racket_max_speed_px_s") or sw.get("racket_speed_px_s") or 0.0),
    )
    k = max(1, len(ranked) // 4)
    bottom_group = ranked[:k]
    top_group = ranked[-k:]

    top_spd = round(
        float(statistics.median([float(s.get("racket_max_speed_px_s") or s.get("racket_speed_px_s")) for s in top_group])),
        1,
    )
    bot_spd = round(
        float(statistics.median([float(s.get("racket_max_speed_px_s") or s.get("racket_speed_px_s")) for s in bottom_group])),
        1,
    )

    factor_specs = [
        ("shoulder_turn_change", "转肩角度变化", "°", True),
        ("hip_shoulder_separation", "肩髋分离角", "°", True),
        ("arm_extension", "持拍侧肘伸展", "°", True),
        ("preparation_knee_flexion", "准备期屈膝角", "°", False),
        ("contact_lateral_distance", "触球离体距离", "bw", True),
        ("weight_transfer", "躯干重心横移", "bw", True),
    ]
    factors = []
    for key, label, unit, higher_better in factor_specs:
        all_vals = [float(s[key]) for s in ranked if s.get(key) is not None]
        top_vals = [float(s[key]) for s in top_group if s.get(key) is not None]
        bot_vals = [float(s[key]) for s in bottom_group if s.get(key) is not None]
        if not top_vals or not bot_vals or len(all_vals) < 4:
            continue
        t_med = float(statistics.median(top_vals))
        b_med = float(statistics.median(bot_vals))
        diff = round(t_med - b_med, 2)
        overall_iqr = max(_compute_iqr(all_vals), abs(float(statistics.median(all_vals))) * 0.08, 1e-3)
        effect = round(abs(diff) / overall_iqr, 2)
        factors.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "top_median": round(t_med, 2),
                "bottom_median": round(b_med, 2),
                "diff": diff,
                "effect_ratio": effect,
                "higher_better": higher_better,
            }
        )

    factors.sort(key=lambda f: f["effect_ratio"], reverse=True)
    top_drivers = factors[:2]
    if top_drivers:
        parts = [
            f"【{d['label']}】（好球 {d['top_median']}{d['unit']} vs 弱球 {d['bottom_median']}{d['unit']}，差异 {('+' if d['diff'] > 0 else '')}{d['diff']}{d['unit']}）"
            for d in top_drivers
        ]
        insight = f"基于该球员 {len(ranked)} 拍个人样本归因：打出个人前25%高质球（中位 {top_spd} px/s）相比后25%弱球（{bot_spd} px/s），差异最显著的发力开关是 " + " 与 ".join(parts) + "。"
    else:
        insight = "样本指标维度尚不足以提取显著归因因子。"

    return {
        "available": True,
        "sample_count": len(ranked),
        "quartile_size": k,
        "top_speed_median": top_spd,
        "bottom_speed_median": bot_spd,
        "factors": factors,
        "insight": insight,
    }
