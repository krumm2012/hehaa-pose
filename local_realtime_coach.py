"""Deterministic, local coaching guidance for completed Swing events."""

from __future__ import annotations

from typing import Dict, List, Optional

from swing_quality_policy import effective_quality_warnings
from observation_policy import review_reason
from event_source_timing import PHASE_RULE_EXCLUSION
from coach_rule_contract import OBSERVABLE_2D_THRESHOLDS, automatic_coach_policy, technique_rule_approved


def review_priority(event):
    """Route an abstention to one replay check without assigning a technique grade."""
    quality = event.get("quality_flags") or {}
    if "pose_gaps" in (quality.get("warnings") or []):
        return "先看肩髋和双脚是否清晰入镜"
    if event.get("human_contact_review") == "confirmed":
        contact = "confirmed"
    else:
        contact = event.get("contact_status")
    if contact in ("candidate", "unknown") or event.get("human_contact_review") == "uncertain":
        total = quality.get("ball_contact_window_frames")
        seen = quality.get("ball_contact_window_detection_frames")
        if type(total) is int and total > 0 and type(seen) is int and seen == 0:
            return "先看原片里球有没有被遮住"
        return "先核对球和拍框靠近的那一刻"
    if "source_end_without_settle_confirmation" in (quality.get("warnings") or []):
        return "下次多录到回位完成"
    metrics = (event.get("biomechanics") or {}).get("metrics") or {}
    sequence = metrics.get("kinematic_sequence")
    if isinstance(sequence, dict) and sequence.get("value") in (None, "UNRESOLVED_AT_FRAME_RATE"):
        return "分开回看转髋、转肩和挥拍"
    return "动作证据不足需复核"


class LocalRealtimeCoach:
    """Return one to three concise, evidence-ranked Chinese corrections."""

    HARD_MAX_CHARS = 15
    HARD_MAX_SUGGESTIONS = 3
    DEFAULT_THRESHOLDS = {
        "min_hip_shoulder_separation_deg": 15.0,
        "min_shoulder_turn_deg": 75.0,
        "min_shoulder_turn_change_deg": 10.0,
        "min_preparation_knee_flexion_deg": 12.0,
        "min_arm_extension_deg": OBSERVABLE_2D_THRESHOLDS["min_arm_extension_deg"],
        "min_contact_lateral_body_widths": 0.55,
        "min_weight_transfer_body_widths": 0.08,
        "max_balance_drift_body_widths": 0.65,
        "min_takeback_depth_ratio": 0.35,
        "max_takeback_depth_ratio": 1.80,
        "min_scapular_retraction_ratio": 0.20,
        "min_leg_drive_ratio": 0.15,
        "min_brush_angle_deg": 15.0,
        "min_drop_depth_ratio": 0.25,
        "max_shoulder_roll_deg": 22.0,
        "min_x_factor_3d_deg": 18.0,
    }

    def __init__(
        self,
        max_chars: int = HARD_MAX_CHARS,
        max_suggestions: int = HARD_MAX_SUGGESTIONS,
        min_confidence: float = 0.45,
        thresholds: Optional[Dict] = None,
        enable_2d_observable_rules: bool = False,
    ):
        self.max_chars = min(self.HARD_MAX_CHARS, max(1, int(max_chars)))
        self.max_suggestions = min(
            self.HARD_MAX_SUGGESTIONS,
            max(1, int(max_suggestions)),
        )
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.thresholds = {
            **self.DEFAULT_THRESHOLDS,
            **(thresholds or {}),
        }
        self.enable_2d_observable_rules = bool(enable_2d_observable_rules)

    def configuration(self) -> Dict:
        """Return the effective rules required to reproduce coaching decisions."""
        return {
            "max_chars": self.max_chars,
            "max_suggestions": self.max_suggestions,
            "min_confidence": self.min_confidence,
            "thresholds": dict(self.thresholds),
            "phase_rule_exclusion_reason": PHASE_RULE_EXCLUSION,
            "automatic_coach_policy": automatic_coach_policy(self.enable_2d_observable_rules),
        }

    @classmethod
    def from_configuration(cls, configuration):
        """Restore tunable inputs; recorded policy metadata cannot approve rules."""
        return cls(**{key: value for key, value in (configuration or {}).items()
                      if key in ('max_chars', 'max_suggestions', 'min_confidence', 'thresholds')})

    def advise(self, event: Dict) -> Optional[Dict]:
        """Return the primary recommendation for backward compatibility."""
        advices = self.advise_all(event)
        return advices[0] if advices else None

    def advise_all(self, event: Dict) -> List[Dict]:
        """Return one to three recommendations, each with its own confidence."""
        evidence = event.get("evidence") or {}
        ca = evidence.get("contact_analysis") or (evidence.get("classification_context") or {}).get("contact_analysis") or {}
        is_shadow_swing = bool(
            event.get("is_shadow_swing")
            or ca.get("is_shadow_swing")
            or (ca.get("contact_status") is None and ca.get("has_ball") is False)
        )
        if is_shadow_swing:
            return []

        reason = review_reason(event)
        if reason:
            message = {"unknown_stroke_type": "动作类型需复核", "unconfirmed_contact": "触球候选需确认",
                       "stroke_specific_rubric_unvalidated": "反拍技术规则待复核"}[reason]
            return [self._advice(code=reason, message=message, category="review", confidence=0.0,
                                 evidence={"reason": reason})]

        is_valid_contact = bool(ca.get("is_valid_contact"))
        event_confidence = float(event.get("confidence") or 0.0)
        quality = event.get("quality_flags") or {}
        warnings = effective_quality_warnings(quality)
        blocker = self._blocking_advice(event, quality, warnings)
        if blocker is not None and blocker.get("code") in ("pose_gaps", "low_confidence"):
            return [blocker]

        candidates = self._biomechanical_candidates(event)
        # Model phase counts are observations, not a validated technical rubric.
        # Preserve them in the event; do not turn missing/short counts into cues.
        if candidates:
            candidates.sort(
                key=lambda item: (
                    -int(item.pop("_priority")),
                    -float(item["confidence"]),
                    item["code"],
                )
            )
            selected = []
            groups = set()
            if blocker is not None:
                selected.append(blocker)
            for candidate in candidates:
                group = candidate.pop("_group")
                if group in groups:
                    continue
                groups.add(group)
                selected.append(candidate)
                if len(selected) >= self.max_suggestions:
                    break
            return selected

        if blocker is not None:
            return [blocker]

        if "racket_track_gaps" in warnings:
            return [
                self._advice(
                    code="racket_track_gaps",
                    message="减少球拍遮挡",
                    category="capture",
                    confidence=float(quality.get("racket_frame_ratio") or 0.0),
                    evidence={"racket_frame_ratio": quality.get("racket_frame_ratio")},
                )
            ]
        if "contact_frame_needs_review" in warnings:
            return [
                self._advice(
                    code="contact_frame_needs_review",
                    message="触球位置需复核",
                    category="review",
                    confidence=event_confidence,
                    evidence={"warning": "contact_frame_needs_review"},
                )
            ]
        review_messages = {
            "ball_continuity_disabled": "来球轨迹需复核",
            "static_ball_mask_in_event": "网球识别需复核",
            "mirror_ball_rejection_in_event": "网球识别需复核",
        }
        for warning, message in review_messages.items():
            if warning in warnings:
                if warning in ("static_ball_mask_in_event", "mirror_ball_rejection_in_event") and is_valid_contact:
                    continue
                return [
                    self._advice(
                        code=warning,
                        message=message,
                        category="review",
                        confidence=event_confidence,
                        evidence={"warning": warning},
                    )
                ]
        score_info = event.get("practice_score")
        if score_info is None:
            from practice_score_adapter import resolve_practice_score
            score_info = resolve_practice_score(event)
        if score_info.get("score") is None or not technique_rule_approved('maintain_form'):
            return [self._advice(code="insufficient_technique_evidence", message=review_priority(event),
                                 category="review", confidence=0.0,
                                 evidence={"reason": "no_eligible_technique_score",
                                           "phase_rule_exclusion_reason": PHASE_RULE_EXCLUSION,
                                           "automatic_coach_policy": automatic_coach_policy()})]
        return [
            self._advice(
                code="maintain_form",
                message="动作稳定继续保持",
                category="positive",
                confidence=event_confidence,
                evidence={},
            )
        ]

    def _blocking_advice(
        self,
        event: Dict,
        quality: Dict,
        warnings,
    ) -> Optional[Dict]:
        pose_ratio = float(quality.get("pose_frame_ratio") or 0.0)
        if "pose_gaps" in warnings and pose_ratio < 0.65:
            return self._advice(
                code="pose_gaps",
                message="保持全身清晰入镜",
                category="capture",
                confidence=pose_ratio,
                evidence={"pose_frame_ratio": quality.get("pose_frame_ratio")},
            )
        if "ball_track_gaps" in warnings:
            return self._advice(
                code="ball_track_gaps",
                message="确保来球完整入镜",
                category="capture",
                confidence=float(quality.get("ball_frame_ratio") or 0.0),
                evidence={"ball_frame_ratio": quality.get("ball_frame_ratio")},
            )
        confidence = float(event.get("confidence") or 0.0)
        if confidence < 0.55:
            return self._advice(
                code="low_confidence",
                message="本次动作建议复核",
                category="review",
                confidence=confidence,
                evidence={"event_confidence": confidence},
            )
        return None

    def _biomechanical_candidates(self, event: Dict) -> List[Dict]:
        metrics = (event.get("biomechanics") or {}).get("metrics") or {}
        candidates = []

        def add_low(
            metric_name: str,
            threshold_name: str,
            priority: int,
            code: str,
            message: str,
            focus: str,
            group: str,
        ) -> None:
            metric = metrics.get(metric_name) or {}
            value = self._float(metric.get("value"))
            metric_confidence = self._float(metric.get("confidence"))
            threshold = float(self.thresholds[threshold_name])
            if (
                not technique_rule_approved(code, self.enable_2d_observable_rules)
                or value is None
                or metric_confidence is None
                or metric_confidence < self.min_confidence
                or metric.get("coach_eligible") is not True
                or value >= threshold
            ):
                return
            candidates.append(
                self._biomechanical_advice(
                    event,
                    metric,
                    priority,
                    code,
                    message,
                    focus,
                    group,
                    threshold,
                )
            )

        def add_high(
            metric_name: str,
            threshold_name: str,
            priority: int,
            code: str,
            message: str,
            focus: str,
            group: str,
        ) -> None:
            metric = metrics.get(metric_name) or {}
            value = self._float(metric.get("value"))
            metric_confidence = self._float(metric.get("confidence"))
            threshold = float(self.thresholds[threshold_name])
            if (
                not technique_rule_approved(code, self.enable_2d_observable_rules)
                or value is None
                or metric_confidence is None
                or metric_confidence < self.min_confidence
                or metric.get("coach_eligible") is not True
                or value <= threshold
            ):
                return
            candidates.append(
                self._biomechanical_advice(
                    event,
                    metric,
                    priority,
                    code,
                    message,
                    focus,
                    group,
                    threshold,
                )
            )

        add_low(
            "contact_lateral_distance",
            "min_contact_lateral_body_widths",
            96,
            "contact_too_close",
            "击球点离身体远些",
            "contact_position",
            "contact_position",
        )
        # 算法2.0: 动力学链传递异常/断裂
        kseq = metrics.get("kinematic_sequence") or {}
        kseq_val = str(kseq.get("value") or "").upper()
        kseq_conf = self._float(kseq.get("confidence"))
        if (
            technique_rule_approved('disconnected_kinetic_chain', self.enable_2d_observable_rules)
            and kseq_val in ("DISCONNECTED", "SUBOPTIMAL")
            and kseq_conf is not None
            and kseq_conf >= self.min_confidence
            and kseq.get("coach_eligible") is True
        ):
            candidates.append(
                self._ranked_advice(
                    priority=95,
                    code="disconnected_kinetic_chain",
                    message="用身体核心带动球拍发力",
                    category="technique",
                    confidence=kseq_conf,
                    focus="kinetics",
                    group="kinetics",
                    evidence={
                        "sequence_quality": kseq_val,
                        "metric_confidence": kseq_conf,
                    },
                    source="local_rules_v1",
                )
            )
        add_low(
            "arm_extension",
            "min_arm_extension_deg",
            94,
            "limited_arm_extension",
            "挥拍时手臂再舒展",
            "arm_extension",
            "arm_extension",
        )
        add_low(
            "preparation_knee_flexion",
            "min_preparation_knee_flexion_deg",
            93,
            "limited_knee_flexion",
            "准备时适当降低重心",
            "knee_flexion",
            "lower_body",
        )
        add_low(
            "hip_shoulder_separation",
            "min_hip_shoulder_separation_deg",
            92,
            "limited_separation",
            "加大肩髋分离",
            "hip_shoulder_separation",
            "rotation",
        )
        add_high(
            "balance_drift",
            "max_balance_drift_body_widths",
            90,
            "unstable_balance",
            "击球后稳住重心",
            "balance",
            "gravity",
        )
        # 算法2.0: 垂直蹬地发力比不足
        add_low(
            "leg_drive",
            "min_leg_drive_ratio",
            89,
            "limited_leg_drive",
            "击球瞬间双腿蹬地发力",
            "leg_drive",
            "lower_body",
        )
        # 算法2.0: 拍头下潜不足 / 刷球不够
        brush = metrics.get("brush_angle") or {}
        brush_val = self._float(brush.get("value"))
        drop_ratio = self._float(brush.get("drop_depth_ratio"))
        brush_conf = self._float(brush.get("confidence"))
        min_brush = float(self.thresholds.get("min_brush_angle_deg", 15.0))
        min_drop = float(self.thresholds.get("min_drop_depth_ratio", 0.25))
        if (
            technique_rule_approved('limited_brush_drop', self.enable_2d_observable_rules)
            and brush_conf is not None
            and brush_conf >= self.min_confidence
            and brush.get("coach_eligible") is True
            and (
                (brush_val is not None and brush_val < min_brush)
                or (drop_ratio is not None and drop_ratio < min_drop)
            )
        ):
            candidates.append(
                self._ranked_advice(
                    priority=87,
                    code="limited_brush_drop",
                    message="击球前拍头下潜刷球",
                    category="technique",
                    confidence=brush_conf,
                    focus="brush_angle",
                    group="racket_path",
                    evidence={
                        "brush_angle": brush_val,
                        "drop_depth_ratio": drop_ratio,
                        "metric_confidence": brush_conf,
                    },
                    source="local_rules_v1",
                )
            )
        add_low(
            "weight_transfer",
            "min_weight_transfer_body_widths",
            86,
            "limited_weight_transfer",
            "击球时带动重心",
            "balance",
            "gravity",
        )
        add_low(
            "takeback_depth",
            "min_takeback_depth_ratio",
            85,
            "limited_takeback_depth",
            "充分展开后背引拍",
            "takeback_depth",
            "preparation",
        )
        add_high(
            "takeback_depth",
            "max_takeback_depth_ratio",
            84,
            "excessive_takeback_depth",
            "控制后拉幅度前迎击球",
            "takeback_depth",
            "preparation",
        )
        add_low(
            "scapular_retraction",
            "min_scapular_retraction_ratio",
            83,
            "limited_scapular_retraction",
            "转肩蓄力拉开后背",
            "scapular_retraction",
            "rotation",
        )
        add_low(
            "shoulder_turn_change",
            "min_shoulder_turn_change_deg",
            82,
            "limited_shoulder_turn",
            "提前转肩充分引拍",
            "shoulder_turn",
            "rotation",
        )
        add_high(
            "shoulder_roll",
            "max_shoulder_roll_deg",
            81,
            "asymmetric_shoulder_tilt",
            "击球时双肩保持平稳",
            "shoulder_tilt",
            "balance",
        )
        add_low(
            "x_factor_3d",
            "min_x_factor_3d_deg",
            80,
            "limited_3d_x_factor",
            "加大核心肩髋扭转",
            "rotation",
            "rotation",
        )
        return candidates

    def _biomechanical_advice(
        self,
        event: Dict,
        metric: Dict,
        priority: int,
        code: str,
        message: str,
        focus: str,
        group: str,
        threshold: float,
    ) -> Dict:
        metric_confidence = float(metric.get("confidence") or 0.0)
        confidence = metric_confidence
        calibration = event.get("coach_calibration")
        if calibration is None:
            from swing_coach_calibration import calibrate_coaching_event
            calibration = calibrate_coaching_event(event)
        return self._ranked_advice(
            priority=priority,
            code=code,
            message=message,
            category="technique",
            confidence=confidence,
            focus=focus,
            group=group,
            evidence={
                "value": metric.get("value"),
                "unit": metric.get("unit"),
                "threshold": threshold,
                "metric_confidence": metric_confidence,
                "source_frames": metric.get("source_frames") or [],
                "observability": metric.get("observability"),
                "calibration_policy": calibration.get("policy_version"),
                "visible_technique_score_9": calibration.get("visible_technique_score_9"),
            },
            source="local_biomechanics_v2",
        )

    def _ranked_advice(
        self,
        priority: int,
        code: str,
        message: str,
        category: str,
        confidence: float,
        focus: str,
        group: str,
        evidence: Dict,
        source: str,
    ) -> Dict:
        advice = self._advice(
            code=code,
            message=message,
            category=category,
            confidence=confidence,
            evidence=evidence,
            source=source,
        )
        advice["focus"] = focus
        advice["_priority"] = int(priority)
        advice["_group"] = group
        return advice

    def _advice(
        self,
        code: str,
        message: str,
        category: str,
        confidence: float,
        evidence: Dict,
        source: str = "local_rules_v1",
    ) -> Dict:
        return {
            "code": code,
            "message": message[: self.max_chars],
            "category": category,
            "confidence": round(max(0.0, min(1.0, confidence)), 4),
            "source": source,
            "evidence": evidence,
        }

    @staticmethod
    def _float(value) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
