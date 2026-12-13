"""
Racket Resolution and Dual-View Mirror Recovery Module.

Decouples racket detection filtering, mirror-view candidate association,
wrist anatomical proximity gating, and temporal decay smoothing from the
main pipeline inference loop into a pure, testable, configurable module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from dual_view_biomechanics import map_mirror_racket_to_front
from joint_racket_2d_analysis import VIEW_AMBIGUITY_RATIO, declared_racket_view
from racket_identity import current_detection, qualified_joints, valid_box, wrist_gap, wrist_view


def _pose_records(pose, frame_id):
    """Pass observation provenance through the same gate as recorded frames."""
    points = {}
    for name, kp in pose.items():
        if isinstance(kp, dict):
            points[name] = kp
        elif kp is not None:
            points[name] = {
                "x": getattr(kp, "x", None), "y": getattr(kp, "y", None),
                "confidence": getattr(kp, "conf", None),
                "observed": getattr(kp, "observed", True),
                "source_frame_id": getattr(kp, "source_frame_id", frame_id),
                "recovered_from_mirror": getattr(kp, "recovered_from_mirror", False),
                "confidence_source": getattr(kp, "confidence_source", "model"),
            }
    return points


@dataclass
class RacketResolutionConfig:
    """Configuration for racket candidate filtering and dual-view recovery."""

    # 镜面区域回退边界 (x_min, y_min, x_max, y_max)
    mirror_fallback_zone: Tuple[float, float, float, float] = (680.0, 0.0, 1580.0, 620.0)
    # 镜中背面球拍候选与后背人体关键点的最大欧氏距离门限 (px)
    back_racket_dist_threshold: float = 250.0
    # 正面机位持拍手腕/手肘的欧氏距离合理门限 (px)
    wrist_proximity_threshold: float = 420.0
    # 镜面区域内被认定为前景真实球拍的严格手腕距离门限 (px, 超过则判定为镜中虚像而非前景直接持拍)
    mirror_overlap_wrist_threshold: float = 180.0
    # 镜面区域外无手腕强约束时的距离惩罚 (px)
    mirror_penalty_dist: float = 200.0
    # 挥拍遮挡/模糊允许的最大时序自愈帧数
    max_missing_smooth_frames: int = 2
    # 时序自愈衰减置信度
    decay_confidence: float = 0.5
    # 镜中补偿球拍置信度缩放系数
    recovered_confidence_scale: float = 0.85
    # 关键点有效性置信度阈值
    min_kp_conf_wrist: float = 0.20
    min_kp_conf_body: float = 0.20
    # 镜中投影映射模式: 'auto' | 'planar_affine' | 'ground_homography' | 'torso_scale'
    mirror_mapping_mode: str = "auto"

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "RacketResolutionConfig":
        if not d:
            return cls()
        sub = d.get("racket_resolution", d)
        zone = sub.get("mirror_fallback_zone", (680.0, 0.0, 1580.0, 620.0))
        if isinstance(zone, (list, tuple)) and len(zone) == 4:
            zone_tup = (float(zone[0]), float(zone[1]), float(zone[2]), float(zone[3]))
        else:
            zone_tup = (680.0, 0.0, 1580.0, 620.0)

        return cls(
            mirror_fallback_zone=zone_tup,
            back_racket_dist_threshold=float(sub.get("back_racket_dist_threshold", 250.0)),
            wrist_proximity_threshold=float(sub.get("wrist_proximity_threshold", 420.0)),
            mirror_overlap_wrist_threshold=float(sub.get("mirror_overlap_wrist_threshold", 180.0)),
            mirror_penalty_dist=float(sub.get("mirror_penalty_dist", 200.0)),
            max_missing_smooth_frames=int(sub.get("max_missing_smooth_frames", 2)),
            decay_confidence=float(sub.get("decay_confidence", 0.5)),
            recovered_confidence_scale=float(sub.get("recovered_confidence_scale", 0.85)),
            min_kp_conf_wrist=float(sub.get("min_kp_conf_wrist", 0.20)),
            min_kp_conf_body=float(sub.get("min_kp_conf_body", 0.20)),
            mirror_mapping_mode=str(sub.get("mirror_mapping_mode", "auto")),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "RacketResolutionConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return cls.from_dict(data)
        except Exception:
            return cls()


@dataclass
class RacketResolutionResult:
    """Output bundle for resolved racket in a single frame."""

    rackets: List[Dict[str, Any]]
    racket_box: Optional[List[float]]
    is_racket_recovered: bool
    back_racket_box: Optional[List[float]]
    status: str  # 'observed' | 'recovered' | 'decayed' | 'missing'
    missing_count: int
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class RacketResolver:
    """Stateful racket resolver maintaining temporal smoothing across frames."""

    def __init__(self, config: Optional[RacketResolutionConfig] = None):
        self.config = config or RacketResolutionConfig()
        self.last_racket_box: Optional[List[float]] = None
        self.last_racket_entry: Optional[Dict[str, Any]] = None
        self.racket_missing_count: int = 0

    def reset(self) -> None:
        self.last_racket_box = None
        self.last_racket_entry = None
        self.racket_missing_count = 0

    def is_in_mirror(
        self,
        rx_c: float,
        ry_c: float,
        frame_w: int,
        frame_h: int,
        dual_view_mgr: Optional[Any] = None,
    ) -> bool:
        if dual_view_mgr is not None and hasattr(dual_view_mgr, "is_point_in_mirror"):
            return bool(dual_view_mgr.is_point_in_mirror(rx_c, ry_c, frame_w, frame_h))
        x_min, y_min, x_max, y_max = self.config.mirror_fallback_zone
        return (x_min <= rx_c <= x_max) and (y_min <= ry_c <= y_max)

    def resolve(
        self,
        raw_rackets: Optional[List[Dict[str, Any]]],
        front_pose: Optional[Dict[str, Any]] = None,
        back_pose: Optional[Dict[str, Any]] = None,
        fused_pose: Optional[Dict[str, Any]] = None,
        frame_idx: int = 0,
        source_time: Optional[Dict[str, Any]] = None,
        frame_size: Tuple[int, int] = (1920, 1080),
        dual_view_mgr: Optional[Any] = None,
        racket_tracker: Optional[Any] = None,
        detector: Optional[Any] = None,
        base_diagnostics: Optional[Dict[str, Any]] = None,
        pose_res: Optional[Any] = None,
        ground_calibration: Optional[Dict[str, Any]] = None,
    ) -> RacketResolutionResult:
        """
        核心解算方法：综合正面模型检测、时序跟踪、镜中虚像关联与衰减平滑。
        """
        if pose_res is not None:
            if front_pose is None:
                front_pose = getattr(pose_res, "front_pose_orig", None)
            if back_pose is None:
                back_pose = getattr(pose_res, "back_pose_orig", None)
            if fused_pose is None:
                fused_pose = getattr(pose_res, "fused_pose_orig", None)

        front_pose = front_pose or {}
        back_pose = back_pose or {}
        fused_pose = fused_pose or {}

        racket_diagnostics = dict(base_diagnostics or {})
        frame_w, frame_h = frame_size

        # Resolve the view before tracker.select() can commit an anchor. A front
        # player can occlude the mirror, so polygon membership alone is insufficient.
        front_points = _pose_records(front_pose, frame_idx)
        back_points = _pose_records(back_pose, frame_idx)
        wrist_threshold = max(.35, self.config.min_kp_conf_wrist)
        front_wrists = qualified_joints(front_points, frame_idx, {"wrist"}, wrist_threshold)
        back_wrists = qualified_joints(back_points, frame_idx, {"wrist"}, wrist_threshold)
        wrists = front_wrists or qualified_joints(front_points, frame_idx, {"elbow"}, wrist_threshold)
        back_body = back_wrists or qualified_joints(
            back_points, frame_idx, {"elbow", "shoulder", "hip"}, self.config.min_kp_conf_body)
        margin = math.hypot(frame_w, frame_h) * VIEW_AMBIGUITY_RATIO
        back_racket_entry = None
        front_candidates = []
        decisions = []
        for index, item in enumerate(raw_rackets or []):
            decision = {"candidate_index": index, "view": None}
            decisions.append(decision)
            if not current_detection(item, frame_idx) or not valid_box(item.get("box")):
                decision["reason"] = "invalid_or_stale_detection"
                continue
            box = item["box"]
            center = (box[0]/2 + box[2]/2, box[1]/2 + box[3]/2)
            inside = self.is_in_mirror(*center, frame_w, frame_h, dual_view_mgr)
            declared = declared_racket_view(item)
            if declared == "conflict" or item.get("measurement_eligible") is False:
                decision["reason"] = "ineligible_detection"
                continue
            dist = min((math.dist(center, p) for p in wrists), default=math.inf)
            if inside or declared == "back":
                vote = wrist_view(box, front_wrists, back_wrists, margin)
                decision.update(
                    front_wrist_gap_px=wrist_gap(box, front_wrists) if front_wrists else None,
                    back_wrist_gap_px=wrist_gap(box, back_wrists) if back_wrists else None,
                )
                if vote == "ambiguous" or (declared in ("front", "back") and vote and vote != declared):
                    decision["reason"] = "competing_views"
                    continue
                if (declared == "back" or vote != "front"
                        or dist > self.config.mirror_overlap_wrist_threshold):
                    # No front match: only a supported, distinct mirror candidate
                    # can supply a display-only projection.
                    dist_b = min((math.dist(center, p) for p in back_body), default=math.inf)
                    if (inside and declared != "front" and vote != "front"
                            and dist_b <= self.config.back_racket_dist_threshold):
                        decision.update(view="back", reason="mirror_body_proximity")
                        if back_racket_entry is None or dist_b < back_racket_entry[0]:
                            back_racket_entry = (dist_b, item)
                    else:
                        decision["reason"] = "no_supported_view"
                    continue
            decision.update(view="front", reason="front_wrist_overlap" if inside else "outside_mirror")
            if not wrists:
                dist = 0.
            elif dist > self.config.wrist_proximity_threshold:
                dist += self.config.mirror_penalty_dist
            front_candidates.append((dist, item, decision, inside))

        # A missing second wrist must not let a higher-scoring reflection win.
        # Only displace an in-mirror box when a strong front alternative is
        # clearly closer by both edge and center. A hand can be far from the
        # center of the real racket, especially during the follow-through.
        high = getattr(racket_tracker, "high", .5)
        strong = [(distance, wrist_gap(item["box"], front_wrists))
                  for distance, item, _, _ in front_candidates if item.get("confidence", 0.) >= high]
        valid_rackets = []
        mirror_boxes = set()
        for distance, item, decision, inside in front_candidates:
            if inside and any(
                other_distance + margin < distance and other_gap + margin < decision["front_wrist_gap_px"]
                for other_distance, other_gap in strong
            ):
                decision.update(view=None, reason="closer_front_candidate")
                continue
            valid_rackets.append((distance, item))
            if inside:
                mirror_boxes.add(tuple(item["box"]))

        back_racket_box = list(back_racket_entry[1]["box"]) if back_racket_entry else None
        racket_diagnostics["view_assignment"] = decisions
        if racket_tracker is not None:
            selected, temporal_diagnostics = racket_tracker.select(
                [item for _, item in valid_rackets], front_points, frame_idx, source_time, frame_size,
                mirror_boxes=mirror_boxes)
            valid_rackets = [(0., selected)] if selected else []
            racket_diagnostics["temporal_tracking"] = temporal_diagnostics
            if detector is not None:
                racket_diagnostics["model_candidates"] = dict(
                    (getattr(detector, "last_parse_diagnostics", {}) or {}).get("racket") or {}
                )

        # Display can hold the last box briefly even when the only arm is stale.
        # This contextual hint must never qualify a candidate or seed the tracker.
        can_hold_display = (
            self.last_racket_box is not None
            and self.racket_missing_count < self.config.max_missing_smooth_frames
            and any(name.endswith(("_wrist", "_elbow")) for name in front_points)
        )
        is_racket_recovered = False
        status = "missing"

        if valid_rackets:
            valid_rackets.sort(key=lambda x: x[0])
            racket = [{**item[1], "observed": True, "source_frame_id": frame_idx} for item in valid_rackets]
            racket_box = valid_rackets[0][1].get("box")
            self.last_racket_box = racket_box
            self.last_racket_entry = racket[0]
            self.racket_missing_count = 0
            is_racket_recovered = False
            status = "observed"

        elif back_racket_box is not None:
            # 正面引拍躯干遮挡球拍：利用镜中背面球拍进行空间投影补偿自愈
            method_to_use = self.config.mirror_mapping_mode
            mapped_front_box = map_mirror_racket_to_front(
                back_racket_box,
                front_pose or fused_pose,
                back_pose,
                ground_calibration=ground_calibration,
                method=method_to_use,
            )
            if mapped_front_box is not None:
                base_conf = float(back_racket_entry[1].get("confidence", 0.6)) if back_racket_entry else 0.6
                recovered_racket = {
                    "box": list(mapped_front_box),
                    "confidence": round(base_conf * self.config.recovered_confidence_scale, 3),
                    "observed": False,
                    "measurement_eligible": False,
                    "recovered_from_mirror": True,
                    "source_frame_id": frame_idx,
                    "source_mirror_box": list(back_racket_box),
                }
                if back_racket_entry[1].get('source') == 'racket_pose_model':
                    recovered_racket.update(source='racket_pose_model',measurement_eligible=False,
                        recovery_source_frame_id=back_racket_entry[1].get('source_frame_id'))
                racket = [recovered_racket]
                racket_box = list(mapped_front_box)
                self.last_racket_box = racket_box
                self.last_racket_entry = racket[0]
                self.racket_missing_count = 0
                is_racket_recovered = True
                status = "recovered"

        if status == "missing" and can_hold_display:
            # 挥拍动作模糊短时平滑自愈（最多保持 max_missing_smooth_frames 帧）
            self.racket_missing_count += 1
            racket_box = list(self.last_racket_box)
            decayed = dict(self.last_racket_entry) if self.last_racket_entry else {"box": racket_box, "confidence": self.config.decay_confidence}
            decayed["observed"] = False
            decayed["measurement_eligible"] = False
            racket = [decayed]
            status = "decayed"

        elif status == "missing":
            self.racket_missing_count += 1
            racket = []
            racket_box = None
            status = "missing"

        racket_diagnostics["resolution_status"] = status
        racket_diagnostics["is_racket_recovered"] = is_racket_recovered
        racket_diagnostics["missing_count"] = self.racket_missing_count
        racket_diagnostics["back_racket_box"] = back_racket_box

        return RacketResolutionResult(
            rackets=racket,
            racket_box=racket_box,
            is_racket_recovered=is_racket_recovered,
            back_racket_box=back_racket_box,
            status=status,
            missing_count=self.racket_missing_count,
            diagnostics=racket_diagnostics,
        )
