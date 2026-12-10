"""Front-view candidate selection (eye boxes + Ultralytics / Core ML candidates).

Moved verbatim from dual_pose_estimator.py:DualPoseEstimator; bound back as methods."""

from __future__ import annotations

from dual_view_manager import DualViewCropInfo
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


def extract_eye_boxes_from_kpts_list(
    self, kpts_list: List[Dict[str, Any]], h: int, w: int
) -> List[Tuple[int, int, int, int]]:
    """从 Core ML 关键点列表中提取人脸眼睛隐私遮挡区域（区域判断：仅针对下半部真实人脸）。"""
    boxes: List[Tuple[int, int, int, int]] = []
    for p in kpts_list:
        le = p.get("left_eye")
        re = p.get("right_eye")
        nose = p.get("nose")

        pts = [pt for pt in (le, re, nose) if pt is not None]
        if not pts:
            continue

        # 区域判断：背面视口中，真实人脸仅出现在画面下半部前景闯入区 (y > 0.40 * h)
        avg_y = sum(pt[1] for pt in pts) / len(pts)
        if avg_y <= 0.40 * h:
            continue

        eye_pts = [pt for pt in (le, re) if pt is not None]
        if not eye_pts:
            # 只有鼻子，根据鼻子估算眼睛位置
            cx, cy = int(nose[0]), int(nose[1] - 25)
            dist = 32.0
        else:
            xs = [pt[0] for pt in eye_pts]
            ys = [pt[1] for pt in eye_pts]
            cx = int(sum(xs) / len(xs))
            cy = int(sum(ys) / len(ys))
            if le is not None and re is not None:
                dist = float(np.hypot(le[0] - re[0], le[1] - re[1]))
            elif nose is not None:
                dist = float(np.hypot(eye_pts[0][0] - nose[0], eye_pts[0][1] - nose[1])) * 1.1
            else:
                dist = 32.0

        bar_w = int(max(60.0, dist * 2.2))
        bar_h = int(max(16.0, dist * 0.7))
        x1 = max(0, cx - bar_w // 2)
        x2 = min(w, cx + bar_w // 2)
        y1 = max(0, cy - bar_h // 2)
        y2 = min(h, cy + bar_h // 2)
        boxes.append((x1, y1, x2, y2))
    return boxes


def extract_eye_boxes_from_kp_data(
    self, kp_data: np.ndarray, h: int, w: int
) -> List[Tuple[int, int, int, int]]:
    """从 Ultralytics 姿态输出中提取人脸眼睛隐私遮挡区域（区域判断：仅针对下半部真实人脸）。"""
    boxes: List[Tuple[int, int, int, int]] = []
    for p in kp_data:
        conf_th = self.conf_threshold
        has_nose = p.shape[0] > 0 and (p.shape[1] <= 2 or p[0, 2] >= conf_th)
        has_le = p.shape[0] > 1 and (p.shape[1] <= 2 or p[1, 2] >= conf_th)
        has_re = p.shape[0] > 2 and (p.shape[1] <= 2 or p[2, 2] >= conf_th)

        nose = (float(p[0, 0]), float(p[0, 1])) if has_nose else None
        le = (float(p[1, 0]), float(p[1, 1])) if has_le else None
        re = (float(p[2, 0]), float(p[2, 1])) if has_re else None

        pts = [pt for pt in (le, re, nose) if pt is not None]
        if not pts:
            continue

        # 区域判断：背面视口中，真实人脸仅出现在画面下半部前景闯入区 (y > 0.40 * h)
        avg_y = sum(pt[1] for pt in pts) / len(pts)
        if avg_y <= 0.40 * h:
            continue

        eye_pts = [pt for pt in (le, re) if pt is not None]
        if not eye_pts:
            cx, cy = int(nose[0]), int(nose[1] - 25)
            dist = 32.0
        else:
            xs = [pt[0] for pt in eye_pts]
            ys = [pt[1] for pt in eye_pts]
            cx = int(sum(xs) / len(xs))
            cy = int(sum(ys) / len(ys))
            if le is not None and re is not None:
                dist = float(np.hypot(le[0] - re[0], le[1] - re[1]))
            elif nose is not None:
                dist = float(np.hypot(eye_pts[0][0] - nose[0], eye_pts[0][1] - nose[1])) * 1.1
            else:
                dist = 32.0

        bar_w = int(max(60.0, dist * 2.2))
        bar_h = int(max(16.0, dist * 0.7))
        x1 = max(0, cx - bar_w // 2)
        x2 = min(w, cx + bar_w // 2)
        y1 = max(0, cy - bar_h // 2)
        y2 = min(h, cy + bar_h // 2)
        boxes.append((x1, y1, x2, y2))
    return boxes


def select_front_candidate_ultralytics(
    self,
    kp_data: np.ndarray,
    h: int,
    w: int,
    crop_info: Optional[DualViewCropInfo] = None,
    is_point_in_mirror_fn: Optional[Callable[[float, float], bool]] = None,
) -> Optional[np.ndarray]:
    """
    正面机位候选人筛选：在多候选人场景中准确识别球场真实前景选手，坚决排除后墙镜面虚影。
    综合多边形几何碰撞、画面垂直深度、人体尺度及帧间时序连续性进行动态评分。
    """
    if len(kp_data) == 0:
        return None

    scored_candidates = []
    for p in kp_data:
        valid_mask = p[:, 2] >= self.conf_threshold if p.shape[1] > 2 else np.ones(len(p), dtype=bool)
        valid_pts = p[valid_mask]
        if len(valid_pts) < 4:
            continue

        min_x = float(np.min(valid_pts[:, 0]))
        max_x = float(np.max(valid_pts[:, 0]))
        min_y = float(np.min(valid_pts[:, 1]))
        max_y = float(np.max(valid_pts[:, 1]))
        cand_h = max_y - min_y
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0

        # 1. 镜面多边形与几何碰撞检测 (最高优先级)
        is_mirror = False
        if crop_info is not None and is_point_in_mirror_fn is not None:
            orig_cx, orig_cy = crop_info.map_to_original(cx, cy)
            orig_bx, orig_by = crop_info.map_to_original(cx, max_y)
            in_mirror_center = bool(is_point_in_mirror_fn(orig_cx, orig_cy))
            in_mirror_bottom = bool(is_point_in_mirror_fn(orig_bx, orig_by))
            # 真实选手的双脚站在球场地面上（底部在镜面多边形下方），绝不是后墙镜中虚影；
            # 只有当底部双脚也完全落在镜面内部，或中心在镜面内且人像位于局部视口上半部/小尺度时，才是后墙镜中倒影。
            if in_mirror_bottom or (in_mirror_center and cy < 0.45 * h and max_y < 0.55 * h):
                is_mirror = True
        elif cy < 0.40 * h and max_y < 0.50 * h:
            # 当无原图多边形回调时，退化为局部视口顶部禁区几何判断
            is_mirror = True

        score = 0.0
        if is_mirror:
            score -= 1000.0  # 镜面虚影重罚，严禁作为正面选手

        # 2. 尺度特征：前景选手更靠近摄像头，像素高度更高
        score += (cand_h / max(1.0, float(h))) * 120.0

        # 3. 接地特征：真实选手双脚踩在球场地面上，在画面的下半部 (y 坐标更大)
        score += (max_y / max(1.0, float(h))) * 100.0

        # 4. 置信度特征
        mean_conf = float(np.mean(valid_pts[:, 2])) if p.shape[1] > 2 else 0.85
        score += mean_conf * 25.0

        # 5. 帧间时序连续性（平滑追踪）
        if self._last_valid_front_pose:
            prev_xs = [kp.x for kp in self._last_valid_front_pose.values()]
            prev_ys = [kp.y for kp in self._last_valid_front_pose.values()]
            if prev_xs and prev_ys:
                pcx = (min(prev_xs) + max(prev_xs)) / 2.0
                pcy = (min(prev_ys) + max(prev_ys)) / 2.0
                dist = float(np.hypot(cx - pcx, cy - pcy))
                norm_dist = dist / max(1.0, float(h))
                if norm_dist < 0.25:
                    score += 30.0 * (1.0 - norm_dist / 0.25)
                elif norm_dist > 0.40:
                    score -= 50.0 * norm_dist

        scored_candidates.append((score, p))

    if not scored_candidates:
        return None

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_candidate = scored_candidates[0]
    # 若最高分仍低于 -500 分，说明所有候选均在镜面内部，拒绝选用镜面虚影
    if best_score < -500.0:
        return None
    return best_candidate


def select_front_candidate_coreml(
    self,
    kpts_list: List[Dict[str, Any]],
    h: int,
    w: int,
    crop_info: Optional[DualViewCropInfo] = None,
    is_point_in_mirror_fn: Optional[Callable[[float, float], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Core ML 正面机位候选人筛选：在多候选人场景中准确识别球场真实前景选手，坚决排除后墙镜面虚影。
    """
    if not kpts_list:
        return None

    scored_candidates = []
    for p in kpts_list:
        pts = [pt for pt in p.values() if pt is not None]
        if len(pts) < 4:
            continue

        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cand_h = max_y - min_y
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0

        is_mirror = False
        if crop_info is not None and is_point_in_mirror_fn is not None:
            orig_cx, orig_cy = crop_info.map_to_original(cx, cy)
            orig_bx, orig_by = crop_info.map_to_original(cx, max_y)
            in_mirror_center = bool(is_point_in_mirror_fn(orig_cx, orig_cy))
            in_mirror_bottom = bool(is_point_in_mirror_fn(orig_bx, orig_by))
            # 真实选手的双脚站在球场地面上（底部在镜面多边形下方），绝不是后墙镜中虚影；
            # 只有当底部双脚也完全落在镜面内部，或中心在镜面内且人像位于局部视口上半部/小尺度时，才是后墙镜中倒影。
            if in_mirror_bottom or (in_mirror_center and cy < 0.45 * h and max_y < 0.55 * h):
                is_mirror = True
        elif cy < 0.40 * h and max_y < 0.50 * h:
            is_mirror = True

        score = 0.0
        if is_mirror:
            score -= 1000.0

        score += (cand_h / max(1.0, float(h))) * 120.0
        score += (max_y / max(1.0, float(h))) * 100.0
        score += 0.85 * 25.0

        if self._last_valid_front_pose:
            prev_xs = [kp.x for kp in self._last_valid_front_pose.values()]
            prev_ys = [kp.y for kp in self._last_valid_front_pose.values()]
            if prev_xs and prev_ys:
                pcx = (min(prev_xs) + max(prev_xs)) / 2.0
                pcy = (min(prev_ys) + max(prev_ys)) / 2.0
                dist = float(np.hypot(cx - pcx, cy - pcy))
                norm_dist = dist / max(1.0, float(h))
                if norm_dist < 0.25:
                    score += 30.0 * (1.0 - norm_dist / 0.25)
                elif norm_dist > 0.40:
                    score -= 50.0 * norm_dist

        scored_candidates.append((score, p))

    if not scored_candidates:
        return None

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_candidate = scored_candidates[0]
    if best_score < -500.0:
        return None
    return best_candidate
