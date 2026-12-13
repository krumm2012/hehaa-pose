"""Draw the ROI / mirror overlay preview frame.

Bound to LocalPipelineController as a method."""

from __future__ import annotations

import cv2
import numpy as np
from typing import Any, Dict
from control_panel.settings import sort_points_tl_tr_br_bl


def draw_roi_preview(
    self,
    frame,
    stream: Dict[str, Any],
):
    height, width = frame.shape[:2]
    preview = frame.copy()
    configured_width, configured_height = stream.get("frame_size") or [
        width,
        height,
    ]
    scale_x = width / max(1, int(configured_width or width))
    scale_y = height / max(1, int(configured_height or height))
    points = np.asarray(
        [
            [
                int(round(point[0] * scale_x)),
                int(round(point[1] * scale_y)),
            ]
            for point in stream.get("points") or []
        ],
        dtype=np.int32,
    )
    if len(points) >= 3:
        overlay = preview.copy()
        cv2.fillPoly(overlay, [points], (0, 210, 255))
        preview = cv2.addWeighted(overlay, 0.13, preview, 0.87, 0)
        cv2.polylines(
            preview,
            [points],
            True,
            (0, 235, 255),
            max(2, int(round(width / 900))),
            cv2.LINE_AA,
        )
        for index, point in enumerate(points, start=1):
            x, y = int(point[0]), int(point[1])
            cv2.circle(preview, (x, y), 7, (30, 240, 70), -1)
            cv2.putText(
                preview,
                f"P{index}",
                (x + 9, y - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (30, 240, 70),
                2,
                cv2.LINE_AA,
            )

    # 绘制镜面反射排除区域（阻断镜中球与虚影）
    mirror_poly = stream.get("mirror_view", {}).get("polygon") or []
    if len(mirror_poly) >= 3:
        m_pts = np.asarray(
            [
                [
                    int(round(float(p[0]) * width)),
                    int(round(float(p[1]) * height)),
                ]
                for p in mirror_poly
            ],
            dtype=np.int32,
        )
        m_overlay = preview.copy()
        cv2.fillPoly(m_overlay, [m_pts], (0, 0, 200))
        preview = cv2.addWeighted(m_overlay, 0.22, preview, 0.78, 0)
        cv2.polylines(preview, [m_pts], True, (0, 0, 255), max(2, int(round(width / 900))), cv2.LINE_AA)
        sorted_m_pts = sort_points_tl_tr_br_bl(m_pts.tolist()) if len(m_pts) == 4 else m_pts
        for index, point in enumerate(sorted_m_pts, start=1):
            x, y = int(point[0]), int(point[1])
            cv2.circle(preview, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                preview,
                f"M{index}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    mask = stream.get("mirror_view", {}).get("mask_polygon") or []
    zones = [np.rint(np.asarray(poly) * [scale_x, scale_y]).astype(np.int32)
             for poly in stream.get("exclusion_polygons") or [] if len(poly) >= 3]
    if len(mask) >= 3:
        zones.append(np.rint(np.asarray(mask) * [width, height]).astype(np.int32))
    for zone in zones:
        overlay = preview.copy()
        cv2.fillPoly(overlay, [zone], (240, 70, 195))
        preview = cv2.addWeighted(overlay, .32, preview, .68, 0)
        cv2.polylines(preview, [zone], True, (255, 105, 215), 4, cv2.LINE_AA)

    # Keep every landmark visible. Source and revision are shown outside the image.
    max_width = 1600
    if width > max_width:
        scale = max_width / width
        preview = cv2.resize(
            preview,
            (max_width, int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return preview
