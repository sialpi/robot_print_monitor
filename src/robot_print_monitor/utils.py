from __future__ import annotations

import cv2
import numpy as np


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def resize_keep_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if target_width <= 0 or w <= target_width:
        return frame
    scale = target_width / float(w)
    nh = int(h * scale)
    return cv2.resize(frame, (target_width, nh), interpolation=cv2.INTER_AREA)


def largest_component_mask(binary: np.ndarray, min_area: int = 500) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    best = -1
    best_area = 0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > best_area and area >= min_area:
            best_area = area
            best = i
    if best >= 0:
        out[labels == best] = 255
    return out


def mask_area_ratio(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def crop_roi(frame: np.ndarray, roi_x: int, roi_y: int, roi_w: int, roi_h: int):
    h, w = frame.shape[:2]
    if roi_w <= 0 or roi_h <= 0:
        return frame, (0, 0, w, h)
    x = max(0, min(roi_x, w - 1))
    y = max(0, min(roi_y, h - 1))
    rw = max(1, min(roi_w, w - x))
    rh = max(1, min(roi_h, h - y))
    return frame[y:y + rh, x:x + rw], (x, y, rw, rh)
