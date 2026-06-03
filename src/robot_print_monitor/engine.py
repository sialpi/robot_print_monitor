from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .actions import ActionManager
from .config import MonitorConfig
from .results import DetectionResult
from .utils import clamp01, crop_roi, largest_component_mask, mask_area_ratio, resize_keep_aspect
from .yolo_optional import OptionalYOLO, YoloOutput


class PrintMonitorEngine:
    def __init__(self, cfg: MonitorConfig):
        self.cfg = cfg
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_part_mask: Optional[np.ndarray] = None
        self.stable_model_prob: Optional[np.ndarray] = None
        self.yolo = OptionalYOLO(cfg)
        self.actions = ActionManager(cfg)
        self.alert_counters = {k: 0 for k in ["spaghetti", "detachment", "voids", "collision", "stripes", "vibration"]}
        self.last_alert_save = 0.0
        self.last_periodic_save = 0.0
        self.frame_counter = 0
        Path(cfg.alert_frames_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.history_csv_path).parent.mkdir(parents=True, exist_ok=True)
        self._ensure_history_header()

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_part_mask = None
        self.stable_model_prob = None
        for k in self.alert_counters:
            self.alert_counters[k] = 0
        self.frame_counter = 0

    def analyze(self, frame_bgr: np.ndarray) -> Tuple[DetectionResult, np.ndarray]:
        self.frame_counter += 1
        cfg = self.cfg
        frame_small = resize_keep_aspect(frame_bgr, cfg.analysis_width)
        roi, roi_rect = crop_roi(frame_small, cfg.roi_x, cfg.roi_y, cfg.roi_w, cfg.roi_h)
        vis = frame_small.copy()

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        yolo_out = self.yolo.detect(roi)
        motion_mask = self._compute_motion_mask(gray)
        head_mask = self._estimate_occluder_mask(motion_mask, yolo_out)
        part_mask = self._estimate_print_mask(gray, head_mask, yolo_out)
        stable_mask = self._update_stable_model(part_mask, head_mask)

        res = DetectionResult()
        res.spaghetti = self._detect_spaghetti(gray, part_mask, stable_mask, head_mask)
        res.detachment = self._detect_detachment(part_mask, stable_mask, head_mask)
        res.voids = self._detect_voids(part_mask, stable_mask, head_mask)
        res.collision = self._detect_collision(part_mask, motion_mask, head_mask)
        res.stripes = self._detect_stripes(gray, part_mask, head_mask)
        res.vibration = self._detect_vibration(gray, part_mask, head_mask)
        self._merge_yolo_scores(res, yolo_out)
        res.yolo_used = bool(yolo_out.used)
        res.yolo_labels = ",".join(yolo_out.labels[:12])

        scores = [res.spaghetti, res.detachment, res.voids, res.collision, res.stripes, res.vibration]
        res.global_risk = clamp01(float(max(scores)) * 0.75 + float(np.mean(scores)) * 0.25)
        res.status, res.message = self._status_from_scores(res)

        self.prev_gray = gray
        self.prev_part_mask = part_mask.copy()

        self._draw_overlay(vis, roi_rect, part_mask, stable_mask, head_mask, res, yolo_out)
        frame_path = self._persist(res, vis)
        self.actions.maybe_run(res, frame_path=frame_path)
        return res, vis

    def _compute_motion_mask(self, gray: np.ndarray) -> np.ndarray:
        if self.prev_gray is None:
            return np.zeros_like(gray)
        diff = cv2.absdiff(gray, self.prev_gray)
        _, mask = cv2.threshold(diff, self.cfg.motion_occlusion_threshold, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask

    def _estimate_occluder_mask(self, motion_mask: np.ndarray, yolo_out: YoloOutput) -> np.ndarray:
        out = np.zeros_like(motion_mask)
        # Prefer segmentation masks if a fine-tuned segmentation model exists.
        for label in ["print_head", "head", "nozzle", "robot_arm", "arm", "extruder"]:
            if label in yolo_out.masks:
                out = cv2.bitwise_or(out, yolo_out.masks[label])
        for label, boxes in yolo_out.boxes.items():
            if any(key in label for key in ["head", "nozzle", "arm", "extruder"]):
                for x1, y1, x2, y2, conf, _ in boxes:
                    cv2.rectangle(out, (x1, y1), (x2, y2), 255, -1)

        # Motion fallback.
        num, labels, stats, _ = cv2.connectedComponentsWithStats(motion_mask, connectivity=8)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            elongated = max(w, h) / max(1, min(w, h)) > 2.5
            large = area > 700
            if large or elongated:
                out[labels == i] = 255

        k = max(3, int(self.cfg.head_ignore_dilate))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(out, kernel, iterations=1)

    def _estimate_print_mask(self, gray: np.ndarray, head_mask: np.ndarray, yolo_out: YoloOutput) -> np.ndarray:
        # If segmentation model gives printed_part/object mask, use it as a strong prior.
        yolo_part = np.zeros_like(gray)
        for label in ["printed_part", "part", "print", "object", "model"]:
            if label in yolo_out.masks:
                yolo_part = cv2.bitwise_or(yolo_part, yolo_out.masks[label])
        for label, boxes in yolo_out.boxes.items():
            if any(key in label for key in ["printed", "part", "object", "model"]):
                for x1, y1, x2, y2, conf, _ in boxes:
                    cv2.rectangle(yolo_part, (x1, y1), (x2, y2), 255, -1)

        eq = cv2.equalizeHist(gray)
        edges = cv2.Canny(eq, 50, 130)
        th = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 4)
        combined = cv2.bitwise_or(edges, th)
        combined[head_mask > 0] = 0
        kernel = np.ones((5, 5), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
        part = largest_component_mask(combined, min_area=self.cfg.stable_min_area)
        if np.count_nonzero(yolo_part) > self.cfg.stable_min_area:
            part = cv2.bitwise_or(part, yolo_part)
        return cv2.dilate(part, kernel, iterations=1)

    def _update_stable_model(self, part_mask: np.ndarray, head_mask: np.ndarray) -> np.ndarray:
        part_float = (part_mask > 0).astype(np.float32)
        if self.stable_model_prob is None:
            self.stable_model_prob = part_float
        else:
            visible = (head_mask == 0).astype(np.float32)
            lr = self.cfg.stable_learning_rate
            self.stable_model_prob = self.stable_model_prob * (1.0 - lr * visible) + part_float * (lr * visible)
        stable = (self.stable_model_prob > 0.38).astype(np.uint8) * 255
        return cv2.morphologyEx(stable, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def _detect_spaghetti(self, gray, part_mask, stable_mask, head_mask) -> float:
        edges = cv2.Canny(gray, 70, 170)
        expected = cv2.dilate(stable_mask, np.ones((17, 17), np.uint8), iterations=1)
        unexpected = cv2.bitwise_not(expected)
        unexpected[head_mask > 0] = 0
        suspicious = cv2.bitwise_and(edges, unexpected)
        edge_density = mask_area_ratio(suspicious)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(suspicious, connectivity=8)
        string_like = 0
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if 8 <= area <= 1200 and max(w, h) / max(1, min(w, h)) > 2.0:
                string_like += 1
        return clamp01(0.55 * clamp01(string_like / 35.0) + 0.45 * clamp01(edge_density / 0.035))

    def _detect_detachment(self, part_mask, stable_mask, head_mask) -> float:
        h, _ = part_mask.shape[:2]
        bed_y = self.cfg.bed_y if 0 < self.cfg.bed_y < h else h - 10
        top, bot = max(0, bed_y - 12), min(h, bed_y + 18)
        visible = head_mask[top:bot, :] == 0
        expected = np.count_nonzero((stable_mask[top:bot, :] > 0) & visible)
        current = np.count_nonzero((part_mask[top:bot, :] > 0) & visible)
        if expected < 100:
            return 0.0
        return clamp01(1.0 - current / max(1, expected))

    def _detect_voids(self, part_mask, stable_mask, head_mask) -> float:
        expected = cv2.erode(stable_mask, np.ones((9, 9), np.uint8), iterations=1)
        missing = cv2.bitwise_and(expected, cv2.bitwise_not(part_mask))
        missing[head_mask > 0] = 0
        missing = cv2.morphologyEx(missing, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        expected_area = np.count_nonzero(expected)
        if expected_area < 1000:
            return 0.0
        return clamp01((np.count_nonzero(missing) / expected_area) / 0.18)

    def _detect_collision(self, part_mask, motion_mask, head_mask) -> float:
        if self.prev_part_mask is None:
            return 0.0
        dilated_part = cv2.dilate(part_mask, np.ones((35, 35), np.uint8), iterations=1)
        near_head = np.count_nonzero((head_mask > 0) & (dilated_part > 0))
        head_proximity = clamp01(near_head / max(1, np.count_nonzero(dilated_part)))
        object_motion = motion_mask.copy()
        object_motion[head_mask > 0] = 0
        part_zone = cv2.dilate(part_mask, np.ones((25, 25), np.uint8), iterations=1)
        object_motion = cv2.bitwise_and(object_motion, part_zone)
        motion_score = clamp01((np.count_nonzero(object_motion) / max(1, np.count_nonzero(part_zone))) / 0.12)
        xor = cv2.bitwise_xor(part_mask, self.prev_part_mask)
        xor[head_mask > 0] = 0
        shape_score = clamp01((np.count_nonzero(xor) / max(1, np.count_nonzero(part_mask))) / 0.18)
        return clamp01(0.45 * head_proximity + 0.35 * motion_score + 0.20 * shape_score)

    def _detect_stripes(self, gray, part_mask, head_mask) -> float:
        valid = (part_mask > 0) & (head_mask == 0)
        if np.count_nonzero(valid) < 1000:
            return 0.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        mag[~valid] = 0
        row_energy = mag.mean(axis=1)
        col_energy = mag.mean(axis=0)
        row_score = float(np.std(row_energy) / (np.mean(row_energy) + 1e-6))
        col_score = float(np.std(col_energy) / (np.mean(col_energy) + 1e-6))
        return clamp01(max(row_score, col_score) / 2.8)

    def _detect_vibration(self, gray, part_mask, head_mask) -> float:
        if self.prev_gray is None:
            return 0.0
        valid = (part_mask > 0) & (head_mask == 0)
        if np.count_nonzero(valid) < 1000:
            return 0.0
        prev_pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=8, mask=valid.astype(np.uint8) * 255)
        if prev_pts is None or len(prev_pts) < 8:
            return 0.0
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, prev_pts, None)
        if next_pts is None or status is None:
            return 0.0
        good_prev = prev_pts[status.flatten() == 1]
        good_next = next_pts[status.flatten() == 1]
        if len(good_prev) < 8:
            return 0.0
        disp = good_next.reshape(-1, 2) - good_prev.reshape(-1, 2)
        magnitudes = np.linalg.norm(disp, axis=1)
        jitter = float(np.std(magnitudes))
        mean_motion = float(np.mean(magnitudes))
        return clamp01((jitter + 0.35 * mean_motion) / 5.0)

    def _merge_yolo_scores(self, res: DetectionResult, yolo_out: YoloOutput) -> None:
        label_map = {
            "spaghetti": "spaghetti",
            "stringing": "spaghetti",
            "detached": "detachment",
            "bed_detachment": "detachment",
            "detached_part": "detachment",
            "void": "voids",
            "hole": "voids",
            "collision": "collision",
            "head_collision": "collision",
            "bad_lines": "stripes",
            "layer_shift": "stripes",
            "underextrusion": "stripes",
            "vibration": "vibration",
            "vibration_artifact": "vibration",
        }
        for label, boxes in yolo_out.boxes.items():
            for key, attr in label_map.items():
                if key in label:
                    best = max((b[4] for b in boxes), default=0.0)
                    setattr(res, attr, max(getattr(res, attr), clamp01(best)))
        for label, mask in yolo_out.masks.items():
            for key, attr in label_map.items():
                if key in label:
                    # Any confident segmentation mask is strong evidence. Area boosts moderate masks.
                    area_boost = clamp01(mask_area_ratio(mask) / 0.015)
                    setattr(res, attr, max(getattr(res, attr), 0.55 + 0.45 * area_boost))

    def _status_from_scores(self, res: DetectionResult) -> Tuple[str, str]:
        checks = [
            ("spaghettificazione", res.spaghetti, self.cfg.spaghetti_threshold),
            ("distacco dal piano", res.detachment, self.cfg.detachment_threshold),
            ("vuoti/mancanza materiale", res.voids, self.cfg.void_threshold),
            ("collisione testina", res.collision, self.cfg.collision_threshold),
            ("righe/layer shift", res.stripes, self.cfg.stripes_threshold),
            ("vibrazioni", res.vibration, self.cfg.vibration_threshold),
        ]
        active = []
        for key, score, th in checks:
            counter_key = key.split()[0].replace("/", "")
            # Map readable names to internal counters.
            if "spag" in key: ck = "spaghetti"
            elif "distacco" in key: ck = "detachment"
            elif "vuoti" in key: ck = "voids"
            elif "collisione" in key: ck = "collision"
            elif "righe" in key: ck = "stripes"
            else: ck = "vibration"
            if score >= th:
                self.alert_counters[ck] += 1
            else:
                self.alert_counters[ck] = 0
            if self.alert_counters[ck] >= self.cfg.consecutive_frames_to_alert:
                active.append(f"{key} {score:.2f}")
        if active or res.global_risk >= self.cfg.global_alert_threshold:
            if not active:
                active = [f"rischio globale {res.global_risk:.2f}"]
            return "ALERT", "; ".join(active)
        if res.global_risk > 0.45:
            return "WARNING", "Anomalia debole: osservare la stampa"
        return "OK", "Stampa apparentemente regolare"

    def _draw_overlay(self, vis, roi_rect, part_mask, stable_mask, head_mask, res: DetectionResult, yolo_out: YoloOutput) -> None:
        x, y, rw, rh = roi_rect
        cv2.rectangle(vis, (x, y), (x + rw, y + rh), (255, 255, 255), 1)
        if self.cfg.bed_y > 0:
            yy = y + self.cfg.bed_y
            cv2.line(vis, (x, yy), (x + rw, yy), (0, 255, 255), 2)

        overlay = vis[y:y + rh, x:x + rw].copy()
        overlay[stable_mask > 0] = (overlay[stable_mask > 0] * 0.65 + np.array([0, 80, 0]) * 0.35).astype(np.uint8)
        overlay[part_mask > 0] = (overlay[part_mask > 0] * 0.60 + np.array([80, 160, 80]) * 0.40).astype(np.uint8)
        overlay[head_mask > 0] = (overlay[head_mask > 0] * 0.50 + np.array([0, 120, 255]) * 0.50).astype(np.uint8)
        vis[y:y + rh, x:x + rw] = overlay

        for label, boxes in yolo_out.boxes.items():
            for x1, y1, x2, y2, conf, _ in boxes:
                cv2.rectangle(vis, (x + x1, y + y1), (x + x2, y + y2), (255, 180, 0), 2)
                cv2.putText(vis, f"{label} {conf:.2f}", (x + x1, max(18, y + y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        panel_w = min(520, max(260, vis.shape[1] - 16))
        panel_x = max(8, vis.shape[1] - panel_w - 8)
        text_x = panel_x + 8
        color = (40, 180, 40) if res.status == "OK" else (40, 180, 230) if res.status == "WARNING" else (40, 40, 230)
        cv2.rectangle(vis, (panel_x, 8), (panel_x + panel_w, 68), (0, 0, 0), -1)
        cv2.putText(vis, f"{res.status}: {res.message[:70]}", (text_x, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
        cv2.putText(vis, f"risk={res.global_risk:.2f} yolo={'yes' if res.yolo_used else 'no'}", (text_x, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

        scores = [
            ("spaghetti", res.spaghetti), ("detach", res.detachment), ("void", res.voids),
            ("collision", res.collision), ("stripes", res.stripes), ("vibration", res.vibration),
        ]
        yy = 92
        for name, score in scores:
            self._draw_score_bar(vis, name, score, text_x, yy)
            yy += 25

    def _draw_score_bar(self, frame, name: str, score: float, x: int, y: int) -> None:
        score = clamp01(score)
        w, h = 165, 15
        color = (40, 180, 40) if score < 0.33 else (40, 180, 230) if score < 0.66 else (40, 40, 230)
        cv2.putText(frame, name, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 90), 1)
        cv2.rectangle(frame, (x, y), (x + int(w * score), y + h), color, -1)
        cv2.putText(frame, f"{score:.2f}", (x + w + 8, y + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    def _ensure_history_header(self) -> None:
        p = Path(self.cfg.history_csv_path)
        if p.exists() and p.stat().st_size > 0:
            return
        with p.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "status", "message", "spaghetti", "detachment", "voids", "collision", "stripes", "vibration", "global_risk", "yolo_used", "yolo_labels"])

    def _persist(self, res: DetectionResult, vis: np.ndarray) -> Optional[str]:
        now = time.time()
        frame_path = None

        # CSV history is useful even when events.jsonl is alert-only.
        with Path(self.cfg.history_csv_path).open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([now, res.status, res.message, res.spaghetti, res.detachment, res.voids, res.collision, res.stripes, res.vibration, res.global_risk, res.yolo_used, res.yolo_labels])

        should_log = True
        if self.cfg.log_alerts_only and res.status == "OK":
            should_log = False
        if not self.cfg.log_ok_frames and res.status == "OK":
            should_log = False
        if should_log:
            with Path(self.cfg.log_path).open("a", encoding="utf-8") as f:
                item = asdict(res)
                item["timestamp"] = now
                f.write(json.dumps(item) + "\n")

        should_save_alert = self.cfg.save_alert_frames and res.status == "ALERT" and (now - self.last_alert_save >= self.cfg.min_seconds_between_alert_frames)
        should_save_periodic = self.cfg.save_every_n_seconds > 0 and (now - self.last_periodic_save >= self.cfg.save_every_n_seconds)
        if should_save_alert or should_save_periodic:
            kind = "alert" if should_save_alert else "periodic"
            out = Path(self.cfg.alert_frames_dir) / f"{kind}_{int(now)}_{res.status.lower()}.jpg"
            cv2.imwrite(str(out), vis)
            frame_path = str(out)
            if should_save_alert:
                self.last_alert_save = now
            if should_save_periodic:
                self.last_periodic_save = now
        return frame_path
