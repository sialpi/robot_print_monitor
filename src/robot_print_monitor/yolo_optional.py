from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import MonitorConfig

YoloBox = Tuple[int, int, int, int, float, str]


@dataclass
class YoloOutput:
    boxes: Dict[str, List[YoloBox]]
    masks: Dict[str, np.ndarray]
    labels: List[str]
    used: bool = False


class OptionalYOLO:
    """Optional Ultralytics YOLO wrapper.

    Works with YOLO detection models, e.g. yolo11n.pt, yolo11s.pt, yolo11m.pt,
    and segmentation models, e.g. yolo11n-seg.pt or a fine-tuned defects model.
    """

    def __init__(self, cfg: MonitorConfig):
        self.cfg = cfg
        self.model = None
        self.available = False
        self.error = ""
        self.frame_i = 0
        self.last_output = YoloOutput({}, {}, [], False)

        if not cfg.use_yolo:
            return

        try:
            from ultralytics import YOLO
            self.model = YOLO(cfg.yolo_model_path)
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.error = str(exc)
            self.available = False

    def detect(self, frame_bgr: np.ndarray) -> YoloOutput:
        if not self.available or self.model is None:
            return YoloOutput({}, {}, [], False)

        self.frame_i += 1
        every = max(1, int(self.cfg.yolo_every_n_frames))
        if self.frame_i % every != 0:
            return self.last_output

        detections: Dict[str, List[YoloBox]] = {}
        masks: Dict[str, np.ndarray] = {}
        labels_seen: List[str] = []

        try:
            results = self.model.predict(
                frame_bgr,
                imgsz=int(self.cfg.yolo_imgsz),
                conf=float(self.cfg.yolo_conf),
                verbose=False,
                device=self.cfg.yolo_device,
            )

            for r in results:
                names = r.names
                if r.boxes is not None:
                    for bi, box in enumerate(r.boxes):
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        cls_id = int(box.cls[0].cpu().item())
                        conf = float(box.conf[0].cpu().item())
                        label = str(names.get(cls_id, cls_id)).lower().strip()
                        x1, y1, x2, y2 = xyxy.tolist()
                        detections.setdefault(label, []).append((x1, y1, x2, y2, conf, label))
                        labels_seen.append(label)

                if self.cfg.yolo_use_segmentation_masks and getattr(r, "masks", None) is not None and r.masks is not None:
                    # r.masks.data: N,H,W; resize each mask back to frame size.
                    mask_data = r.masks.data.cpu().numpy()
                    cls_ids = []
                    if r.boxes is not None:
                        cls_ids = [int(c.cpu().item()) for c in r.boxes.cls]
                    for i, m in enumerate(mask_data):
                        if i >= len(cls_ids):
                            continue
                        label = str(names.get(cls_ids[i], cls_ids[i])).lower().strip()
                        mm = (m > 0.5).astype(np.uint8) * 255
                        mm = cv2.resize(mm, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                        if label not in masks:
                            masks[label] = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
                        masks[label] = cv2.bitwise_or(masks[label], mm)
                        labels_seen.append(label)

            out = YoloOutput(detections, masks, sorted(set(labels_seen)), True)
            self.last_output = out
            return out
        except Exception as exc:  # pragma: no cover
            self.error = str(exc)
            return self.last_output
