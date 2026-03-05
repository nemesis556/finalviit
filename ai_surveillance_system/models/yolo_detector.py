"""YOLOv8 detection wrapper."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.35, iou_threshold: float = 0.45):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, frame: np.ndarray) -> List[Dict]:
        results = self.model.predict(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
        dets: List[Dict] = []
        r = results[0]
        names = r.names
        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": names[cls_id],
                }
            )
        return dets
