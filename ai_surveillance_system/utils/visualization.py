"""Drawing helpers for boxes, IDs, activities and optional restricted zones."""
from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np


def draw_tracks(frame: np.ndarray, tracks: List[dict]) -> np.ndarray:
    for t in tracks:
        x1, y1, x2, y2 = map(int, t["bbox"])
        label = f"ID {t['track_id']} {t['class_name']}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, label, (x1, max(10, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)
    return frame


def draw_activity(frame: np.ndarray, activity: str, confidence: float) -> np.ndarray:
    cv2.putText(
        frame,
        f"Activity: {activity} ({confidence:.2f})",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )
    return frame


def draw_alert(frame: np.ndarray, alert_text: str) -> np.ndarray:
    cv2.putText(frame, alert_text, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return frame


def draw_zone(frame: np.ndarray, zone: Optional[Iterable[Tuple[int, int]]]) -> np.ndarray:
    if zone:
        points = np.array(list(zone), dtype=np.int32)
        cv2.polylines(frame, [points], isClosed=True, color=(0, 165, 255), thickness=2)
    return frame
