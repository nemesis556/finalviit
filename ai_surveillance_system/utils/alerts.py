"""Alert logic for suspicious activities and restricted zone checks."""
from __future__ import annotations

from datetime import timedelta
from typing import Iterable, List, Optional, Tuple


def format_timestamp(frame_idx: int, fps: float) -> str:
    seconds = frame_idx / max(1e-6, fps)
    return str(timedelta(seconds=int(seconds)))


def should_alert(activity: str, confidence: float, alert_classes: List[str], threshold: float) -> bool:
    return activity in alert_classes and confidence >= threshold


def point_in_polygon(point: Tuple[int, int], polygon: Iterable[Tuple[int, int]]) -> bool:
    x, y = point
    poly = list(polygon)
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-6) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def zone_intrusion(tracks: List[dict], zone: Optional[List[Tuple[int, int]]]) -> bool:
    if not zone:
        return False
    for tr in tracks:
        x1, y1, x2, y2 = tr["bbox"]
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if point_in_polygon((cx, cy), zone):
            return True
    return False
