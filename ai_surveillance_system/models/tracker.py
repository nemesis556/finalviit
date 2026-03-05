"""Simple IoU multi-object tracker (DeepSORT-style API fallback)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


@dataclass
class Track:
    track_id: int
    bbox: List[float]
    class_name: str
    miss_count: int = 0


class SimpleTracker:
    def __init__(self, iou_match_threshold: float = 0.3, max_missing: int = 30):
        self.iou_match_threshold = iou_match_threshold
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[Dict]) -> List[Dict]:
        used_det = set()
        for tid, track in list(self.tracks.items()):
            best_iou, best_idx = 0.0, -1
            for i, det in enumerate(detections):
                if i in used_det:
                    continue
                score = iou(track.bbox, det["bbox"])
                if score > best_iou:
                    best_iou, best_idx = score, i
            if best_iou >= self.iou_match_threshold:
                det = detections[best_idx]
                track.bbox = det["bbox"]
                track.class_name = det["class_name"]
                track.miss_count = 0
                used_det.add(best_idx)
            else:
                track.miss_count += 1

            if track.miss_count > self.max_missing:
                del self.tracks[tid]

        for i, det in enumerate(detections):
            if i in used_det:
                continue
            self.tracks[self.next_id] = Track(self.next_id, det["bbox"], det["class_name"])
            self.next_id += 1

        outputs = []
        for tr in self.tracks.values():
            outputs.append({"track_id": tr.track_id, "bbox": tr.bbox, "class_name": tr.class_name})
        return outputs
