"""End-to-end surveillance pipeline: detection, tracking, activity, alerts, rendering."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from inference.detect_activity import predict
from models.tracker import SimpleTracker
from models.yolo_detector import YOLODetector
from utils.alerts import format_timestamp, should_alert, zone_intrusion
from utils.video_utils import make_writer, open_video
from utils.visualization import draw_activity, draw_alert, draw_tracks, draw_zone


def run(video_path: str, config_path: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cap = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = cfg["inference"]["output_video"]
    writer = make_writer(output_path, fps, width, height)

    detector = YOLODetector(
        model_name=cfg["detection"]["yolo_model"],
        conf_threshold=cfg["detection"]["conf_threshold"],
        iou_threshold=cfg["detection"]["iou_threshold"],
    )
    tracker = SimpleTracker(
        iou_match_threshold=cfg["tracking"]["iou_match_threshold"],
        max_missing=cfg["tracking"]["max_missing"],
    )

    zone = cfg["inference"].get("restricted_zone", [])
    allowed = set(cfg["detection"]["allowed_classes"])

    heatmap = np.zeros((height, width), dtype=np.float32)
    movement_history = deque(maxlen=120)

    activity, confidence = predict(video_path, config_path)
    print(f"Global activity prediction: {activity} ({confidence:.3f})")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame)
        detections = [d for d in detections if d["class_name"] in allowed]
        tracks = tracker.update(detections)

        centers = []
        for tr in tracks:
            x1, y1, x2, y2 = tr["bbox"]
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            centers.append((cx, cy))
            if 0 <= cy < height and 0 <= cx < width:
                heatmap[cy, cx] += 1.0

        if centers:
            movement_history.append(np.mean(np.array(centers), axis=0))

        motion_score = float(len(tracks)) / 10.0
        suspicious_score = min(1.0, 0.7 * confidence + 0.3 * motion_score)

        alert_msg = ""
        if should_alert(activity, confidence, cfg["inference"]["alert_classes"], cfg["inference"]["suspicious_threshold"]):
            alert_msg = f"⚠ ALERT: {activity} detected @ {format_timestamp(frame_idx, fps)}"
        if zone_intrusion(tracks, zone):
            alert_msg = (alert_msg + " | " if alert_msg else "") + "⚠ ALERT: Restricted zone intrusion"
        if suspicious_score > 0.8:
            alert_msg = (alert_msg + " | " if alert_msg else "") + f"⚠ Suspicious score {suspicious_score:.2f}"

        frame = draw_tracks(frame, tracks)
        frame = draw_activity(frame, activity, confidence)
        frame = draw_zone(frame, zone)
        if alert_msg:
            frame = draw_alert(frame, alert_msg)
            print(alert_msg)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    normalized = (heatmap / (heatmap.max() + 1e-6) * 255).astype(np.uint8)
    cv2.imwrite(str(Path(output_path).with_suffix(".heatmap.jpg")), normalized)
    print(f"Saved annotated video: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    run(args.video, args.config)
