"""Run clip-level activity prediction on a video."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import yaml

from models.activity_lstm import ActivityLSTM
from models.cnn_feature_extractor import CNNFeatureExtractor


def load_clip(video_path: str, seq_len: int = 16, image_size: int = 224) -> torch.Tensor:
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < seq_len:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size))
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("No frames read from video")

    while len(frames) < seq_len:
        frames.append(frames[-1].copy())

    clip = np.stack(frames, axis=0)
    return torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0)


@torch.no_grad()
def predict(video_path: str, config_path: Path) -> Tuple[str, float]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_cfg, train_cfg = cfg["data"], cfg["training"]

    ckpt = torch.load(train_cfg["model_path"], map_location=device)
    classes: List[str] = ckpt.get("classes", data_cfg["classes"])

    cnn = CNNFeatureExtractor(trainable=False).to(device).eval()
    lstm = ActivityLSTM(num_classes=len(classes)).to(device).eval()
    lstm.load_state_dict(ckpt["state_dict"])

    clip = load_clip(video_path, seq_len=data_cfg["seq_len"], image_size=data_cfg["image_size"]).to(device)
    features = cnn.extract_sequence(clip)
    logits = lstm(features)
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = probs.max(dim=0)
    return classes[idx.item()], conf.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    pred, conf = predict(args.video, args.config)
    print(f"Prediction: {pred}\nConfidence: {conf:.4f}")
