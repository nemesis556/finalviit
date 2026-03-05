"""Evaluate trained activity model."""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from models.activity_lstm import ActivityLSTM
from models.cnn_feature_extractor import CNNFeatureExtractor
from preprocessing.dataset_loader import ClipFrameDataset


@torch.no_grad()
def main(config_path: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_cfg, train_cfg = cfg["data"], cfg["training"]

    dataset = ClipFrameDataset(
        Path(data_cfg["frames_dir"]),
        classes=data_cfg["classes"],
        seq_len=data_cfg["seq_len"],
        stride=data_cfg["stride"],
        image_size=data_cfg["image_size"],
    )
    loader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=False)

    ckpt = torch.load(train_cfg["model_path"], map_location=device)
    classes = ckpt.get("classes", data_cfg["classes"])

    cnn = CNNFeatureExtractor(trainable=False).to(device).eval()
    lstm = ActivityLSTM(num_classes=len(classes)).to(device).eval()
    lstm.load_state_dict(ckpt["state_dict"])

    y_true, y_pred = [], []
    for clips, labels in loader:
        clips = clips.to(device)
        feats = cnn.extract_sequence(clips)
        logits = lstm(feats)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.tolist())

    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    main(args.config)
