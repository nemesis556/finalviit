"""Train clip-based activity model (CNN features + LSTM)."""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from models.activity_lstm import ActivityLSTM
from models.cnn_feature_extractor import CNNFeatureExtractor
from preprocessing.dataset_loader import ClipFrameDataset, split_indices


def train_epoch(loader, cnn, lstm, criterion, optimizer, device):
    cnn.eval()
    lstm.train()
    total_loss, correct, total = 0.0, 0, 0
    for clips, labels in tqdm(loader, desc="train", leave=False):
        clips, labels = clips.to(device), labels.to(device)
        with torch.no_grad():
            feats = cnn.extract_sequence(clips)
        logits = lstm(feats)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def eval_epoch(loader, cnn, lstm, criterion, device):
    cnn.eval()
    lstm.eval()
    total_loss, correct, total = 0.0, 0, 0
    for clips, labels in tqdm(loader, desc="val", leave=False):
        clips, labels = clips.to(device), labels.to(device)
        feats = cnn.extract_sequence(clips)
        logits = lstm(feats)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(1, total), correct / max(1, total)


def main(config_path: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data_cfg, train_cfg = cfg["data"], cfg["training"]
    dataset = ClipFrameDataset(
        frames_root=Path(data_cfg["frames_dir"]),
        classes=data_cfg["classes"],
        seq_len=data_cfg["seq_len"],
        stride=data_cfg["stride"],
        image_size=data_cfg["image_size"],
    )
    splits = split_indices(len(dataset), val_ratio=0.2, seed=cfg["project"]["seed"])
    train_ds, val_ds = Subset(dataset, splits["train"]), Subset(dataset, splits["val"])

    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=train_cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"], shuffle=False, num_workers=train_cfg["num_workers"])

    cnn = CNNFeatureExtractor(trainable=False).to(device)
    lstm = ActivityLSTM(num_classes=len(data_cfg["classes"])).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(lstm.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])

    best_val = float("inf")
    patience_ctr = 0
    model_path = Path(train_cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(train_cfg["epochs"]):
        tr_loss, tr_acc = train_epoch(train_loader, cnn, lstm, criterion, optimizer, device)
        va_loss, va_acc = eval_epoch(val_loader, cnn, lstm, criterion, device)
        print(f"Epoch {epoch+1}/{train_cfg['epochs']} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_loss < best_val:
            best_val = va_loss
            patience_ctr = 0
            torch.save({"state_dict": lstm.state_dict(), "classes": data_cfg["classes"]}, model_path)
            print(f"Saved checkpoint: {model_path}")
        else:
            patience_ctr += 1
            if patience_ctr >= train_cfg["early_stopping_patience"]:
                print("Early stopping triggered.")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    main(args.config)
