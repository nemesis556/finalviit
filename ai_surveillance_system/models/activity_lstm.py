"""Temporal LSTM classifier for activity recognition."""
from __future__ import annotations

import torch
import torch.nn as nn


class ActivityLSTM(nn.Module):
    def __init__(self, feature_dim: int = 2048, hidden1: int = 512, hidden2: int = 256, num_classes: int = 3):
        super().__init__()
        self.lstm1 = nn.LSTM(feature_dim, hidden1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        last = out[:, -1, :]
        return self.classifier(last)
