"""ResNet50-based frame feature extractor producing 2048-d vectors."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class CNNFeatureExtractor(nn.Module):
    def __init__(self, trainable: bool = False):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.feature_net = nn.Sequential(*list(backbone.children())[:-1])
        for p in self.feature_net.parameters():
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        feat = self.feature_net(x)
        return feat.flatten(1)  # (B, 2048)

    @torch.inference_mode()
    def extract_sequence(self, clip: torch.Tensor) -> torch.Tensor:
        # clip: (B, T, C, H, W)
        b, t, c, h, w = clip.shape
        flat = clip.view(b * t, c, h, w)
        feats = self.forward(flat)
        return feats.view(b, t, -1)
