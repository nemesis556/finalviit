"""PyTorch dataset utilities for clip-based activity recognition."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.frame_sampling import make_clips


class ClipFrameDataset(Dataset):
    def __init__(
        self,
        frames_root: Path,
        classes: Sequence[str],
        seq_len: int = 16,
        stride: int = 10,
        image_size: int = 224,
    ) -> None:
        self.frames_root = Path(frames_root)
        self.classes = list(classes)
        self.seq_len = seq_len
        self.stride = stride
        self.image_size = image_size
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: List[Tuple[List[Path], int]] = []
        self._index_samples()

    def _index_samples(self) -> None:
        for class_name in self.classes:
            class_dir = self.frames_root / class_name
            frames = sorted(class_dir.glob("*.jpg"))
            for clip in make_clips(frames, seq_len=self.seq_len, stride=self.stride):
                self.samples.append((clip, self.class_to_idx[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def _read_frame(self, frame_path: Path) -> np.ndarray:
        img = cv2.imread(str(frame_path))
        if img is None:
            raise RuntimeError(f"Unable to read frame: {frame_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = img.astype(np.float32) / 255.0
        return img

    def __getitem__(self, idx: int):
        clip_paths, label = self.samples[idx]
        clip = np.stack([self._read_frame(p) for p in clip_paths], axis=0)
        clip_tensor = torch.from_numpy(clip).permute(0, 3, 1, 2)
        return clip_tensor, torch.tensor(label, dtype=torch.long)


def split_indices(n: int, val_ratio: float = 0.2, seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(n * (1 - val_ratio))
    return {"train": indices[:split], "val": indices[split:]}
