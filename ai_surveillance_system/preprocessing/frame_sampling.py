"""Create fixed-length clips from extracted frames."""
from __future__ import annotations

from pathlib import Path
from typing import List


def make_clips(frames: List[Path], seq_len: int = 16, stride: int = 10) -> List[List[Path]]:
    clips = []
    if len(frames) < seq_len:
        return clips
    for start in range(0, len(frames) - seq_len + 1, stride):
        clips.append(frames[start : start + seq_len])
    return clips


def collect_class_clips(class_frames_dir: Path, seq_len: int = 16, stride: int = 10) -> List[List[Path]]:
    all_frames = sorted(class_frames_dir.glob("*.jpg"))
    return make_clips(all_frames, seq_len=seq_len, stride=stride)
