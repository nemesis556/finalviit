"""Frame extraction utility for UCF-Crime style directory layout."""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    target_fps: float = 2.0,
    image_size: int = 224,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(round(src_fps / target_fps)))

    frame_idx = 0
    saved_idx = 0
    stem = video_path.stem

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            resized = cv2.resize(frame, (image_size, image_size))
            out_file = output_dir / f"{stem}_frame_{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_file), resized)
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return saved_idx


def run_batch(raw_root: Path, frames_root: Path, target_fps: float, image_size: int) -> None:
    classes = [d for d in raw_root.iterdir() if d.is_dir()]
    for class_dir in sorted(classes):
        out_class = frames_root / class_dir.name
        videos = sorted(class_dir.glob("*.mp4")) + sorted(class_dir.glob("*.avi"))
        for video in videos:
            count = extract_video_frames(video, out_class, target_fps, image_size)
            print(f"[{class_dir.name}] {video.name}: extracted {count} frames")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract sampled frames from videos.")
    parser.add_argument("--raw_dir", type=Path, default=Path("dataset/raw_videos"))
    parser.add_argument("--frames_dir", type=Path, default=Path("dataset/frames"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--image_size", type=int, default=224)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(args.raw_dir, args.frames_dir, args.fps, args.image_size)
