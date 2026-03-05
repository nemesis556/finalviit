"""Convenience entrypoint for training/evaluation/inference workflows."""
from __future__ import annotations

import argparse
from pathlib import Path

from inference.detect_activity import predict
from inference.run_surveillance import run
from training.train_activity_model import main as train_main
from training.evaluate_model import main as eval_main


def cli():
    parser = argparse.ArgumentParser(description="AI Surveillance System")
    parser.add_argument("mode", choices=["train", "eval", "predict", "surveil"])
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--video", type=str, default="")
    args = parser.parse_args()

    if args.mode == "train":
        train_main(args.config)
    elif args.mode == "eval":
        eval_main(args.config)
    elif args.mode == "predict":
        if not args.video:
            raise ValueError("--video is required for predict")
        pred, conf = predict(args.video, args.config)
        print(f"Prediction: {pred} | Confidence: {conf:.4f}")
    elif args.mode == "surveil":
        if not args.video:
            raise ValueError("--video is required for surveil")
        run(args.video, args.config)


if __name__ == "__main__":
    cli()
