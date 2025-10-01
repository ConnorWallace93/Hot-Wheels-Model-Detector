from pathlib import Path
from typing import Union
from ultralytics import YOLO
import argparse
import sys


def infer(source: Union[str, Path], weights: Union[str, Path] = "models/best.pt") -> None:
    """
    Run YOLO predictions on a file or directory.

    Args:
        source: Path to an image file or directory of images.
        weights: Path to a trained YOLO weights file (best.pt).
    """
    weights = Path(weights)
    assert weights.exists(), "models/best.pt missing. Train first."

    src_path = Path(source)
    assert src_path.exists(), f"Source not found: {src_path}"

    # Load trained model
    model = YOLO(str(weights))

    # Run prediction (Ultralytics handles image loading + saving)
    # - save=True writes annotated images to runs/detect/predict
    model.predict(source=str(src_path), save=True, imgsz=640, conf=0.35)

    print("✅ Predictions saved under runs/detect/predict*/")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with trained Hot Wheels detector.")
    parser.add_argument(
        "--source",
        "-s",
        default="data/images",
        help="Path to an image file or directory (default: data/images)",
    )
    parser.add_argument(
        "--weights",
        "-w",
        default="models/best.pt",
        help="Path to YOLO weights (default: models/best.pt)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])
    infer(source=args.source, weights=args.weights)


if __name__ == "__main__":
    main()
