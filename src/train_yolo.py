from __future__ import annotations
from pathlib import Path
from typing import Optional
import argparse
from ultralytics import YOLO


def train(
    data_yaml: Path = Path("data/data.yaml"),
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    init_weights: str = "yolov8s.pt",
) -> Optional[Path]:
    """
    Train YOLO and copy the best weights to models/best.pt.

    Args:
        data_yaml: Path to Ultralytics data.yaml.
        epochs:    Number of training epochs.
        batch:     Batch size.
        imgsz:     Input image size.
        init_weights: Base weights to fine tune from.

    Returns:
        Path to models/best.pt if created, else None.
    """
    assert data_yaml.exists(), "data/data.yaml not found. Run src/prepare_dataset.py first."

    # Initialize and train
    model = YOLO(init_weights)
    results = model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch)

    # Locate best.pt from this run
    run_dir = Path(results.save_dir)  # runs/detect/train
    best_src = run_dir / "weights" / "best.pt"

    # Copy to models/best.pt for consistent downstream usage
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    best_dst = models_dir / "best.pt"

    if best_src.exists():
        best_dst.write_bytes(best_src.read_bytes())
        print(f"✅ Saved: {best_dst}")
        return best_dst
    else:
        print("⚠️  best.pt not found in run directory.")
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8 on the Hot Wheels dataset.")
    p.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    p.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    p.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    p.add_argument("--weights", default="yolov8s.pt", help="Initial weights (default: yolov8s.pt)")
    p.add_argument("--data", default="data/data.yaml", help="Path to data.yaml (default: data/data.yaml)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train(
        data_yaml=Path(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        init_weights=args.weights,
    )


if __name__ == "__main__":
    main()
