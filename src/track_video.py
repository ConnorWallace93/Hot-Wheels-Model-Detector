from __future__ import annotations
from pathlib import Path
from typing import Union
import argparse
import cv2
from ultralytics import YOLO


def track_video(
    source: Union[str, Path] = "data/videos/track.mp4",
    weights: Union[str, Path] = "models/best.pt",
    out_path: Union[str, Path] = "outputs/hotwheels_track.mp4",
) -> Path:
    """
    Run YOLO tracking on a video and save an annotated copy.

    Args:
        source: Path to input video.
        weights: Path to trained YOLO weights (best.pt).
        out_path: Where to save the output MP4.

    Returns:
        Path to the saved output video.
    """
    weights = Path(weights)
    assert weights.exists(), "models/best.pt missing. Train first."

    in_path = Path(source)
    assert in_path.exists(), f"Video not found: {in_path}"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load the YOLO model once
    model = YOLO(str(weights))

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {in_path}")

    # Video properties
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Built in tracker; persist=True keeps IDs consistent across frames
            results = model.track(source=frame, persist=True, verbose=False)
            annotated = results[0].plot()  # draw boxes, labels and IDs
            writer.write(annotated)
    finally:
        cap.release()
        writer.release()

    print(f"✅ Saved: {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run YOLOv8 tracking and save an annotated video.")
    p.add_argument("--source", "-s", default="data/videos/track.mp4", help="Path to input video")
    p.add_argument("--weights", "-w", default="models/best.pt", help="Path to YOLO weights")
    p.add_argument("--out", "-o", default="outputs/hotwheels_track.mp4", help="Output video path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    track_video(source=args.source, weights=args.weights, out_path=args.out)


if __name__ == "__main__":
    main()
