# Hot Wheels Model Detector

## Overview
Small object detector that recognizes Hot Wheels categories like (`racecar`, `truck`, `motorcycle`, `fantasy`) from images, with an optional tracker for video. Built with YOLOv8 and OpenCV.

## Dataset
- 11 photos captured by phone and 1 bounding box per image.
- Labels exported in YOLO format (0=racecar, 1=truck, 2=motorcycle, 3=fantasy).
- Split created by `src/prepare_dataset.py` > train/val/test = 6/2/3.

## Environment
- Python 3.10 (WSL/Ubuntu)
- `pip install -r requirements.txt`

## How to Run
```bash
python src/prepare_dataset.py          # build data/yolo and data/data.yaml
python src/train_yolo.py               # trains; saves models/best.pt
python src/infer_images.py             # saves annotated images to runs/detect/predict*
python src/track_video.py              # optional: outputs/hotwheels_track.mp4
