from __future__ import annotations
from pathlib import Path
import argparse
import random
import shutil
import yaml
from typing import Dict, Iterable, List, Sequence, Tuple

# indexes = YOLO class IDs (0..N-1)
CLASSES: List[str] = ["racecar", "truck", "motorcycle", "fantasy"]


def gather(img_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Return (image_path, label_path) pairs for images that have a sibling .txt.

    Only files with common image extensions are considered. Images without a
    matching YOLO label file are skipped.
    """
    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(img_dir.glob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            t = p.with_suffix(".txt")
            if t.exists():
                pairs.append((p, t))
    return pairs


def split_and_copy(
    pairs: Sequence[Tuple[Path, Path]],
    root: Path,
    split: Tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> Dict[str, int]:
    """
    Shuffle, split, and copy image/label pairs into YOLO dir structure.

    Args:
        pairs: list of (image, label) tuples.
        root:  destination root, e.g. data/yolo
        split: fractions for (train, val, test). Must sum to ~1.0.

    Returns:
        Dict with counts per split, e.g. {'train': 6, 'val': 2, 'test': 3}
    """
    assert abs(sum(split) - 1.0) < 1e-6, "Split fractions must sum to 1.0"

    pairs = list(pairs)  # copy so caller list isn't mutated
    random.shuffle(pairs)
    n = len(pairs)
    a = int(n * split[0])
    b = int(n * (split[0] + split[1]))

    parts = {"train": pairs[:a], "val": pairs[a:b], "test": pairs[b:]}

    for name, items in parts.items():
        img_out = root / f"{name}/images"
        lab_out = root / f"{name}/labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lab_out.mkdir(parents=True, exist_ok=True)
        for img, lab in items:
            shutil.copy2(img, img_out / img.name)
            shutil.copy2(lab, lab_out / lab.name)

    return {k: len(v) for k, v in parts.items()}


def write_yaml(dst: Path, yolo_root: Path) -> None:
    """
    Write Ultralytics data.yaml pointing to train/val/test and class names.
    """
    data = {
        "path": str(yolo_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": CLASSES,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare YOLO dataset structure.")
    p.add_argument("--img_dir", default="data/images", help="Folder with images + YOLO .txt labels")
    p.add_argument("--yolo_root", default="data/yolo", help="Output root for YOLO folders")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for shuffling before split")
    p.add_argument(
        "--split",
        nargs=3,
        type=float,
        default=[0.6, 0.2, 0.2],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Fractions for dataset split (must sum to 1.0)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    img_dir = Path(args.img_dir)
    yolo_root = Path(args.yolo_root)

    assert img_dir.exists(), f"Image directory not found: {img_dir}"

    pairs = gather(img_dir)
    if not pairs:
        raise SystemExit("No labeled images found (need .jpg/.png with matching .txt).")

    counts = split_and_copy(pairs, yolo_root, tuple(args.split))
    write_yaml(Path("data/data.yaml"), yolo_root)

    print("Split counts:", counts)
    print("Wrote data.yaml at data/data.yaml")


if __name__ == "__main__":
    main()
