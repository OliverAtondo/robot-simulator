"""Train a YOLO detector for the overhead camera (cubes and trays).

First generate the synthetic dataset, then train:

    python tools/make_yolo_dataset.py
    python scripts/train_yolo.py                          # yolo11n, 30 epochs
    python scripts/train_yolo.py --epochs 60 --device 0   # on an NVIDIA GPU

The best weights end up in runs/yolo/<name>/weights/best.pt. Use them with:

    python scripts/pick_and_place.py --vision yolo --weights runs/yolo/cubes/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.paths import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "datasets" / "cubes" / "data.yaml"))
    ap.add_argument("--model", default="yolo11n.pt",
                    help="starting weights (pretrained on COCO, downloaded automatically)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640, help="the camera renders 640x480")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="'cpu', '0' (first GPU), ... (default: auto)")
    ap.add_argument("--name", default="cubes")
    args = ap.parse_args()

    if not Path(args.data).exists():
        sys.exit(f"{args.data} not found. Generate it first: python tools/make_yolo_dataset.py")
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, project=str(ROOT / "runs" / "yolo"), name=args.name, exist_ok=True,
        # the camera is fixed and looks straight down: flips/rotations of the image are
        # realistic, but scale changes and perspective are not
        fliplr=0.5, flipud=0.5, degrees=0.0, scale=0.1, perspective=0.0,
        mosaic=0.5, hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
    )
    best = ROOT / "runs" / "yolo" / args.name / "weights" / "best.pt"
    print(f"\nBest weights: {best}")
    print(f"Try it: python scripts/pick_and_place.py --vision yolo --weights {best.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
