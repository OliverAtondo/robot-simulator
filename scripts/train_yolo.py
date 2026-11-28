"""Train the ball/plate detector with Ultralytics YOLO (on the Mac GPU if available).

    pip install -r requirements-vision.txt
    python scripts/train_yolo.py                          # datasets/balls, yolo11n, 100 epochs
    python scripts/train_yolo.py --epochs 150 --model yolo11s.pt
    python scripts/train_yolo.py --predict print/check.jpg   # try the trained model on an image

Result: runs/yolo/balls/weights/best.pt. To use it: config/pick_place.yaml → detector.type: yolo
Tip: pre-train on synthetic images (collect_dataset.py --from-sim 500) in a separate dataset,
then fine-tune on real ones with --model runs/yolo/<sim run>/weights/best.pt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision.detectors import _best_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "datasets" / "balls" / "data.yaml"))
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights to start from")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="balls")
    ap.add_argument("--predict", default=None, help="run the trained model on an image and show it")
    args = ap.parse_args()

    from ultralytics import YOLO

    device = _best_device()
    if args.predict:
        model = YOLO(str(ROOT / "runs" / "yolo" / args.name / "weights" / "best.pt"))
        model.predict(args.predict, device=device, show=True, save=True, conf=0.4)
        return
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
                project=str(ROOT / "runs" / "yolo"), name=args.name, exist_ok=True,
                # augmentations that matter here: lighting and small shifts; no vertical flips
                # (the camera always sees the table from the same side)
                hsv_v=0.4, degrees=5, translate=0.1, scale=0.3, flipud=0.0, fliplr=0.5, patience=30)
    print(f"Best weights: {ROOT / 'runs' / 'yolo' / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
