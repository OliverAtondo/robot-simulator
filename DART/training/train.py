#!/usr/bin/env python3
"""Train the YOLO oriented-box model ON THE LAPTOP (the DART is too slow to train), then export
it for the DART's NPU.

    pip install ultralytics                     # laptop only
    python3 training/train.py                   # train → models/objects.pt + objects_int8.tflite
    python3 training/train.py --epochs 200 --model yolo11n-obb.pt

Settings chosen for this setup: fixed overhead camera, so objects only rotate in the table plane
→ full 0-360° rotation augmentation and both flips; small model (n) for the NPU; 640 px input.
Export: TFLite int8 (calibrated on the training photos) — what the i.MX8M Plus NPU runs best
through the VX delegate. Copy models/ to the DART (it is inside DART/ already).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8n-obb.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="8 fits a Mac with 8 GB RAM")
    ap.add_argument("--workers", type=int, default=2, help="image-loading processes (each one costs RAM)")
    ap.add_argument("--resume", action="store_true", help="continue a stopped training (runs/obb/weights/last.pt)")
    ap.add_argument("--device", default=None, help="mps (Mac), 0 (CUDA GPU), cpu; default: the best available")
    args = ap.parse_args()
    from ultralytics import YOLO

    if args.device is None:
        import torch

        args.device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    last = HERE / "runs" / "obb" / "weights" / "last.pt"
    if args.resume and last.exists():
        r = YOLO(str(last)).train(resume=True, device=args.device, batch=args.batch, workers=args.workers)
    else:
        r = YOLO(args.model).train(data=str(HERE / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    degrees=180.0, fliplr=0.5, flipud=0.5, mosaic=1.0, scale=0.25, translate=0.15,
                    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, patience=40, device=args.device, workers=args.workers, project=str(HERE / "runs"), name="obb",
                    exist_ok=True)
    best = Path(r.save_dir) / "weights" / "best.pt"
    MODELS.mkdir(exist_ok=True)
    shutil.copy2(best, MODELS / "objects.pt")
    print("validation:", YOLO(best).val(data=str(HERE / "data.yaml"), imgsz=args.imgsz, verbose=False).results_dict)
    for fmt, kw, name in (("onnx", {"simplify": True}, "objects.onnx"),
                          ("tflite", {"int8": True, "data": str(HERE / "data.yaml")}, "objects_int8.tflite")):
        try:
            out = YOLO(best).export(format=fmt, imgsz=args.imgsz, **kw)
            shutil.copy2(out, MODELS / name)
            print(f"models/{name} written")
        except Exception as e:                       # keep the trained .pt even if an export fails
            print(f"export {fmt} failed: {e}  (models/objects.pt is fine; export again later)")


if __name__ == "__main__":
    main()
