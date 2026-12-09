#!/usr/bin/env python3
"""DART arm: put the 4 objects into the basket or take them out. Runs on the DART-MX8M-PLUS
(no MuJoCo): camera + YOLO-OBB (NPU) find the objects and the basket, the arm's numpy model plans.

    python3 brazo.py ver                       # what the camera sees (objects, basket) + photo
    python3 brazo.py meter encendedor          # table → basket
    python3 brazo.py sacar "cinta metrica"     # basket → a free spot on the table
    python3 brazo.py meter plumon --dry        # plan and check only, nothing moves
    python3 brazo.py descanso                  # arm to its rest pose
    options: --robot /dev/ttyUSB0 (default: auto)  --camera /dev/video0  --speed 8 (deg/s)
             --basket X Y ANGLE  (mm, deg) basket placed by hand, while YOLO does not know it yet
             --image foto.jpg    plan from a saved photo (only with --dry)
Objects: cinta_metrica, encendedor, plumon, cinta_adhesiva (also "cinta", "lighter", "marcador"…).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dart.task import REST_Q, Task, TaskError  # noqa: E402
from dart.grasp import GraspError  # noqa: E402
from dart.ik import IKError  # noqa: E402
from dart.workspace import Workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", choices=["ver", "meter", "sacar", "descanso"])
    ap.add_argument("objeto", nargs="?")
    ap.add_argument("--robot", default="auto")
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--basket", type=float, nargs=3, metavar=("X", "Y", "ANGLE"))
    args = ap.parse_args()
    if args.image and not args.dry:
        sys.exit("--image only with --dry (an old photo must not drive the real arm)")

    import cv2

    ws = Workspace()
    cam = None if args.image else __import__("dart.camera", fromlist=["Camera"]).Camera(args.camera)
    bridge = None
    if not args.dry:
        from dart.servo import ServoBridge

        bridge = ServoBridge(args.robot)
        rep = bridge.report()
        if not rep.get("pca_ok", False):
            sys.exit("the ESP32 does not see the PCA9685: not moving")
    task = Task(ws, cam, bridge, args.speed, dry=args.dry)
    if args.basket:
        task.set_basket(*args.basket)
    img = cv2.imread(args.image) if args.image else None
    try:
        if args.accion == "ver":
            objs = task.scene(img)
            print(f"detector: {task.det.backend}")
            for o in objs:
                print(f"  {o['cls']:15s} {o['conf']:.2f}  X {o['centre'][0]:6.0f} Y {o['centre'][1]:+6.0f} mm  "
                      f"{o['short']:.0f} x {o['long']:.0f} mm{'  (in the basket)' if o.get('in_basket') else ''}")
            print("  basket:", "not seen" if task.basket is None else f"X {task.basket.c[0]:.0f} Y {task.basket.c[1]:+.0f} mm")
        elif args.accion == "meter":
            task.put_in_basket(args.objeto or sys.exit("¿qué objeto?"), img)
        elif args.accion == "sacar":
            task.take_out(args.objeto or sys.exit("¿qué objeto?"), img)
        elif args.accion == "descanso":
            task._execute([("rest", REST_Q, 90.0, 0.3, 5)], "descanso")
    except (TaskError, IKError, GraspError) as e:
        print("NO:", e)
        sys.exit(1)
    finally:
        if cam is not None:
            cam.close()
        if bridge is not None:
            bridge.close()


if __name__ == "__main__":
    main()
