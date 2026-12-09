"""Lock / unlock the webcam's focus, exposure and white balance (Logitech C920 by default).

    .venv/bin/python scripts/webcam_lock.py status
    .venv/bin/python scripts/webcam_lock.py lock               # freeze the current values (and save them)
    .venv/bin/python scripts/webcam_lock.py lock --focus 35    # fixed focus 35 (0 far .. 250 near)
    .venv/bin/python scripts/webcam_lock.py unlock             # back to automatic
    .venv/bin/python scripts/webcam_lock.py restore            # re-apply the saved values (after re-plugging)
    .venv/bin/python scripts/webcam_lock.py exposure           # the light changed: re-adapt exposure, keep focus

Lock with the camera already pointing at the table (autofocus settled on it): the lens
calibration is only valid for this focus.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.vision.uvc import UVCCamera  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "lock", "unlock", "restore", "exposure"],
                    help="exposure = re-adapt exposure / white balance to the room light, keep the focus")
    ap.add_argument("--focus", type=int, help="lock: fixed focus value instead of the current one")
    ap.add_argument("--vendor", type=lambda s: int(s, 0), default=1133)
    ap.add_argument("--product", type=lambda s: int(s, 0), default=2194)
    args = ap.parse_args()
    cam = UVCCamera(args.vendor, args.product)
    st = {"status": cam.status, "unlock": cam.unlock, "restore": cam.restore, "exposure": cam.relock_exposure,
          "lock": lambda: cam.lock(args.focus)}[args.cmd]()
    print(f"{st['lock']}: autofocus {'ON' if st['focus_auto'] else 'off'} (focus {st['focus']}), "
          f"exposure {'auto' if st['ae_mode'] != 1 else 'manual'} ({st['exposure'] / 10:.1f} ms), "
          f"white balance {'auto' if st['wb_auto'] else 'manual'} ({st['wb_temp']} K)")


if __name__ == "__main__":
    main()
