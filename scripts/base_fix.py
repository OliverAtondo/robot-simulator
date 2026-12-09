"""Straighten the BASE by eye and save its center. Only the base servo moves, 0.5-5° at a time.

    .venv/bin/python scripts/base_fix.py

Put the arm in the reference pose first (it is: the model says the base points straight ahead).
Look from above: the arm must be perpendicular to the base's front edge, through the rotation axis.
    d / dd     turn 1° / 5° toward the camera's RIGHT (robot's left)
    i / ii     turn 1° / 5° toward the camera's LEFT  (robot's right)
    d.5 / i.5  half a degree
    ok         it is straight: save this servo value as the base center
    q          quit without saving (the base goes back to where it was)
"""

from __future__ import annotations

import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.hardware import ServoBridge  # noqa: E402

MAX_TURN = 20.0           # never more than this from where it started


def pos(b):
    r = b.command("?").split()
    i = r.index("POS")
    return [float(x) for x in r[i + 1:i + 7]]


def main():
    cal = load_calibration()
    c = cal["joints"]["base_yaw"]
    ch, direction = c["channel"], c["direction"]
    b = ServoBridge("auto" if len(sys.argv) < 2 else sys.argv[1])
    b.command("S 8")
    s0 = pos(b)[ch]
    print(__doc__.split("Put the arm")[0].strip())
    print(f"\nbase servo now {s0:.1f} (calibration center {c['center']:g})")
    steps = {"d": 1.0, "dd": 5.0, "d.5": 0.5, "i": -1.0, "ii": -5.0, "i.5": -0.5}
    try:
        while True:
            s = pos(b)[ch]
            cmd = input(f"base servo {s:6.1f} (moved {s - s0:+.1f}) > ").strip().lower()
            if cmd == "q":
                b.command(f"M {ch} {s0:.1f}")
                print("not saved")
                break
            if cmd == "ok":
                new = round(s, 1)      # reference pose: model base angle 0 → this servo value IS the center
                bdir = CALIBRATION_FILE.parent / "backups"
                bdir.mkdir(exist_ok=True)
                shutil.copy2(CALIBRATION_FILE, bdir / time.strftime("servo_calibration_before_basefix_%Y%m%d_%H%M%S.yaml"))
                text = CALIBRATION_FILE.read_text()
                pat = re.compile(r"^(\s*base_yaw:\s*\{[^}]*?center:\s*)(-?[\d.]+)(.*)$", re.M)
                text, n = pat.subn(lambda m: f"{m.group(1)}{new:g}{m.group(3)}  [center {m.group(2)} → {new:g}: "
                                             f"base_fix.py by eye {time.strftime('%Y-%m-%d')}]", text)
                if n != 1:
                    sys.exit("could not find base_yaw in the calibration file")
                CALIBRATION_FILE.write_text(text)
                print(f"saved: base center {c['center']:g} → {new:g}")
                break
            if cmd not in steps:
                print("  ? d dd d.5 i ii i.5 ok q")
                continue
            # camera right = robot left = +q; servo = center + direction * q
            new = s + direction * steps[cmd]
            if abs(new - s0) > MAX_TURN or not c["min"] <= new <= c["max"]:
                print(f"  no: more than {MAX_TURN:g}° from the start or outside {c['min']}-{c['max']}")
                continue
            b.command(f"M {ch} {new:.1f}")
            time.sleep(abs(steps[cmd]) / 8 + 0.4)
    except (KeyboardInterrupt, EOFError):
        print("\nnot saved")
    finally:
        b.command("S 90")
        b.close()


if __name__ == "__main__":
    main()
