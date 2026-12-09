"""Measure how much the REAL base turns per servo degree, by eye with a protractor, and save it.

    .venv/bin/python scripts/base_gain.py

The twin assumes 1 servo degree = 1 degree of base turn. If the real base turns less (or more),
every sideways target is missed. Here YOU turn the arm to two known angles and type ok:
  1. 45° to the camera's RIGHT of straight ahead (protractor on the base axis, 0° = perpendicular
     to the base's front edge)
  2. 45° to the camera's LEFT
Keys:  d / dd / d.5  turn toward the camera RIGHT 1° / 5° / 0.5°   i / ii / i.5  toward the LEFT
       ok  the arm is exactly at the angle asked      q  quit without saving
Only the base moves (8°/s). Saved: base center = middle of the two, direction = servo° per real °.
Keep the arm high (reference pose or rest) so it does not sweep over anything.
"""
from __future__ import annotations
import re, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.hardware import ServoBridge  # noqa: E402

ANGLE = 45.0


def pos(b, ch):
    r = b.command("?").split()
    return float(r[r.index("POS") + 1 + ch])


def jog_to(b, ch, c, s0, label):
    steps = {"d": 1.0, "dd": 5.0, "d.5": 0.5, "i": -1.0, "ii": -5.0, "i.5": -0.5}
    sign = 1.0 if c["direction"] > 0 else -1.0
    print(f"\n>>> turn the arm to {label}, then type ok")
    while True:
        s = pos(b, ch)
        cmd = input(f"base servo {s:6.1f} > ").strip().lower()
        if cmd == "ok":
            return s
        if cmd == "q":
            return None
        if cmd not in steps:
            print("  ? d dd d.5 i ii i.5 ok q")
            continue
        new = s + sign * steps[cmd]               # camera right = robot left = +q
        if not c["min"] <= new <= c["max"]:
            print(f"  no: outside {c['min']}-{c['max']}")
            continue
        b.command(f"M {ch} {new:.1f}")
        time.sleep(abs(steps[cmd]) / 8 + 0.4)


def main():
    cal = load_calibration()
    c = cal["joints"]["base_yaw"]
    ch = c["channel"]
    b = ServoBridge("auto" if len(sys.argv) < 2 else sys.argv[1])
    b.command("S 8")
    s_start = pos(b, ch)
    print(__doc__.split("Keys:")[0].strip())
    saved = False
    try:
        guess_r = c["center"] + c["direction"] * ANGLE
        b.command(f"M {ch} {min(c['max'], guess_r):.1f}")
        time.sleep(ANGLE / 8 + 1)
        s_r = jog_to(b, ch, c, s_start, f"{ANGLE:g}° to the camera RIGHT")
        if s_r is None:
            return
        guess_l = c["center"] - c["direction"] * ANGLE
        b.command(f"M {ch} {max(c['min'], guess_l):.1f}")
        time.sleep(2 * ANGLE / 8 + 1)
        s_l = jog_to(b, ch, c, s_start, f"{ANGLE:g}° to the camera LEFT")
        if s_l is None:
            return
        direction = (s_r - s_l) / (2 * ANGLE)
        center = (s_r + s_l) / 2
        print(f"\nservo {s_l:.1f} at -{ANGLE:g}°, {s_r:.1f} at +{ANGLE:g}° → {direction:.3f} servo° per real ° "
              f"(was {c['direction']:g}), center {center:.1f} (was {c['center']:g})")
        if input("save? (s/n) ").strip().lower().startswith("s"):
            bk = CALIBRATION_FILE.parent / "backups"
            bk.mkdir(exist_ok=True)
            shutil.copy2(CALIBRATION_FILE, bk / time.strftime("servo_calibration_before_basegain_%Y%m%d_%H%M%S.yaml"))
            text = CALIBRATION_FILE.read_text()
            pat = re.compile(r"^(\s*base_yaw:\s*\{[^}]*?center:\s*)(-?[\d.]+)(,\s*direction:\s*)(-?[\d.]+)(.*)$", re.M)
            text, n = pat.subn(lambda m: f"{m.group(1)}{center:.1f}{m.group(3)}{direction:.3f}{m.group(5)}  "
                                         f"[base_gain.py {time.strftime('%Y-%m-%d')}: ±{ANGLE:g}° by protractor]", text)
            if n != 1:
                sys.exit("could not find base_yaw in the calibration file")
            CALIBRATION_FILE.write_text(text)
            saved = True
            print("saved")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        cal2 = load_calibration()["joints"]["base_yaw"]
        b.command(f"M {ch} {cal2['center'] if saved else s_start:.1f}")      # back to straight ahead / start
        time.sleep(3)
        b.command("S 90")
        b.close()


if __name__ == "__main__":
    main()
