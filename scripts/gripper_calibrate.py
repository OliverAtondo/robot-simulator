"""Calibrate the gripper: find its fully closed (100 %) and open positions, save them.

    .venv/bin/python scripts/gripper_calibrate.py
    .venv/bin/python scripts/gripper_calibrate.py --robot /dev/cu.usbserial-0001

Only the GRIPPER moves (channel 5), slowly (10 °/s), never outside the firmware limits (70-115).
Type a command and press Enter:
    +   / -      close / open 1°            ++ / --   close / open 5°
    <number>     go to that servo degree (e.g. 95)
    c            mark HERE as fully closed (100 %): the fingertips just touch, NO grinding
    o            mark HERE as fully open
    f <0-100>    the closing percentage the pick uses (default 90)
    s            save to config/servo_calibration.yaml and quit
    q            quit without saving (the gripper goes back to the open position)

Closed = the moment the fingers (with the sensor) touch each other. If you hear a click or
grinding, go back (-) right away: that is the servo forcing against a stop.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.hardware import ServoBridge  # noqa: E402

FIRMWARE_CAP = 115.0      # MAX_DEG[5] in hardware/esp32_servo_bridge (fully closed)
FIRMWARE_MIN = 70.0       # MIN_DEG[5] (fully open)


def status(b: ServoBridge):
    r = b.command("?")
    p = r.split()
    g = float(p[p.index("POS") + 6])
    pres = float(r.split(" PRES ")[1].split()[0]) if " PRES " in r else float("nan")
    stop = " GRIP 1" in r
    return g, pres, stop


def go(b: ServoBridge, deg: float) -> None:
    deg = max(FIRMWARE_MIN, min(FIRMWARE_CAP, deg))
    b.command(f"M 5 {deg:.1f}")
    t0 = time.time()
    while time.time() - t0 < 6:                    # wait until it arrives (or stops on pressure)
        g, pres, stop = status(b)
        if abs(g - deg) < 0.15 or stop:
            break
        time.sleep(0.1)
    time.sleep(0.2)


def save(open_deg: float, closed_deg: float, frac: float) -> None:
    text = CALIBRATION_FILE.read_text()
    line = (f"gripper:       {{channel: 5, closed: {closed_deg:g}, open: {open_deg:g}, grip_fraction: {frac:g}}}"
            f"   # + closes. closed = fingertips just touching (100 %), measured "
            f"{time.strftime('%Y-%m-%d')} with scripts/gripper_calibrate.py; the pick closes to grip_fraction")
    text, n = re.subn(r"^gripper:.*$", line, text, flags=re.M)
    if n != 1:
        sys.exit("could not find the gripper line in servo_calibration.yaml")
    CALIBRATION_FILE.write_text(text)
    print(f"saved: open {open_deg:g}, closed (100 %) {closed_deg:g}, pick closes to {frac * 100:g} % = "
          f"{open_deg + frac * (closed_deg - open_deg):.1f}°")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="auto")
    args = ap.parse_args()
    g = load_calibration()["gripper"]
    open_deg, closed_deg = float(g["open"]), None
    frac = float(g.get("grip_fraction", 0.9))
    b = ServoBridge(args.robot)
    print(b.command("S 10"))
    print(__doc__.split("Type a command")[1].split("Closed =")[0])
    try:
        go(b, open_deg)
        while True:
            gnow, pres, stop = status(b)
            mark = f"open {open_deg:g} | closed {closed_deg if closed_deg is not None else '?'} | pick {frac * 100:g} %"
            line = input(f"gripper {gnow:6.1f}°  pressure {pres:3.0f}{'  STOPPED' if stop else ''}   [{mark}] > ").strip()
            if not line:
                continue
            if line in ("+", "-", "++", "--"):
                step = {"+": 1, "-": -1, "++": 5, "--": -5}[line]
                if gnow + step > FIRMWARE_CAP:
                    print(f"  {FIRMWARE_CAP:g} is the firmware cap: it does not go further")
                go(b, gnow + step)
            elif re.fullmatch(r"\d+(\.\d+)?", line):
                go(b, float(line))
            elif line == "c":
                closed_deg = round(gnow, 1)
                print(f"  fully closed (100 %) = {closed_deg:g}°")
            elif line == "o":
                open_deg = round(gnow, 1)
                print(f"  fully open = {open_deg:g}°")
            elif line.startswith("f"):
                frac = max(0.1, min(1.0, float(line.split()[1]) / 100))
            elif line == "s":
                if closed_deg is None:
                    print("  mark the closed position first (c)")
                    continue
                if closed_deg <= open_deg:
                    print("  closed must be a larger number than open (+ closes on this arm)")
                    continue
                save(open_deg, closed_deg, frac)
                break
            elif line == "q":
                break
            else:
                print("  ? commands: + - ++ -- <deg> c o f <pct> s q")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        go(b, open_deg)                         # leave it open, nothing squeezed
        b.command("S 90")
        b.close()


if __name__ == "__main__":
    main()
