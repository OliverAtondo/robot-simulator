"""Show the gripper's fingertip pressure (0-255) live, to test the sensor. Ctrl+C to quit.

    .venv/bin/python scripts/pressure_watch.py            # read every 0.2 s
    .venv/bin/python scripts/pressure_watch.py --limit 70 # also set the stop limit (firmware T)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.hardware import ServoBridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="auto")
    ap.add_argument("--limit", type=int, help="set the pressure limit (1-255) where the gripper stops closing")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    args = ap.parse_args()
    b = ServoBridge(args.robot)
    if args.limit:
        print(b.command(f"T {args.limit}"))
    t0 = time.time()
    try:
        while not args.seconds or time.time() - t0 < args.seconds:
            r = b.command("?")
            if " PRES " not in r:
                sys.exit("this firmware has no pressure sensor support: flash hardware/esp32_servo_bridge")
            p = float(r.split(" PRES ")[1].split()[0])
            lim = int(r.split(" LIM ")[1].split()[0])
            stop = r.split(" GRIP ")[1].split()[0] == "1"
            bar = "#" * int(p / 255 * 40)
            print(f"\rpressure {p:5.0f}/255 [{bar:<40s}] limit {lim}{'  STOPPED' if stop else '         '}", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        b.close()


if __name__ == "__main__":
    main()
