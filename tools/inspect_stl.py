"""List the STLs exported from Fusion with their size and position, sorted by height.

Helps you figure out which file is which part so you can fill `meshes:` in
cad/robot_config.yaml. Coordinates are shown in CAD units and in the CAD frame
(the same as in Fusion).

Usage:
    python tools/inspect_stl.py                  # cad/stl_raw, up axis = y
    python tools/inspect_stl.py --up z --dir other/folder
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.cad import read_stl  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "cad" / "stl_raw"))
    ap.add_argument("--up", default="y", choices=["y", "z"], help="CAD 'up' axis")
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.stl"))
    if not files:
        sys.exit(f"No STLs in {args.dir}")
    up = {"y": 1, "z": 2}[args.up]

    rows, pts_all = [], []
    for f in files:
        pts = read_stl(f).reshape(-1, 3)
        lo, hi = pts.min(0), pts.max(0)
        rows.append((f.name, len(pts) // 3, (lo + hi) / 2, hi - lo))
        pts_all.append(pts)
    rows.sort(key=lambda r: r[2][up])

    print(f"{'file':<55}{'triangles':>10}   {'center (x, y, z)':<28}{'size (x, y, z)'}")
    for name, n, c, s in rows:
        print(f"{name[:54]:<55}{n:>10}   {np.array2string(c, precision=1):<28}{np.array2string(s, precision=1)}")

    allp = np.concatenate(pts_all)
    size = allp.max(0) - allp.min(0)
    print(f"\n{len(files)} files. Overall assembly size: {np.array2string(size, precision=1)}")
    print("Sorted bottom to top along --up. If the order makes no sense (the base is not")
    print("first), the 'up' axis is probably different: check Fusion's ViewCube.")


if __name__ == "__main__":
    main()
