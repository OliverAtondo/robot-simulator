#!/usr/bin/env python3
"""Precompute the arm's planar IK solutions on a grid (distance r x height z) → config/ik_table.npz.
With it, every IK call only refines nearby known solutions (much faster: needed on the DART).
Pure numpy. Re-run after any calibration change (export_dart_model.py).

    python3 build_ik_table.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dart.ik import IK, TABLE  # noqa: E402
from dart.kinematics import Arm  # noqa: E402

ik = IK(Arm(), use_table=False)
r = np.arange(100.0, 371.0, 10.0)            # reach ends ~360 mm; ik.py fails fast beyond the table
z = np.arange(0.0, 181.0, 10.0)
K = 31
sols = np.full((len(r), len(z), K, 4), np.nan)
t0 = time.time()
for i, rr in enumerate(r):
    for j, zz in enumerate(z):
        fam = ik.planar_family(rr, zz, max_tilt_deg=45.0, step_deg=3.0)
        for k, (x, phi) in enumerate(fam[:K]):
            sols[i, j, k] = [x[0], x[1], x[2], phi]
    print(f"  r {rr:.0f} mm done ({time.time() - t0:.0f} s)", flush=True)
np.savez_compressed(TABLE, r=r, z=z, sols=sols)
print(f"{TABLE}: {np.isfinite(sols[..., 0]).sum()} solutions on {len(r)} x {len(z)} cells")
