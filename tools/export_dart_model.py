"""Export the calibrated digital twin to DART/ (laptop only: needs MuJoCo).

    .venv/bin/python tools/export_dart_model.py

Writes DART/config/robot_model.yaml: the kinematic chain (body poses, joint anchors / axes),
masses and centres of mass (for the gravity load check), the TCP, the gripper's closing axis
and some claw / wrist surface points (table-clearance check), all in SI units in the twin's
world frame, plus the transform world → robot frame (mm). It already includes the measured link
length and TCP offset (config/arm_geometry.yaml). Then copies the calibration files the DART
needs (servo_calibration, camera, workspace, webcam lock). Run it again after any calibration.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402

DART = ROOT / "DART"
SPACING = 0.005          # m: hull faces filled with points this far apart (wall-edge contacts between vertices)


def fill_faces(verts, faces):
    """Hull vertices + points on every triangle every ~SPACING, duplicates (closer than SPACING/2) removed."""
    out = [verts]
    for A, B, C in faces:
        n = int(np.ceil(max(np.linalg.norm(B - A), np.linalg.norm(C - A), np.linalg.norm(C - B)) / SPACING))
        if n < 2:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        k = (i + j) <= n
        out.append(A + np.outer(i[k] / n, B - A) + np.outer(j[k] / n, C - A))
    P = np.vstack(out)
    _, keep = np.unique(np.round(P / (SPACING / 2)), axis=0, return_index=True)
    return P[np.sort(keep)]


def main():
    import mujoco

    sim = ArmSim(calibration=True, geometry=True)
    m = sim.model
    conv = SimToRobot(sim)
    chain = []
    b = m.body("claw").id
    while b != 0:
        chain.append(b)
        b = m.body_parentid[b]
    chain = chain[::-1]                                     # base_link ... claw
    bodies = []
    for b in chain:
        js = [k for k in range(m.njnt) if m.jnt_bodyid[k] == b]
        entry = {"name": m.body(b).name, "pos": m.body_pos[b].tolist(), "quat": m.body_quat[b].tolist(),
                 "mass": float(m.body_mass[b]), "com": m.body_ipos[b].tolist()}
        if js:
            k = js[0]
            entry["joint"] = {"name": m.joint(k).name, "anchor": m.jnt_pos[k].tolist(), "axis": m.jnt_axis[k].tolist()}
        bodies.append(entry)
    # closing axis of the fingers in the claw frame (= wrist_pitch axis at the zero pose) and which side is LEFT
    d0 = sim._kin(np.zeros(sim.n_arm))
    R0 = d0.xmat[sim.tool_body].reshape(3, 3)
    a_local = R0.T @ d0.xaxis[m.joint("wrist_pitch").id]
    a_world = R0 @ a_local
    left_sign = 1.0 if (a_world[:2] @ conv.Y) > 0 else -1.0
    # surface points of the claw and the wrist link (for the table-clearance check)
    pts = {}
    for name in ("claw", "link4"):
        bid = m.body(name).id
        P = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            allv = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            v = allv
            ga = int(m.mesh_graphadr[mid])
            if ga >= 0:
                # MuJoCo's convex hull of this mesh (what it collides with), its faces filled with points
                # every ~SPACING: a face can cross a wall edge between two vertices
                nv, nf = int(m.mesh_graph[ga]), int(m.mesh_graph[ga + 1])
                end = ga + 2 + 3 * nv + 6 * nf
                F = allv[m.mesh_graph[end - 3 * nf:end].reshape(-1, 3)]
                v = fill_faces(allv[m.mesh_graph[ga + 2 + nv: ga + 2 + 2 * nv]], F)
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            P.append((Rg.reshape(3, 3) @ v.T).T + m.geom_pos[g])
        P = np.vstack(P)
        pts[name] = P.round(5).tolist()
    model = {
        "about": "Calibrated kinematic model of the arm, exported from the MuJoCo twin by tools/export_dart_model.py. "
                 "World frame of the twin, metres. robot frame (mm): origin on the base rotation axis at table level, "
                 "+X forward, +Y = robot left (camera right), +Z up.",
        "joints": list(ARM_JOINTS),
        "bodies": bodies,
        "tcp": m.site_pos[sim.tcp_id].tolist(),
        "tool_axis_local": sim.tool_axis_local.tolist(),
        "closing_axis_local": a_local.tolist(),
        "left_finger_sign": left_sign,
        "robot_frame": {"axis_xy": conv.axis.tolist(), "X": conv.X.tolist(), "Y": conv.Y.tolist()},
        "surface_points": pts,
        "gravity": 9.81,
    }
    (DART / "config").mkdir(parents=True, exist_ok=True)
    (DART / "config" / "robot_model.yaml").write_text(yaml.safe_dump(model, sort_keys=False, width=200))
    for f in ("servo_calibration.yaml", "camera.yaml", "workspace.yaml", "webcam_lock.yaml"):
        shutil.copy2(ROOT / "config" / f, DART / "config" / f)
    print(f"wrote DART/config/robot_model.yaml ({len(bodies)} bodies) and copied the calibration files")


if __name__ == "__main__":
    main()
