"""Adapt an MJCF exported by a Fusion add-in (e.g. models/Arm.xml) to this repo.

The Fusion XML contains meshes, masses and joints, but no actuators, limits, TCP, or
floor/target. This script does NOT modify your file: it generates models/arm_cad.xml,
which is what the scripts use. Run it again every time you re-export from Fusion.

What it does:
  - Renames the joints, in base → tip order, to:
    base_yaw, shoulder, elbow, wrist_pitch, wrist_roll
  - Gives them limits (±90° by default) and a position servo each
    (at runtime, config/servo_calibration.yaml overrides these limits)
  - Adds the `tcp` site at the tip of the last link (estimated, or use --tcp)
  - Removes the original plane and adds floor, walls, lights, target and contact rules

Usage:
    python tools/adapt_fusion_mjcf.py
    python tools/adapt_fusion_mjcf.py --input models/Arm.xml --range 90 --tcp 0.0 -0.04 0.49
    python tools/adapt_fusion_mjcf.py --ranges "base_yaw=-90:90" "shoulder=-80:80"
"""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.cad import read_stl  # noqa: E402
from arm_ai.paths import MODELS_DIR  # noqa: E402
from arm_ai.sim import ARM_JOINTS  # noqa: E402

SCENE = """
<mujoco>
  <option timestep="0.002" integrator="implicitfast"/>
  <!-- initial camera: centered on the workspace, close to the arm -->
  <statistic center="0.12 0 0.12" extent="0.32"/>
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="160" elevation="-30"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <!-- aqua-green background (same as the walls) -->
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.88 0.80" rgb2="0.25 0.65 0.58" width="512" height="512"/>
    <!-- white floor -->
    <material name="floor" rgba="1 1 1 1"/>
    <material name="wall" rgba="0.36 0.80 0.71 1"/>
    <material name="arm" rgba="0.32 0.34 0.38 1" specular="0.5" shininess="0.5"/>
  </asset>
  <default>
    <joint damping="{damping}" armature="{armature}" frictionloss="0.01"/>
    <position kp="{kp}" kv="{kv}" forcerange="-{force} {force}"/>
  </default>
</mujoco>
"""


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def parse_vec(s, default):
    return np.array([float(x) for x in s.split()]) if s else np.array(default, float)


def estimate_tcp(body: ET.Element, mesh_files: dict, mesh_scale: dict, base_dir: Path):
    """Centroid of the last 15 mm of the last link's mesh, along its joint axis."""
    joint = body.find("joint")
    axis = parse_vec(joint.get("axis") if joint is not None else None, [0, 0, 1])
    axis /= np.linalg.norm(axis)
    anchor = parse_vec(joint.get("pos") if joint is not None else None, [0, 0, 0])
    pts = []
    for g in body.findall("geom"):
        if g.get("type") != "mesh":
            continue
        name = g.get("mesh")
        v = read_stl(base_dir / mesh_files[name]).reshape(-1, 3) * mesh_scale[name]
        pts.append(v + parse_vec(g.get("pos"), [0, 0, 0]))  # assumes an unrotated geom
    pts = np.concatenate(pts)
    proj = (pts - anchor) @ axis
    if abs(proj.min()) > abs(proj.max()):  # the link extends towards -axis
        axis, proj = -axis, -proj
    tip = pts[proj > proj.max() - 0.015]
    return tip.mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(MODELS_DIR / "Arm.xml"))
    ap.add_argument("--output", default=str(MODELS_DIR / "arm_cad.xml"))
    ap.add_argument("--range", type=float, default=90.0, help="± limit in degrees for all joints")
    ap.add_argument("--ranges", nargs="*", default=[], help='per joint: "shoulder=-80:80"')
    ap.add_argument("--tcp", nargs=3, type=float, default=None,
                    help="TCP position in the last link's frame (m)")
    ap.add_argument("--kp", type=float, default=50)
    ap.add_argument("--kv", type=float, default=1.0)
    ap.add_argument("--force", type=float, default=2.0, help="max servo torque (N·m)")
    args = ap.parse_args()

    src = Path(args.input).resolve()
    out = Path(args.output).resolve()
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")

    # --- joints in base → tip order
    joints = list(world.iter("joint"))
    if len(joints) != len(ARM_JOINTS):
        sys.exit(f"Expected {len(ARM_JOINTS)} joints but found {len(joints)}: "
                 f"{[j.get('name') for j in joints]}")
    ranges = {n: (-args.range, args.range) for n in ARM_JOINTS}
    for r in args.ranges:
        n, lim = r.split("=")
        lo, hi = lim.split(":")
        ranges[n] = (float(lo), float(hi))

    print("Joints:")
    for j, new in zip(joints, ARM_JOINTS):
        print(f"  {j.get('name'):26s} -> {new:12s} range {ranges[new][0]:+.0f}..{ranges[new][1]:+.0f} deg")
        j.set("name", new)
        lo, hi = np.radians(ranges[new])
        j.set("range", f"{lo:.5g} {hi:.5g}")

    # --- remove original planes/lights; arm geoms: material + contact rules
    for g in list(world.findall("geom")):
        if g.get("type") == "plane":
            world.remove(g)
    for l in list(world.findall("light")):
        world.remove(l)
    for g in world.iter("geom"):
        g.set("material", "arm")
        g.set("contype", "2")      # collides with floor/objects (conaffinity 1)...
        g.set("conaffinity", "1")  # ...but not with itself

    # --- TCP on the last link
    bodies = list(world.iter("body"))
    last = bodies[-1]
    asset = root.find("asset")
    mesh_files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
    mesh_scale = {m.get("name"): parse_vec(m.get("scale"), [1, 1, 1]) for m in asset.findall("mesh")}
    tcp = np.array(args.tcp) if args.tcp else estimate_tcp(last, mesh_files, mesh_scale, src.parent)
    ET.SubElement(last, "site", name="tcp", pos=fmt(tcp), size="0.006", rgba="1 0.2 0.2 1")
    print(f"TCP on '{last.get('name')}': {np.round(tcp, 4)} m {'(estimated)' if not args.tcp else ''}")

    # --- shared scene (options, visuals, floor, walls, target)
    scene = ET.fromstring(SCENE.format(damping=0.08, armature=0.002, kp=args.kp, kv=args.kv,
                                       force=args.force))
    compiler = root.find("compiler")
    compiler.set("autolimits", "true")
    insert_at = list(root).index(compiler) + 1
    for el in (scene.findall("option") + scene.findall("statistic") + scene.findall("visual")
               + scene.findall("default")):
        root.insert(insert_at, el)
        insert_at += 1
    for el in scene.find("asset"):
        asset.append(el)
    # overhead spotlight on the workspace (a directional light caused floor artifacts)
    world.insert(0, ET.Element("light", pos="0.12 0.05 1.2", dir="0 0 -1", cutoff="50", exponent="1",
                               castshadow="true", diffuse="0.6 0.6 0.6"))
    world.insert(1, ET.Element("geom", name="floor", type="plane", size="0.7 0.7 0.05",
                               material="floor", contype="1", conaffinity="1"))
    # Walls (back and sides); the front (+X) is left open towards the camera
    for i, (name, pos, size) in enumerate([
        ("wall_back", "-0.7 0 0.3", "0.01 0.7 0.3"),
        ("wall_left", "0 0.7 0.3", "0.7 0.01 0.3"),
        ("wall_right", "0 -0.7 0.3", "0.7 0.01 0.3"),
    ]):
        world.insert(2 + i, ET.Element("geom", name=name, type="box", pos=pos, size=size,
                                       material="wall", contype="1", conaffinity="1"))
    tgt = ET.Element("body", name="target", mocap="true", pos="0.15 0 0.2")
    ET.SubElement(tgt, "geom", type="sphere", size="0.012", rgba="0.1 0.9 0.2 0.6",
                  contype="0", conaffinity="0")
    world.insert(5, tgt)

    # --- actuators
    for old in root.findall("actuator"):
        root.remove(old)
    act = ET.SubElement(root, "actuator")
    for n in ARM_JOINTS:
        lo, hi = np.radians(ranges[n])
        ET.SubElement(act, "position", name=n, joint=n, ctrlrange=f"{lo:.5g} {hi:.5g}")

    # mesh paths relative to the output file
    for m in asset.findall("mesh"):
        f = (src.parent / m.get("file")).resolve()
        m.set("file", Path(os.path.relpath(f, out.parent)).as_posix())

    ET.indent(root)
    header = f"<!-- GENERATED by tools/adapt_fusion_mjcf.py from {src.name}. Do not edit by hand. -->\n"
    out.write_text(header + ET.tostring(root, encoding="unicode"), encoding="utf-8")

    import mujoco

    # Normalize axis signs: base_yaw/wrist_roll towards +Z and the pitch joints towards +Y
    # (in the zero pose), so that "positive angle" means the same thing for every servo.
    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ref = {"base_yaw": 2, "shoulder": 1, "elbow": 1, "wrist_pitch": 1, "wrist_roll": 2}
    flipped = []
    for j in joints:
        n = j.get("name")
        world_axis = data.joint(n).xaxis
        k = ref[n] if abs(world_axis[ref[n]]) > 0.5 else int(np.argmax(np.abs(world_axis)))
        if world_axis[k] < 0:
            j.set("axis", fmt(-parse_vec(j.get("axis"), [0, 0, 1])))
            flipped.append(n)
    if flipped:
        print(f"Flipped axes for consistent sign: {flipped}")
        out.write_text(header + ET.tostring(root, encoding="unicode"), encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(out))
    print(f"Wrote {out}  (nq={model.nq}, nu={model.nu}, total mass "
          f"{model.body_mass.sum() * 1000:.0f} g)")


if __name__ == "__main__":
    main()
