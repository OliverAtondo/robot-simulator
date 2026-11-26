"""Build the arm's MuJoCo model (MJCF) from STLs exported from Fusion 360.

Idea: Fusion exports each body as an STL in assembly coordinates. In the config file
(cad/robot_config.yaml) you group those STLs by link and give each joint's
position/axis (measured in Fusion with Inspect > Measure). This script:
  1. Reads and transforms the meshes (units → m, up axis → +Z).
  2. Merges each link's meshes, expresses them in their joint frame and
     optionally simplifies them.
  3. Computes mass, center of mass and inertia of each link.
  4. Writes models/arm_cad.xml + models/meshes/cad/*.stl.

Usage:
    python tools/build_mjcf.py                       # uses cad/robot_config.yaml
    python tools/build_mjcf.py --config other.yaml --preview
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.cad import (  # noqa: E402
    UNIT_SCALE,
    combine_mass_properties,
    read_stl,
    robust_mass_properties,
    simplify,
    up_axis_rotation,
    write_stl,
)
from arm_ai.paths import ROOT  # noqa: E402

DEFAULT_COLOR = [0.3, 0.3, 0.33, 1.0]


def fmt(v, nd=6) -> str:
    return " ".join(f"{x:.{nd}g}" for x in np.atleast_1d(v))


def load_config(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class Builder:
    def __init__(self, cfg: dict, cfg_dir: Path):
        self.cfg = cfg
        self.scale = UNIT_SCALE[cfg.get("units", "mm")]
        self.R = up_axis_rotation(cfg.get("up_axis", "y"))
        self.stl_dir = (ROOT / cfg.get("stl_dir", "cad/stl_raw")).resolve()
        self.output = (ROOT / cfg.get("output", "models/arm_cad.xml")).resolve()
        self.mesh_dir = self.output.parent / "meshes" / "cad"
        self.links = cfg["links"]
        self.by_name = {l["name"]: l for l in self.links}
        self._validate()

    # ------------------------------------------------------------------ validation
    def _validate(self):
        names = set()
        for l in self.links:
            if l["name"] in names:
                raise SystemExit(f"Duplicate link: {l['name']}")
            names.add(l["name"])
            parent = l.get("parent", "world")
            if parent != "world" and parent not in names:
                raise SystemExit(
                    f"'{l['name']}': parent '{parent}' must be declared EARLIER in the list."
                )
            j = l.get("joint")
            if j and (j.get("pos") is None or j.get("axis") is None):
                raise SystemExit(
                    f"Missing 'pos' or 'axis' for joint '{j.get('name')}' of link "
                    f"'{l['name']}'. Measure them in Fusion (see docs/fusion_to_mujoco.md)."
                )
        if not self.stl_dir.exists() or not list(self.stl_dir.glob("*.stl")):
            raise SystemExit(f"No STLs in {self.stl_dir}. Export from Fusion first.")

    # ------------------------------------------------------------------ geometry
    def T(self, p) -> np.ndarray:
        """CAD point → MuJoCo world frame (before the floor offset)."""
        return self.R @ (np.asarray(p, dtype=float) * self.scale)

    def assign_files(self) -> dict[str, list[Path]]:
        files = sorted(self.stl_dir.glob("*.stl"), key=lambda p: p.name.lower())
        assigned: dict[str, list[Path]] = {l["name"]: [] for l in self.links}
        unassigned = []
        for f in files:
            hits = [
                l["name"]
                for l in self.links
                if any(fnmatch.fnmatch(f.name.lower(), p.lower()) for p in l.get("meshes", []))
            ]
            if not hits:
                unassigned.append(f)
                continue
            if len(hits) > 1:
                print(f"  warning: '{f.name}' matches {hits}; assigning it to '{hits[0]}'")
            assigned[hits[0]].append(f)

        policy = self.cfg.get("unassigned", "warn")
        if unassigned:
            names = "\n    ".join(f.name for f in unassigned)
            if policy == "error":
                raise SystemExit(f"Unassigned STLs:\n    {names}")
            if policy in self.by_name:
                assigned[policy].extend(unassigned)
                print(f"  {len(unassigned)} STLs without a pattern → added to '{policy}'")
            else:
                print(f"  warning: {len(unassigned)} unassigned STLs (ignored):\n    {names}")
        return assigned

    def color_for(self, fname: str) -> tuple:
        for pat, rgba in (self.cfg.get("colors") or {}).items():
            if fnmatch.fnmatch(fname.lower(), pat.lower()):
                return tuple(rgba)
        return tuple(DEFAULT_COLOR)

    # ------------------------------------------------------------------ build
    def build(self) -> Path:
        assigned = self.assign_files()
        cfg = self.cfg

        # Meshes in the world frame (m, Z up)
        world_tris: dict[str, list[tuple[Path, np.ndarray]]] = {}
        all_pts = []
        for name, files in assigned.items():
            world_tris[name] = []
            for f in files:
                t = read_stl(f) * self.scale
                t = t @ self.R.T
                world_tris[name].append((f, t))
                all_pts.append(t.reshape(-1, 3))
        if not all_pts:
            raise SystemExit("No STL was assigned to any link.")
        all_pts = np.concatenate(all_pts)

        # Origin of each link (world frame, unshifted)
        origin: dict[str, np.ndarray] = {}
        for l in self.links:
            parent = l.get("parent", "world")
            if l.get("joint"):
                origin[l["name"]] = self.T(l["joint"]["pos"])
            elif l.get("origin") is not None:
                origin[l["name"]] = self.T(l["origin"])
            else:
                origin[l["name"]] = origin[parent] if parent != "world" else np.zeros(3)

        # Global shift: base on the floor and/or base axis at x=y=0
        shift = np.zeros(3)
        if cfg.get("place_on_floor", True):
            shift[2] = -all_pts[:, 2].min()
        cj = cfg.get("center_on_joint")
        if cj:
            link = next(l for l in self.links if (l.get("joint") or {}).get("name") == cj)
            shift[:2] = -origin[link["name"]][:2]

        # Remove previously generated meshes
        self.mesh_dir.mkdir(parents=True, exist_ok=True)
        for old in self.mesh_dir.glob("*.stl"):
            old.unlink()

        root = ET.Element("mujoco", model=cfg.get("model_name", "arm6dof_cad"))
        meshdir = os.path.relpath(self.mesh_dir, self.output.parent).replace("\\", "/")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true",
                      meshdir=meshdir, inertiafromgeom="false")
        ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast")
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3", specular="0 0 0")
        ET.SubElement(vis, "global", azimuth="135", elevation="-25")

        asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.35 0.45 0.6",
                      rgb2="0 0 0", width="512", height="512")
        ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker",
                      rgb1="0.2 0.25 0.3", rgb2="0.15 0.2 0.25", width="300", height="300",
                      mark="edge", markrgb="0.3 0.35 0.4")
        ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="8 8", reflectance="0.1")

        servo = cfg.get("servo", {})
        default = ET.SubElement(root, "default")
        ET.SubElement(default, "joint", damping=str(servo.get("damping", 0.08)),
                      armature=str(servo.get("armature", 0.002)), frictionloss="0.01")
        fr = servo.get("forcerange", 2.0)
        ET.SubElement(default, "position", kp=str(servo.get("kp", 50)), kv=str(servo.get("kv", 1.0)),
                      forcerange=f"{-fr} {fr}")
        dv = ET.SubElement(default, "default", {"class": "visual"})
        ET.SubElement(dv, "geom", type="mesh", contype="0", conaffinity="0", group="2", density="0")
        dc = ET.SubElement(default, "default", {"class": "collision"})
        # contype 2 / conaffinity 1: collides with floor/objects, not with itself
        ET.SubElement(dc, "geom", type="mesh", contype="2", conaffinity="1", group="3",
                      density="0", rgba="0.8 0.3 0.3 0.3", friction="1 0.005 0.0001")

        world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "light", pos="0 0 1.5", dir="0 0 -1", directional="true")
        ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 0.05",
                      material="grid", contype="1", conaffinity="1")
        tgt = ET.SubElement(world, "body", name="target", mocap="true", pos="0.15 0 0.2")
        ET.SubElement(tgt, "geom", type="sphere", size="0.012", rgba="0.1 0.9 0.2 0.6",
                      contype="0", conaffinity="0")

        voxel = float(cfg.get("simplify_voxel", 0.0)) * self.scale
        density = float(cfg.get("default_density", 1500.0))
        body_el: dict[str, ET.Element] = {"world": world}
        actuators, report = [], []

        for l in self.links:
            name, parent = l["name"], l.get("parent", "world")
            o = origin[name]
            rel = o + shift if parent == "world" else o - origin[parent]
            b = ET.SubElement(body_el[parent], "body", name=name, pos=fmt(rel))
            body_el[name] = b

            # Mass properties (per file, then combined)
            parts = []
            for f, t in world_tris[name]:
                vol, com, inertia = robust_mass_properties(t - o)
                parts.append((vol * density, com, inertia * density))
            if parts:
                m, com, I = combine_mass_properties(parts)
                if l.get("mass"):
                    k = float(l["mass"]) / m
                    m, I = m * k, I * k
            else:
                m, com, I = float(l.get("mass", 0.01)), np.zeros(3), np.eye(3) * 1e-6
            evals, evecs = np.linalg.eigh(I)
            evals = np.maximum(evals, 1e-9)
            # fullinertia in the body frame (symmetric inertia)
            I = evecs @ np.diag(evals) @ evecs.T
            ET.SubElement(b, "inertial", pos=fmt(com), mass=f"{m:.6g}",
                          fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))

            j = l.get("joint")
            if j:
                jtype = j.get("type", "hinge")
                axis = self.R @ np.asarray(j["axis"], dtype=float)
                axis /= np.linalg.norm(axis)
                lo, hi = j.get("range", [-90, 90])
                if jtype == "hinge":
                    lo, hi = np.radians(lo), np.radians(hi)
                else:
                    lo, hi = lo * self.scale, hi * self.scale
                jattrs = dict(name=j["name"], type=jtype, axis=fmt(axis), range=f"{lo:.5g} {hi:.5g}")
                for k in ("damping", "armature"):
                    if k in j:
                        jattrs[k] = str(j[k])
                ET.SubElement(b, "joint", jattrs)
                if j.get("actuated", True):
                    actuators.append((j.get("actuator", j["name"]), j["name"], lo, hi, j))

            # Geometry: one mesh per (link, color)
            groups: dict[tuple, list[np.ndarray]] = {}
            for f, t in world_tris[name]:
                groups.setdefault(self.color_for(f.name), []).append(t - o)
            ntri = 0
            for k, (rgba, tris_list) in enumerate(groups.items()):
                tris = simplify(np.concatenate(tris_list), voxel)
                if len(tris) < 4:
                    continue
                mesh_name = f"{name}_{k}"
                write_stl(self.mesh_dir / f"{mesh_name}.stl", tris)
                ET.SubElement(asset, "mesh", name=mesh_name, file=f"{mesh_name}.stl")
                ET.SubElement(b, "geom", {"class": "visual", "mesh": mesh_name, "rgba": fmt(rgba, 3)})
                if l.get("collision", True):
                    ET.SubElement(b, "geom", {"class": "collision", "mesh": mesh_name})
                ntri += len(tris)
            report.append((name, parent, len(world_tris[name]), ntri, m))

        tcp = cfg.get("tcp")
        if not tcp or tcp.get("pos") is None:
            raise SystemExit("Define 'tcp: {link: ..., pos: [...]}' (gripper tip).")
        site_pos = self.T(tcp["pos"]) - origin[tcp["link"]]
        ET.SubElement(body_el[tcp["link"]], "site", name="tcp", pos=fmt(site_pos),
                      size="0.005", rgba="1 0.2 0.2 1")

        eqs = cfg.get("equalities") or []
        if eqs:
            eq = ET.SubElement(root, "equality")
            for e in eqs:
                ET.SubElement(eq, "joint", joint1=e["joint1"], joint2=e["joint2"],
                              polycoef=f"0 {e.get('ratio', 1)} 0 0 0")

        act = ET.SubElement(root, "actuator")
        for aname, jname, lo, hi, j in actuators:
            attrs = dict(name=aname, joint=jname, ctrlrange=f"{lo:.5g} {hi:.5g}")
            for k in ("kp", "kv"):
                if k in j:
                    attrs[k] = str(j[k])
            if "forcerange" in j:
                attrs["forcerange"] = f"{-j['forcerange']} {j['forcerange']}"
            ET.SubElement(act, "position", attrs)

        ET.indent(root)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        header = "<!-- GENERATED by tools/build_mjcf.py from cad/robot_config.yaml. Do not edit by hand. -->\n"
        self.output.write_text(header + ET.tostring(root, encoding="unicode"), encoding="utf-8")

        print(f"\n{'link':<16}{'parent':<16}{'STL':>5}{'tris':>10}{'mass [g]':>10}")
        for name, parent, nf, nt, m in report:
            print(f"{name:<16}{parent:<16}{nf:>5}{nt:>10}{m * 1000:>10.1f}")
        print(f"\nWrote: {self.output}")
        return self.output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "cad" / "robot_config.yaml"))
    ap.add_argument("--preview", action="store_true", help="open the viewer when done")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    out = Builder(load_config(cfg_path), cfg_path.parent).build()

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(out))  # validate that it compiles
    print(f"OK: MuJoCo compiles the model (nq={model.nq}, nu={model.nu}, nmesh={model.nmesh})")
    if args.preview:
        import mujoco.viewer

        mujoco.viewer.launch(model)


if __name__ == "__main__":
    main()
