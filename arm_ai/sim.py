"""Thin wrapper over MuJoCo with what RL, IK and the hardware bridge need."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from arm_ai.paths import default_model_path

# Arm joints (excluding the gripper). Actuators share the same names.
ARM_JOINTS = ("base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll")
GRIPPER_ACTUATOR = "gripper"
TCP_SITE = "tcp"
TARGET_BODY = "target"


class ArmSim:
    def __init__(self, model_path: str | Path | None = None, calibration: bool | str | Path = True,
                 geometry: bool | str | Path = True, spec_edit=None):
        """calibration: True = take joint limits from config/servo_calibration.yaml,
        False = keep the limits in the XML, or a path to another calibration file.
        geometry: True = apply the real link lengths of config/arm_geometry.yaml."""
        self.model_path = Path(model_path) if model_path else default_model_path()
        if spec_edit is None:
            self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        else:                                  # e.g. add an object seen by the camera
            spec = mujoco.MjSpec.from_file(str(self.model_path))
            spec_edit(spec)
            self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.arm_act = np.array([m.actuator(n).id for n in ARM_JOINTS])
        self.arm_jnt = np.array([m.joint(n).id for n in ARM_JOINTS])
        self.arm_qadr = m.jnt_qposadr[self.arm_jnt]
        self.arm_dadr = m.jnt_dofadr[self.arm_jnt]
        if geometry:
            self.apply_geometry(None if geometry is True else geometry)
        if calibration:
            self.apply_calibration(None if calibration is True else calibration)
        self.ctrl_low = m.actuator_ctrlrange[self.arm_act, 0].copy()
        self.ctrl_high = m.actuator_ctrlrange[self.arm_act, 1].copy()

        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR)
        self.gripper_act = gid if gid >= 0 else None

        self.tcp_id = m.site(TCP_SITE).id
        self.tool_body = m.site_bodyid[self.tcp_id]
        # Tool direction in the last link's frame: from the roll axis towards the TCP
        roll = m.joint("wrist_roll").id
        v = m.site_pos[self.tcp_id] - m.jnt_pos[roll]
        self.tool_axis_local = v / np.linalg.norm(v)

        self.tcp_local_cad = m.site_pos[self.tcp_id].copy()   # before any measured offset
        if geometry:
            self.apply_tcp_offset(None if geometry is True else geometry)

        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODY)
        self.target_mocap = m.body_mocapid[bid] if bid >= 0 else -1

        self._scratch = mujoco.MjData(m)  # for FK without touching the real state
        self.reset()

    # joint → the joint at the other end of its link (whose body gets moved)
    _LINKS = {"shoulder_to_elbow": ("shoulder", "elbow"), "elbow_to_wrist": ("elbow", "wrist_pitch")}

    def apply_geometry(self, path=None) -> None:
        """Set axis-to-axis link lengths measured on the real arm (config/arm_geometry.yaml).
        Only the distance in the link's rotation plane changes (the CAD anchors sit at arbitrary
        points along each axis); the child body and everything after it are moved."""
        import yaml

        from arm_ai.paths import ROOT

        f = Path(path) if path else ROOT / "config" / "arm_geometry.yaml"
        if not f.exists():
            return
        lengths = (yaml.safe_load(f.read_text()) or {}).get("link_lengths_mm") or {}
        m = self.model
        for key, mm in lengths.items():
            a_name, b_name = self._LINKS[key]
            d = mujoco.MjData(m)
            mujoco.mj_kinematics(m, d)
            A, B = d.joint(a_name).xanchor.copy(), d.joint(b_name).xanchor.copy()
            ax = d.xaxis[m.joint(a_name).id]
            v = B - A
            inplane = v - (v @ ax) * ax
            L = np.linalg.norm(inplane)
            child = m.jnt_bodyid[m.joint(b_name).id]
            parent = m.body_parentid[child]
            u_local = d.xmat[parent].reshape(3, 3).T @ (inplane / L)
            m.body_pos[child] += (mm / 1000.0 - L) * u_local

    def apply_tcp_offset(self, path=None) -> None:
        """Move the tcp site to the REAL grasp point (config/arm_geometry.yaml tcp_offset_mm:
        [forward along the tool, claw's left, up], at the reference pose base = roll = 0). The
        tool direction (tool_axis_local) keeps using the CAD tip, so the claw is not tilted."""
        import yaml

        from arm_ai.paths import ROOT

        f = Path(path) if path else ROOT / "config" / "arm_geometry.yaml"
        if not f.exists():
            return
        off = (yaml.safe_load(f.read_text()) or {}).get("tcp_offset_mm")
        if not off:
            return
        m = self.model
        d = mujoco.MjData(m)
        q = np.radians([0, 20, 75, 100, 0])               # claw pointing forward / down, roll 0
        d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[self.tool_body].reshape(3, 3)
        fwd = R @ self.tool_axis_local
        left = d.xaxis[m.joint("wrist_pitch").id].copy()   # ⟂ to the arm plane
        # make "left" point to the robot's left (+Y of the robot frame) at base_yaw = 0
        sh = d.xaxis[m.joint("shoulder").id]
        arm_fwd = np.cross(sh, [0, 0, 1.0])
        tip = d.site_xpos[self.tcp_id] - d.joint("base_yaw").xanchor
        if arm_fwd[:2] @ tip[:2] < 0:
            arm_fwd = -arm_fwd
        robot_left = np.cross([0, 0, 1.0], arm_fwd)
        if left @ robot_left < 0:
            left = -left
        up = np.cross(fwd, left)
        world = (off[0] * fwd + off[1] * left + off[2] * up) / 1000.0
        m.site_pos[self.tcp_id] = self.tcp_local_cad + R.T @ world

    def apply_calibration(self, path=None) -> None:
        """Joint limits = range of the calibrated real servo."""
        from arm_ai.calibration import CALIBRATION_FILE, load_calibration, sim_range_rad

        if path is None and not CALIBRATION_FILE.exists():
            return
        cal = load_calibration(path)
        for name, j, a in zip(ARM_JOINTS, self.arm_jnt, self.arm_act):
            if name in cal.get("joints", {}):
                lo, hi = sim_range_rad(cal["joints"][name])
                self.model.jnt_range[j] = (lo, hi)
                self.model.jnt_limited[j] = 1
                self.model.actuator_ctrlrange[a] = (lo, hi)

    # ------------------------------------------------------------------ state
    @property
    def n_arm(self) -> int:
        return len(ARM_JOINTS)

    @property
    def dt(self) -> float:
        return self.model.opt.timestep

    def reset(self, q: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if q is None:  # zero pose, clipped to the calibrated limits
            q = np.clip(np.zeros(self.n_arm), self.model.jnt_range[self.arm_jnt, 0],
                        self.model.jnt_range[self.arm_jnt, 1])
        self.data.qpos[self.arm_qadr] = q
        self.data.ctrl[self.arm_act] = q
        mujoco.mj_forward(self.model, self.data)

    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def qd(self) -> np.ndarray:
        return self.data.qvel[self.arm_dadr].copy()

    def arm_ctrl(self) -> np.ndarray:
        return self.data.ctrl[self.arm_act].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_id].copy()

    def tool_dir(self) -> np.ndarray:
        """Where the tool tip points (unit vector, world frame)."""
        return self.data.xmat[self.tool_body].reshape(3, 3) @ self.tool_axis_local

    # ------------------------------------------------------------------ control
    def set_arm_targets(self, q_target: np.ndarray) -> np.ndarray:
        q_target = np.clip(q_target, self.ctrl_low, self.ctrl_high)
        self.data.ctrl[self.arm_act] = q_target
        return q_target

    def set_gripper(self, opening: float) -> None:
        """opening in [0, 1]: 0 = closed, 1 = open."""
        if self.gripper_act is None:
            return
        lo, hi = self.model.actuator_ctrlrange[self.gripper_act]
        self.data.ctrl[self.gripper_act] = lo + np.clip(opening, 0, 1) * (hi - lo)

    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)

    def set_target_marker(self, pos: np.ndarray) -> None:
        if self.target_mocap >= 0:
            self.data.mocap_pos[self.target_mocap] = pos

    # ------------------------------------------------------------------ magnet-style grasp
    def attach(self, weld_name: str) -> None:
        """Activate a weld constraint (tool ↔ object) keeping the current relative pose.

        Simulates a suction cup / magnet: the current claw is rigid (a poker) and cannot pinch.
        """
        m, d = self.model, self.data
        eq = m.equality(weld_name).id
        b1, b2 = m.eq_obj1id[eq], m.eq_obj2id[eq]
        R1 = d.xmat[b1].reshape(3, 3)
        relpos = R1.T @ (d.xpos[b2] - d.xpos[b1])
        q1inv = np.zeros(4)
        mujoco.mju_negQuat(q1inv, d.xquat[b1])
        relquat = np.zeros(4)
        mujoco.mju_mulQuat(relquat, q1inv, d.xquat[b2])
        m.eq_data[eq, 0:3] = 0.0           # anchor at body2's origin
        m.eq_data[eq, 3:6] = relpos        # pose of body2 in body1's frame
        m.eq_data[eq, 6:10] = relquat
        d.eq_active[eq] = 1

    def detach(self, weld_name: str) -> None:
        self.data.eq_active[self.model.equality(weld_name).id] = 0

    # ------------------------------------------------------------------ kinematics
    def _kin(self, q):
        d = self._scratch
        d.qpos[:] = self.data.qpos
        if q is not None:
            d.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return d

    def fk(self, q: np.ndarray) -> np.ndarray:
        """TCP position for joint configuration q (without simulating)."""
        return self._kin(q).site_xpos[self.tcp_id].copy()

    def fk_tool_dir(self, q: np.ndarray) -> np.ndarray:
        d = self._kin(q)
        return d.xmat[self.tool_body].reshape(3, 3) @ self.tool_axis_local

    def tcp_jacobian(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """TCP Jacobians (position, rotation) with respect to the arm joints."""
        d = self._kin(q)
        mujoco.mj_comPos(self.model, d)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp_id)
        return jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]

    def arm_floor_contacts(self) -> int:
        """Number of contacts between the arm (excluding the base) and the floor."""
        m, d = self.model, self.data
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        base = m.body(0).id
        arm_bodies = {m.jnt_bodyid[j] for j in self.arm_jnt}
        n = 0
        for c in d.contact[: d.ncon]:
            if floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == floor else c.geom1
                b = m.geom_bodyid[other]
                # walk up the tree until we know whether it belongs to the articulated arm
                while b != base and b not in arm_bodies:
                    b = m.body_parentid[b]
                if b in arm_bodies:
                    n += 1
        return n


class SimToRobot:
    """Simulation world (m) → the vision ROBOT frame (mm): origin = base_yaw axis on the table,
    +X = the direction the arm points with base_yaw = 0 (perpendicular to the shoulder axis),
    +Y = left, +Z = up. The CAD model's world X is not exactly that direction, so this rotates."""

    def __init__(self, sim: "ArmSim"):
        m = sim.model
        d = sim._kin(np.zeros(sim.n_arm))
        self.axis = d.joint("base_yaw").xanchor[:2].copy()
        a = d.xaxis[m.joint("shoulder").id].copy()
        fwd = np.cross(a, [0.0, 0.0, 1.0])
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd)
        tip = sim.fk(np.radians([0, 30, 30, 30, 0]))[:2] - self.axis
        if fwd[:2] @ tip < 0:
            fwd = -fwd
        self.X = fwd[:2]
        self.Y = np.array([-fwd[1], fwd[0]])          # Z × X

    def point(self, p_sim) -> np.ndarray:
        p = np.asarray(p_sim, float)
        r = p[..., :2] - self.axis
        return np.stack([r @ self.X, r @ self.Y, p[..., 2]], axis=-1) * 1000.0


def robot_to_sim(conv: "SimToRobot", p_mm) -> np.ndarray:
    """Inverse of SimToRobot.point: robot frame (mm) → simulation world (m)."""
    p = np.asarray(p_mm, float) / 1000.0
    xy = conv.axis + p[0] * conv.X + p[1] * conv.Y
    return np.array([xy[0], xy[1], p[2]])
