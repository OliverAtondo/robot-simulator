"""Servo play (backlash): make the real arm land where the simulation shows it.

Each servo has a few degrees of play in its gears. Under its own weight a link rests at the
side of that play gravity pushes it to: real angle ≈ commanded − (play / 2) · sign(gravity bias).
config/arm_geometry.yaml `joint_play_deg` (total play per joint, measured with
scripts/protractor_calibrate.py) feeds this module:

    command(q)    angles to SEND so the real arm sags into q          (q + offset)
    uncommand(qc) where the real arm IS for a commanded qc            (inverse, for read-backs)
    offset(q)     the pre-compensation (rad) at pose q

The sign comes from the MuJoCo gravity torque at q, smoothed with tanh (TAU0) so the command
does not jump by the whole play when a joint's load crosses zero (arm near vertical: there the
real position is undefined inside the play anyway). With every play = 0 (default) it is a no-op.
"""

from __future__ import annotations

import numpy as np

TAU0 = 0.03          # N·m: below ~0.3 kg·cm of load the compensation fades out
_state: dict = {}


def joint_play_rad() -> np.ndarray:
    if "play" not in _state:
        import yaml

        from arm_ai.paths import ROOT
        from arm_ai.sim import ARM_JOINTS

        f = ROOT / "config" / "arm_geometry.yaml"
        d = ((yaml.safe_load(f.read_text()) or {}).get("joint_play_deg") or {}) if f.exists() else {}
        _state["play"] = np.radians([float(d.get(j, 0.0) or 0.0) for j in ARM_JOINTS])
    return _state["play"]


def _model():
    if "sim" not in _state:
        import mujoco

        from arm_ai.sim import ArmSim

        sim = ArmSim()
        _state["sim"], _state["data"], _state["mj"] = sim, mujoco.MjData(sim.model), mujoco
    return _state["sim"], _state["data"], _state["mj"]


def offset(q) -> np.ndarray:
    play = joint_play_rad()
    q = np.asarray(q, float)
    if not play.any():
        return np.zeros_like(q)
    sim, d, mj = _model()
    d.qpos[sim.arm_qadr] = q
    d.qvel[:] = 0
    mj.mj_forward(sim.model, d)
    bias = d.qfrc_bias[sim.arm_dadr]           # gravity accelerates the joint along −bias
    return play / 2 * np.tanh(bias / TAU0)


def command(q) -> np.ndarray:
    return np.asarray(q, float) + offset(q)


def uncommand(q_cmd) -> np.ndarray:
    q_cmd = np.asarray(q_cmd, float)
    q = q_cmd - offset(q_cmd)
    return q_cmd - offset(q)                    # one fixed-point step: plenty for a few degrees


def reload() -> None:
    """Forget the cached play (after arm_geometry.yaml changes)."""
    _state.pop("play", None)
