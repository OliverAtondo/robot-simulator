import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai import ArmSim  # noqa: E402
from arm_ai.cad import mass_properties, read_stl, simplify, write_stl  # noqa: E402
from arm_ai.ik import solve_ik  # noqa: E402
from arm_ai.paths import MODELS_DIR, default_model_path  # noqa: E402

MODEL = default_model_path()


def box_tris(lo, hi):
    """Closed box (12 triangles, outward normals)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(faces)]


# ---------------------------------------------------------------------- simulation
def test_model_is_stable():
    sim = ArmSim(MODEL)
    sim.reset()
    sim.step(1000)
    assert np.all(np.abs(sim.q()) < 0.05)
    assert sim.tcp_pos()[2] > 0.4


def test_position_servo_tracks_target():
    sim = ArmSim(MODEL)
    goal = np.array([0.5, 0.4, -0.6, 0.5, 0.3])
    sim.set_arm_targets(goal)
    sim.step(1500)  # 3 s
    assert np.allclose(sim.q(), goal, atol=0.03)


def test_ik_reaches_reachable_point():
    sim = ArmSim(MODEL)
    target = sim.fk(np.array([0.6, 0.5, 0.7, -0.4, 0.0]))
    q, err, ok = solve_ik(sim, target, q0=np.zeros(5))
    assert ok and err < 1e-3


def test_reach_env_runs():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from arm_ai.envs import ReachEnv

    env = ReachEnv(model_path=str(MODEL))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape and np.isfinite(r)


# ---------------------------------------------------------------------- CAD
def test_stl_roundtrip_and_mass(tmp_path):
    t = box_tris([0, 0, 0], [2, 3, 4])
    write_stl(tmp_path / "b.stl", t)
    t2 = read_stl(tmp_path / "b.stl")
    vol, com, inertia = mass_properties(t2)
    assert vol == pytest.approx(24, rel=1e-5)
    assert np.allclose(com, [1, 1.5, 2], atol=1e-5)
    assert inertia[0, 0] == pytest.approx(24 / 12 * (9 + 16), rel=1e-4)
    assert len(simplify(t2, 0.1)) == 12


def test_builder_from_fake_fusion_export(tmp_path):
    """Two parts exported Y-up in mm, as from Fusion."""
    pytest.importorskip("yaml")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from build_mjcf import Builder

    stl = tmp_path / "stl"
    stl.mkdir()
    write_stl(stl / "Arm v1_Base.stl", box_tris([-50, 0, -50], [50, 20, 50]))
    write_stl(stl / "Arm v1_Link.stl", box_tris([-5, 20, -5], [5, 120, 5]))
    cfg = {
        "units": "mm", "up_axis": "y", "stl_dir": str(stl), "output": str(tmp_path / "out" / "m.xml"),
        "default_density": 1000, "center_on_joint": "j1",
        "links": [
            {"name": "base", "parent": "world", "meshes": ["*base*"], "mass": 0.5},
            {"name": "link", "parent": "base", "meshes": ["*link*"],
             "joint": {"name": "j1", "pos": [0, 20, 0], "axis": [0, 0, 1], "range": [-90, 90]}},
        ],
        "tcp": {"link": "link", "pos": [0, 120, 0]},
    }
    out = Builder(cfg, tmp_path).build()
    m = mujoco.MjModel.from_xml_path(str(out))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    assert np.allclose(d.body("link").xpos, [0, 0, 0.02], atol=1e-6)  # Y-up → Z-up
    assert np.allclose(d.site("tcp").xpos, [0, 0, 0.12], atol=1e-6)
    assert m.body("base").mass[0] == pytest.approx(0.5)
    assert m.body("link").mass[0] == pytest.approx(1000 * 1e-5, rel=1e-4)  # 10x100x10 mm
    assert np.allclose(m.body("link").ipos, [0, 0, 0.05], atol=1e-6)
    # CAD +Z axis → MuJoCo -Y: rotating +90° swings the TCP sideways... check the distance
    d.qpos[0] = np.pi / 2
    mujoco.mj_forward(m, d)
    assert np.linalg.norm(d.site("tcp").xpos - [0, 0, 0.02]) == pytest.approx(0.1, abs=1e-6)
    assert abs(d.site("tcp").xpos[2] - 0.02) < 1e-6


def test_adapt_fusion_mjcf(tmp_path):
    """The Fusion-exported XML gets adapted: 5 servos, limits, TCP and consistent axes."""
    src = MODELS_DIR / "Arm.xml"
    if not src.exists():
        pytest.skip("models/Arm.xml not found")
    import subprocess

    out = tmp_path / "arm.xml"
    script = Path(__file__).resolve().parent.parent / "tools" / "adapt_fusion_mjcf.py"
    subprocess.run([sys.executable, str(script), "--input", str(src), "--output", str(out)], check=True)
    sim = ArmSim(out, calibration=False)  # XML limits, without calibration
    assert sim.model.nu == 5
    assert np.allclose(sim.ctrl_high, np.radians(90), atol=1e-4)
    for n in ("shoulder", "elbow", "wrist_pitch"):
        assert sim.data.joint(n).xaxis[1] > 0.9  # all pitch joints towards +Y


def test_calibration_sets_sim_limits(tmp_path):
    pytest.importorskip("yaml")
    cal = tmp_path / "cal.yaml"
    cal.write_text(
        "joints:\n"
        "  base_yaw:    {channel: 0, center: 90, direction: 1, min: 0, max: 180}\n"
        "  shoulder:    {channel: 1, center: 90, direction: -1, min: 90, max: 180}\n"
        "  elbow:       {channel: 2, center: 90, direction: 1, min: 0, max: 180}\n"
        "  wrist_pitch: {channel: 3, center: 90, direction: 1, min: 0, max: 180}\n"
        "  wrist_roll:  {channel: 4, center: 90, direction: 1, min: 0, max: 180}\n"
        "gripper: {channel: 5, closed: 40, open: 100}\n", encoding="utf-8")
    sim = ArmSim(MODEL, calibration=cal)
    # direction -1, servo 90..180  →  q ∈ [-90°, 0°]
    assert np.allclose([sim.ctrl_low[1], sim.ctrl_high[1]], [-np.pi / 2, 0], atol=1e-6)
    assert np.allclose(sim.model.jnt_range[sim.arm_jnt[1]], [-np.pi / 2, 0], atol=1e-6)


def test_pick_and_place_sorts_cubes():
    scene = MODELS_DIR / "pick_place.xml"
    if not scene.exists():
        pytest.skip("models/pick_place.xml not found")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from pick_and_place import PickAndPlace

    task = PickAndPlace(ArmSim(scene), seed=3)
    assert task.run_round() == len(task.cubes)


def test_safety_checker_flags_self_collision():
    from arm_ai.safety import SafetyChecker

    sim = ArmSim(MODEL, calibration=False)
    safety = SafetyChecker(sim)
    assert safety.is_safe(np.zeros(5))                          # straight arm
    assert not safety.is_safe(np.radians([0, 0, 130, 60, 0]))   # claw folded into the base


# ---------------------------------------------------------------------- vision
def test_overhead_camera_projection_and_oracle():
    scene = MODELS_DIR / "pick_place.xml"
    if not scene.exists():
        pytest.skip("models/pick_place.xml not found")
    from arm_ai.vision import OracleDetector, OverheadCamera

    sim = ArmSim(scene)
    cam = OverheadCamera(sim.model, sim.data)
    p = np.array([0.2, -0.1, 0.0])
    assert np.allclose(cam.pixel_to_world(cam.world_to_pixel(p)), p, atol=1e-9)

    dets = OracleDetector(cam).detect()
    cubes = [d for d in dets if d.is_cube]
    assert len(cubes) == 6 and sum(not d.is_cube for d in dets) == 2
    for d in cubes:  # every detection lands on a real cube of the same color
        nearest = min((np.linalg.norm(sim.data.body(f"cube_{d.color}_{i}").xpos[:2] - d.xy)
                       for i in range(3)))
        assert nearest < 0.003


def test_pick_and_place_with_camera():
    scene = MODELS_DIR / "pick_place.xml"
    if not scene.exists():
        pytest.skip("models/pick_place.xml not found")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from pick_and_place import PickAndPlace

    task = PickAndPlace(ArmSim(scene), seed=3, vision="oracle")
    assert task.run_round() == len(task.cubes)
