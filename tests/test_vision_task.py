import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
cv2 = pytest.importorskip("cv2")

from arm_ai.correction import ReachCorrection  # noqa: E402
from arm_ai.vision import load_task_config  # noqa: E402
from arm_ai.vision.geometry import CameraModel, MarkerLocalizer, marker_corners_table  # noqa: E402

CFG = load_task_config()


def look_at_camera(eye, target, W=1280, H=720, f=950.0) -> CameraModel:
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    z = (np.asarray(target) - eye) / np.linalg.norm(np.asarray(target) - eye)   # forward
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)                                                       # image right
    y = np.cross(z, x)                                                           # image down
    R = np.vstack([x, y, z])                                                     # table → camera
    return CameraModel(K, np.zeros(5), cv2.Rodrigues(R)[0], (-R @ eye).reshape(3, 1))


def render_markers(cam: CameraModel, cfg, W=1280, H=720):
    """Synthetic photo of the table with the ArUco markers where the config says."""
    img = np.full((H, W), 190, np.uint8)
    m = cfg["markers"]
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m["dictionary"]))
    for mid, xy in m["positions"].items():
        side = 300
        quiet = np.full((side * 2, side * 2), 255, np.uint8)   # white paper around the marker
        quiet[side // 2: side // 2 + side, side // 2: side // 2 + side] = cv2.aruco.generateImageMarker(d, int(mid), side)
        paper = marker_corners_table(xy, m["size"] * 2)           # paper = 2x the marker
        dst = cam.project(paper).astype(np.float32)
        src = np.float32([[0, 0], [2 * side, 0], [2 * side, 2 * side], [0, 2 * side]])
        warp = cv2.warpPerspective(quiet, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR,
                                   borderValue=0)
        mask = cv2.warpPerspective(np.full_like(quiet, 255), cv2.getPerspectiveTransform(src, dst), (W, H)) > 0
        img[mask] = warp[mask]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_marker_localization_and_ball_ray():
    true_cam = look_at_camera(np.array([0.5, 0.05, 0.7]), [0.15, 0, 0])
    img = render_markers(true_cam, CFG)
    est = CameraModel(true_cam.K, np.zeros(5))
    ok, rms, found = MarkerLocalizer(CFG).locate(img, est)
    assert ok and len(found) == 4 and rms < 1.0
    assert np.linalg.norm(est.position() - true_cam.position()) < 0.01
    # a ball center seen by the true camera is located within 2 mm by the estimated one
    for p in ([0.15, 0.05, 0.025], [0.2, -0.08, 0.025]):
        uv = true_cam.project([p])[0]
        q = est.pixel_to_plane(uv, z=0.025)[0]
        assert np.linalg.norm(q - p) < 0.002


def test_reach_correction_recovers_distortion():
    rng = np.random.default_rng(0)
    desired = rng.uniform([0.1, -0.09], [0.21, 0.09], (16, 2))

    def arm(cmd):  # fake arm: sags and is rotated a bit, plus noise
        c = np.atleast_2d(cmd)
        th = np.radians(2)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return c @ R.T * 0.97 + [-0.008, 0.004] + 0.02 * c ** 2

    measured = arm(desired) + rng.normal(0, 0.0005, desired.shape)
    corr = ReachCorrection.fit(desired, measured)
    test = rng.uniform([0.11, -0.08], [0.2, 0.08], (10, 2))
    landed = np.array([arm(corr.command_for(t))[0] for t in test])
    assert np.linalg.norm(landed - test, axis=1).max() < 0.002
    assert np.linalg.norm(arm(test) - test, axis=1).mean() > 0.005   # it was wrong without


def test_correction_roundtrip(tmp_path):
    c = ReachCorrection.fit(np.array([[0.1, 0], [0.2, 0.05], [0.15, -0.05], [0.18, 0.02]]),
                            np.array([[0.11, 0], [0.21, 0.05], [0.16, -0.05], [0.19, 0.02]]))
    c.save(tmp_path / "c.yaml")
    c2 = ReachCorrection.load(tmp_path / "c.yaml")
    assert np.allclose(c.command_for([0.15, 0]), c2.command_for([0.15, 0]))
    assert np.allclose(ReachCorrection.load(tmp_path / "missing.yaml").command_for([0.1, 0.1]), [0.1, 0.1])


@pytest.fixture(scope="module")
def runtime():
    from arm_ai.runtime import Runtime

    rt = Runtime.create(CFG, headless=True, seed=1)
    yield rt
    rt.close()


def test_sim_camera_sees_balls(runtime):
    rt = runtime
    rt.scatter_balls()
    obs = rt.perception.observe()
    truth = [rt.ball_table_xy(b) for b in rt.balls()]
    assert len(obs.balls) == len(truth)
    for t in truth:
        assert min(np.linalg.norm(np.asarray(obs.balls) - t, axis=1)) < 0.005


def test_sim_picks_and_places_a_ball(runtime):
    rt = runtime
    rt.scatter_balls(positions=[np.array([0.16, 0.0])], n=1)
    sorter = rt.sorter(use_correction=False, log=lambda *_: None)
    assert sorter.run(max_balls=1) == 1
    xy = rt.ball_table_xy(rt.balls()[0])
    assert sorter.on_a_plate(xy)
