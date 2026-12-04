"""Vision calibration math on synthetic images (no camera needed): a known camera renders the
ChArUco board / the table markers, and the tools must recover what was used to render them."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
cv2 = pytest.importorskip("cv2")

from arm_ai.vision.charuco import BoardDetector, BoardSpec, CaptureSet, board_pdf, calibrate  # noqa: E402
from arm_ai.vision.workspace import (MarkerLayout, Workspace, detect_markers, locate, marker_corners,  # noqa: E402
                                     survey)

K = np.array([[1385.0, 0, 961], [0, 1385.0, 537], [0, 0, 1]])
W, H = 1920, 1080


def test_board_pdf_is_valid(tmp_path):
    p = board_pdf(BoardSpec(), tmp_path / "b.pdf", "letter")
    data = p.read_bytes()
    assert data.startswith(b"%PDF-1.4")
    off = int(re.search(rb"startxref\n(\d+)", data).group(1))
    assert data[off:off + 4] == b"xref"
    assert b"/MediaBox [0 0 792.000 612.000]" in data       # letter landscape, exact


def _render_board(spec, rvec, t, blur=0.0, rng=None):
    ppm = 8
    bw, bh = spec.size_mm
    tex = spec.board().generateImage((int(bw * ppm), int(bh * ppm)), marginSize=0)
    tex = cv2.copyMakeBorder(tex, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    S = np.array([[1 / ppm, 0, -40 / ppm], [0, 1 / ppm, -40 / ppm], [0, 0, 1]])
    R = cv2.Rodrigues(np.array(rvec, float))[0]
    img = cv2.warpPerspective(tex, K @ np.c_[R[:, :2], t] @ S, (W, H), flags=cv2.INTER_AREA, borderValue=110)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def test_charuco_calibration_recovers_K():
    spec = BoardSpec()
    det, cs = BoardDetector(spec, K * [[1.03], [1.03], [1]], W), CaptureSet()   # rough K, like iOS gives
    rng = np.random.default_rng(1)
    bw, bh = spec.size_mm
    for _ in range(80):
        if len(cs.views) >= 16:
            break
        rv = rng.uniform(-0.6, 0.6, 3)
        rv[2] = rng.uniform(-0.3, 0.3)
        z = rng.uniform(450, 750)
        t = np.array([rng.uniform(-0.35, 0.35) * z - bw / 2, rng.uniform(-0.2, 0.2) * z - bh / 2, z])
        v = det.detect(_render_board(spec, rv, t, rng=rng))
        if cs.check(v) is None:
            cs.add(v)
    assert len(cs.views) >= 15
    assert cs.ready(15) is None                     # enough tilted views
    cal = calibrate(spec, cs.views)
    assert cal.rms < 0.5
    assert abs(cal.K[0, 0] - 1385) < 8 and abs(cal.K[0, 2] - 961) < 6 and abs(cal.K[1, 2] - 537) < 6


def test_sharpness_rejects_motion_blur():
    spec = BoardSpec()
    det = BoardDetector(spec)
    t = np.array([-110.0, -80, 650])
    sharp = det.detect(_render_board(spec, [0.2, 0.1, 0], t))
    img = _render_board(spec, [0.2, 0.1, 0], t)
    moved = det.detect(cv2.filter2D(img, -1, np.full((1, 7), 1 / 7, np.float32)))   # 7 px horizontal motion
    assert sharp.sharpness > 0.3
    assert moved is None or moved.sharpness < 0.15


def _look(C, tilt_deg):
    """Camera above the table looking down; image up = robot +X."""
    t = np.radians(tilt_deg)
    zc = np.array([np.sin(t), 0, -np.cos(t)])
    yc = np.array([-np.cos(t), 0, -np.sin(t)])
    R = np.vstack([np.cross(yc, zc), yc, zc])
    return Workspace(K, DIST, cv2.Rodrigues(R)[0].ravel(), -R @ C, (W, H))


DIST = np.array([0.08, -0.15, 0, 0, 0.05])
LAYOUT = MarkerLayout("DICT_4X4_50", 20, 60.0, (0.0, -130.0), [21, 22, 23, 24], 50.0)
TRUTH = {21: ((320, 220), 5), 22: ((330, -240), -8), 23: ((40, 260), 90), 24: ((20, -300), 180)}


def _render_table(cam: Workspace):
    ppm, x1, y1 = 4, 600, 450
    tex = np.full((900 * ppm, 850 * ppm), 185, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    items = [(20, LAYOUT.base_center, 0, 60.0)] + [(i, c, yaw, 50.0) for i, (c, yaw) in TRUTH.items()]
    for mid, c, yaw, size in items:
        m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, mid, 400), 60, 60, 60, 60, cv2.BORDER_CONSTANT,
                               value=255)
        P = marker_corners(c, yaw, size)[:, :2]
        dst = np.float32([[(y1 - p[1]) * ppm, (x1 - p[0]) * ppm] for p in P])
        M = cv2.getPerspectiveTransform(np.float32([[60, 60], [460, 60], [460, 460], [60, 460]]), dst)
        warped = cv2.warpPerspective(m, M, tex.shape[::-1], flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(m, 255), M, tex.shape[::-1]) > 0
        tex[mask] = warped[mask]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    P = cam.pixel_to_robot(np.c_[uu.ravel(), vv.ravel()]).reshape(H, W, 3)
    return cv2.remap(tex, ((y1 - P[..., 1]) * ppm).astype(np.float32), ((x1 - P[..., 0]) * ppm).astype(np.float32),
                     cv2.INTER_LINEAR, borderValue=90)


@pytest.fixture(scope="module")
def surveyed():
    truth_cam = _look(np.array([180.0, 10, 700]), 4)
    frame = _render_table(truth_cam)
    rng = np.random.default_rng(0)
    det = LAYOUT.detector()
    frames = [detect_markers(np.clip(frame + rng.normal(0, 5, frame.shape), 0, 255).astype(np.uint8), det)
              for _ in range(4)]
    return survey(frames, K, DIST, (W, H), LAYOUT), truth_cam


def test_survey_finds_markers_and_camera(surveyed):
    ws, _ = surveyed
    assert ws.rms_px < 0.5
    assert np.linalg.norm(ws.camera_position() - [180, 10, 700]) < 5
    for mid, (c, yaw) in TRUTH.items():
        m = ws.markers[mid]
        assert np.linalg.norm(np.array(m["center_mm"]) - c) < 1.5
        assert abs((m["yaw_deg"] - yaw + 180) % 360 - 180) < 0.5


def test_pixel_to_robot_height_correction(surveyed):
    ws, truth = surveyed
    uv = truth.robot_to_pixel([[250, -50, 40]])[0]
    p = ws.pixel_to_robot(uv[0], uv[1], h_obj=40)
    assert np.linalg.norm(p - [250, -50, 40]) < 1.5
    flat = ws.pixel_to_robot(uv[0], uv[1], h_obj=0)
    assert np.linalg.norm(flat[:2] - [250, -50]) > 4          # without correction it is off
    assert np.allclose(ws.homography_to_table([uv])[0], flat[:2], atol=0.05)


def test_locate_detects_a_bumped_camera(surveyed):
    ws, _ = surveyed
    ws = Workspace(ws.K, ws.dist, ws.rvec.copy(), ws.tvec.copy(), ws.image_size, dict(ws.markers))
    bumped = _look(np.array([190.0, 0, 690]), 6)
    info = locate(detect_markers(_render_table(bumped), LAYOUT.detector()), ws, LAYOUT, min_markers=2)
    assert info["moved_mm"] > 10
    assert np.linalg.norm(ws.camera_position() - [190, 0, 690]) < 5


def test_flat_views_alone_are_not_enough():
    """23 flat views + 2 tilted (what happened on the real camera) must not be 'ready'."""
    spec = BoardSpec()
    det, cs = BoardDetector(spec, K, W), CaptureSet()
    rng = np.random.default_rng(3)
    bw, bh = spec.size_mm
    reasons = []
    for _ in range(40):
        z = rng.uniform(600, 750)
        t = np.array([rng.uniform(-0.35, 0.35) * z - bw / 2, rng.uniform(-0.2, 0.2) * z - bh / 2, z])
        v = det.detect(_render_board(spec, [0.03, -0.02, rng.uniform(-0.3, 0.3)], t, rng=rng))
        why = cs.check(v)
        reasons.append(why)
        if why is None:
            cs.add(v)
    assert cs.n_tilted() == 0
    assert cs.ready(15) is not None
    assert any(r and "INCLÍNALO" in r for r in reasons)     # it tells you to tilt



def test_plates_workspace_calibration():
    """One 140 mm plate at 6 spots + clicks on the square base's top corners → < 2 mm on the table."""
    from arm_ai.vision.plates import detect_plate, fit_rim_plane, robot_frame

    dist = np.array([0.098, -0.183, 0.001, 0.001, 0.081])
    t = np.radians(3.5)
    zc = np.array([np.sin(t), 0.03, -np.cos(t)])
    zc /= np.linalg.norm(zc)
    yc = np.array([-1.0, 0, 0]) - zc[0] * zc
    yc /= np.linalg.norm(yc)
    Rt = np.vstack([np.cross(yc, zc), yc, zc])
    truth = Workspace(K, dist, cv2.Rodrigues(Rt)[0].ravel(), -Rt @ np.array([300.0, 5, 720]), (W, H))
    HP, HB, R, BS = 20.0, 30.0, 70.0, 100.0
    rng = np.random.default_rng(0)
    a = np.linspace(0, 2 * np.pi, 240)

    def render(cx, cy):
        S = 4
        img = np.zeros((H * S, W * S, 3), np.uint8)
        img[:] = (40, 120, 190)

        def fill(P, color):
            cv2.fillPoly(img, [(truth.robot_to_pixel(P) * S).astype(np.int32)], color, cv2.LINE_AA)
        fill(np.c_[cx + R * np.cos(a) + 12, cy + R * np.sin(a) - 10, 0 * a], (25, 70, 110))       # shadow
        fill(np.c_[cx + R * np.cos(a), cy + R * np.sin(a), 0 * a + HP], (215, 220, 228))        # rim
        fill(np.c_[cx + 0.8 * R * np.cos(a), cy + 0.8 * R * np.sin(a), 0 * a + HP - 12], (200, 205, 214))
        b = BS / 2
        fill(np.array([[b, b, HB], [b, -b, HB], [-b, -b, HB], [-b, b, HB]]), (225, 228, 230))   # base
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    spots = [(200, 0), (420, -280), (420, 250), (250, -300), (260, 300), (440, 0)]
    views = [detect_plate(render(*s)) for s in spots]
    assert all(v is not None for v in views)
    plane = fit_rim_plane(K, dist, views, R)
    assert plane.rms_mm < 0.3
    b = BS / 2
    tl, tr = truth.robot_to_pixel([[b, b, 0], [b, -b, 0]]) + rng.normal(0, 0.5, (2, 2))   # touch the table
    ws, info = robot_frame(K, dist, plane, HP, tl, tr, BS, (W, H))
    assert abs(info["base_edge_mm"] - BS) < 1.5
    pts = np.c_[rng.uniform(150, 600, 200), rng.uniform(-320, 320, 200), np.zeros(200)]
    err = np.linalg.norm(ws.pixel_to_robot(truth.robot_to_pixel(pts))[:, :2] - pts[:, :2], axis=1)
    assert err.mean() < 1.5 and err.max() < 3.0
