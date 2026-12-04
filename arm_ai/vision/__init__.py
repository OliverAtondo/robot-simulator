"""Vision: camera (iPhone via Continuity Camera), table localization with ArUco markers,
and ball/plate detection (classic or YOLO)."""

from pathlib import Path

from arm_ai.paths import ROOT

PICK_PLACE_CONFIG = ROOT / "config" / "pick_place.yaml"
VISION_CONFIG = ROOT / "config" / "vision.yaml"


def load_vision_config(path: str | Path | None = None) -> dict:
    """config/vision.yaml with camera_file / workspace_file resolved to absolute paths."""
    import yaml

    cfg = yaml.safe_load(Path(path or VISION_CONFIG).read_text(encoding="utf-8"))
    for k in ("camera_file", "workspace_file"):
        cfg[k] = str(ROOT / cfg[k]) if not Path(cfg[k]).is_absolute() else cfg[k]
    return cfg


def fit_for_screen(img, max_w: int = 1400):
    """(resized image, scale) so big frames fit on a laptop screen."""
    import cv2

    s = min(1.0, max_w / img.shape[1])
    return (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img), s


def load_task_config(path: str | Path | None = None) -> dict:
    import yaml

    return yaml.safe_load(Path(path or PICK_PLACE_CONFIG).read_text(encoding="utf-8"))


def open_camera(index: int, width: int = 1920, height: int = 1080):
    """Open a camera with OpenCV. On macOS the iPhone appears as a regular camera
    (Continuity Camera: same Apple ID, Wi-Fi + Bluetooth on, iPhone locked and still)."""
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION) if hasattr(cv2, "CAP_AVFOUNDATION") \
        else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. List them with: python scripts/vision_tool.py list")
    return cap


def read_frame(cap, flush: int = 3):
    """Latest frame (drops a few buffered ones so the image is not stale)."""
    for _ in range(flush):
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera frame could not be read")
    return frame
