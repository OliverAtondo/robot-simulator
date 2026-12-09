"""Lock a USB webcam's focus / exposure / white balance on macOS (UVC controls through IOKit).

OpenCV cannot turn off a webcam's autofocus on macOS. tools/uvc_ctl (a ~100-line C program,
built here with clang, no libraries) sends the standard UVC requests directly. Why lock: a
refocus moves the lens and changes the focal length, so the lens calibration stops being
valid; auto exposure / white balance change the colors the detectors rely on.

Unit ids are the Logitech C920's (camera terminal 1, processing unit 3), the usual layout.
The camera forgets the settings when unplugged: `scripts/webcam_lock.py restore` puts back the
saved ones (config/webcam_lock.yaml), so the calibration made with them stays valid.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from arm_ai.paths import ROOT

TOOL = ROOT / "tools" / "uvc_ctl"
SAVED = ROOT / "config" / "webcam_lock.yaml"
# name: (unit, selector, length)
CONTROLS = {
    "focus_auto": (1, 0x08, 1),      # 1 = autofocus on
    "focus": (1, 0x06, 2),           # C920: 0 (far) .. 250 (near), steps of 5
    "ae_mode": (1, 0x02, 1),         # 1 = manual, 8 = aperture priority (auto)
    "exposure": (1, 0x04, 4),        # units of 100 µs
    "wb_auto": (3, 0x0B, 1),
    "wb_temp": (3, 0x0A, 2),         # kelvin
    "gain": (3, 0x04, 2),
}


def build_tool() -> Path:
    if not TOOL.exists() or TOOL.stat().st_mtime < (ROOT / "tools" / "uvc_ctl.c").stat().st_mtime:
        subprocess.run(["clang", "-O2", "-framework", "IOKit", "-framework", "CoreFoundation",
                        str(ROOT / "tools" / "uvc_ctl.c"), "-o", str(TOOL)], check=True, capture_output=True)
    return TOOL


class UVCCamera:
    def __init__(self, vendor: int = 1133, product: int = 2194):
        self.vendor, self.product = vendor, product
        build_tool()

    def _run(self, *args) -> str:
        r = subprocess.run([str(TOOL), str(self.vendor), str(self.product), *map(str, args)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or "uvc_ctl failed")
        return r.stdout.strip()

    def get(self, name: str, request: str = "GET_CUR") -> int:
        unit, sel, n = CONTROLS[name]
        return int(self._run("get", unit, sel, n, request))

    def set(self, name: str, value: int) -> None:
        unit, sel, n = CONTROLS[name]
        self._run("set", unit, sel, n, int(value))

    def status(self) -> dict:
        s = {k: self.get(k) for k in ("focus_auto", "focus", "ae_mode", "exposure", "wb_auto", "wb_temp")}
        s["lock"] = ("locked" if not s["focus_auto"] and s["ae_mode"] == 1 and not s["wb_auto"]
                     else "unlocked" if s["focus_auto"] and s["ae_mode"] != 1 and s["wb_auto"] else "partial")
        return s

    def lock(self, focus: int | None = None, save: bool = True) -> dict:
        """Freeze focus / exposure / white balance at their CURRENT values (focus: override)."""
        cur = {k: self.get(k) for k in ("focus", "exposure", "wb_temp")}
        if focus is not None:
            cur["focus"] = int(focus)
        self.set("focus_auto", 0)
        time.sleep(0.1)
        self.set("focus", cur["focus"])
        self.set("ae_mode", 1)
        self.set("exposure", cur["exposure"])
        self.set("wb_auto", 0)
        self.set("wb_temp", cur["wb_temp"])
        if save:
            self.save(cur)
        return self.status()

    def relock_exposure(self, settle_s: float = 3.0) -> dict:
        """The room light changed: let exposure / white balance adapt, then lock them again.
        Focus is NOT touched (the lens calibration stays valid)."""
        import yaml

        self.set("ae_mode", 8)
        self.set("wb_auto", 1)
        time.sleep(settle_s)
        cur = {"exposure": self.get("exposure"), "wb_temp": self.get("wb_temp")}
        # LED room lights flicker at 120 Hz (60 Hz mains): an exposure shorter than one period
        # (8.3 ms) catches a different brightness on every photo, with stripes. Whole periods only.
        cur["exposure"] = int(max(83, round(cur["exposure"] / 83.3) * 83.3))
        self.set("ae_mode", 1)
        self.set("exposure", cur["exposure"])
        self.set("wb_auto", 0)
        self.set("wb_temp", cur["wb_temp"])
        saved = yaml.safe_load(SAVED.read_text()) if SAVED.exists() else {}
        focus = saved.get("focus", self.get("focus"))
        # the C920 drops its manual focus when the exposure mode changes: put the saved one back
        self.set("focus_auto", 0)
        time.sleep(0.1)
        self.set("focus", focus)
        self.save({"focus": focus, **cur})
        return self.status()

    def unlock(self) -> dict:
        self.set("focus_auto", 1)
        self.set("ae_mode", 8)
        self.set("wb_auto", 1)
        return self.status()

    def save(self, values: dict) -> None:
        import yaml

        SAVED.write_text("# Locked webcam settings (scripts/webcam_lock.py). The lens calibration is only\n"
                         "# valid with this focus: `webcam_lock.py restore` after re-plugging the camera.\n"
                         + yaml.safe_dump({"vendor": self.vendor, "product": self.product, **values,
                                           "date": time.strftime("%Y-%m-%d %H:%M:%S")}, sort_keys=False))

    def restore(self) -> dict:
        import yaml

        v = yaml.safe_load(SAVED.read_text())
        self.set("focus_auto", 0)
        time.sleep(0.1)
        self.set("focus", v["focus"])
        self.set("ae_mode", 1)
        self.set("exposure", v["exposure"])
        self.set("wb_auto", 0)
        self.set("wb_temp", v["wb_temp"])
        return self.status()


def require_logitech(vendor: int = 1133, product: int = 2194) -> None:
    """Stop if the calibrated USB camera is not plugged in: with it missing, camera index 0 is the
    laptop's own camera, and its photos must never be used to calibrate or to move the arm."""
    import sys

    try:
        UVCCamera(vendor, product).status()
    except Exception:
        sys.exit("the Logitech C920 is not connected (index 0 would be the laptop camera): plug it in and retry")
