"""Minimal PDF writer (no dependencies): one page, grayscale images placed at an EXACT
physical size in millimeters, lines and text. Used for the printable calibration board and
markers, which must come out at real size (print at 100 %, "Actual size").
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

PT_PER_MM = 72 / 25.4
PAPERS_MM = {            # landscape (width, height)
    "letter": (279.4, 215.9),
    "a4": (297.0, 210.0),
    "tabloid": (431.8, 279.4),
    "a3": (420.0, 297.0),
}


def _esc(text: str) -> bytes:
    raw = text.encode("cp1252", errors="replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


class PdfPage:
    """Coordinates in mm from the TOP-LEFT corner of the page (like an image)."""

    def __init__(self, width_mm: float, height_mm: float):
        self.w, self.h = width_mm, height_mm
        self.images: list[tuple[np.ndarray, float, float, float, float]] = []
        self.ops: list[bytes] = []

    def _x(self, x):
        return x * PT_PER_MM

    def _y(self, y):
        return (self.h - y) * PT_PER_MM

    def image(self, gray: np.ndarray, x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> None:
        """8-bit grayscale image with its top-left corner at (x, y), exactly w × h mm."""
        self.images.append((np.ascontiguousarray(gray, np.uint8), x_mm, y_mm, w_mm, h_mm))

    def line(self, x0, y0, x1, y1, width_mm: float = 0.3) -> None:
        self.ops.append(f"{width_mm * PT_PER_MM:.3f} w {self._x(x0):.3f} {self._y(y0):.3f} m "
                        f"{self._x(x1):.3f} {self._y(y1):.3f} l S".encode())

    def rect(self, x, y, w, h, width_mm: float = 0.3) -> None:
        self.ops.append(f"{width_mm * PT_PER_MM:.3f} w {self._x(x):.3f} {self._y(y + h):.3f} "
                        f"{w * PT_PER_MM:.3f} {h * PT_PER_MM:.3f} re S".encode())

    def text(self, x_mm: float, y_mm: float, text: str, size_pt: float = 9) -> None:
        """Text baseline at (x, y)."""
        self.ops.append(b"BT /F1 %.1f Tf %.3f %.3f Td (" % (size_pt, self._x(x_mm), self._y(y_mm))
                        + _esc(text) + b") Tj ET")

    def ruler(self, x_mm: float, y_mm: float, length_mm: float = 100) -> None:
        """A length_mm line with ticks every 10 mm: measure it to check the print scale."""
        self.line(x_mm, y_mm, x_mm + length_mm, y_mm, 0.25)
        for k in range(int(length_mm // 10) + 1):
            t = 3 if k % 5 == 0 else 1.5
            self.line(x_mm + 10 * k, y_mm - t, x_mm + 10 * k, y_mm, 0.25)
        self.text(x_mm, y_mm + 4, f"{length_mm:.0f} mm: mide esta regla. Si no mide {length_mm:.0f} mm, "
                                  "imprime al 100 % / Tamaño real", 7)

    def save(self, path: str | Path) -> None:
        objs: list[bytes] = []
        xobj_names = []
        for i, (img, *_rest) in enumerate(self.images):
            h, w = img.shape
            data = zlib.compress(img.tobytes(), 9)
            objs.append(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                        b"/BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length %d >>\nstream\n"
                        % (w, h, len(data)) + data + b"\nendstream")
            xobj_names.append(f"/Im{i}")
        content = b""
        for i, (_img, x, y, w, h) in enumerate(self.images):
            content += (f"q {w * PT_PER_MM:.4f} 0 0 {h * PT_PER_MM:.4f} {self._x(x):.4f} {self._y(y + h):.4f} cm "
                        f"/Im{i} Do Q\n").encode()
        content += b"0 0 0 RG 0 0 0 rg\n" + b"\n".join(self.ops) + b"\n"
        n_img = len(self.images)
        # object numbers: 1 catalog, 2 pages, 3 page, 4 content, 5 font, 6.. images
        xobjects = " ".join(f"/Im{i} {6 + i} 0 R" for i in range(n_img))
        body = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w * PT_PER_MM:.3f} {self.h * PT_PER_MM:.3f}] "
             f"/Resources << /Font << /F1 5 0 R >> /XObject << {xobjects} >> >> /Contents 4 0 R >>").encode(),
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"endstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        ] + objs
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for k, obj in enumerate(body, start=1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % k + obj + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(body) + 1)
        for off in offsets:
            out += b"%010d 00000 n \n" % off
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(body) + 1, xref)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(bytes(out))
