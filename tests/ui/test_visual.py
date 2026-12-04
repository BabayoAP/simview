"""Screenshot regression: themed screens compared with stored reference images.

Pixels depend on the OS's font rasteriser and Qt build, so references are kept per
platform (tests/ui/visual_refs/<sys.platform>/) and the tests run only when asked:

    SIMVIEW_VISUAL=1 pytest -m visual                 # compare
    SIMVIEW_VISUAL=1 SIMVIEW_VISUAL_UPDATE=1 pytest -m visual   # (re)write the references

A missing reference is written and the test skips, so a new platform starts itself.
On a mismatch the actual image and a diff are saved next to the failure message; look
at them before updating a reference, since a test cannot tell a fix from a regression.
Screens with the 3D view (native OpenGL) are left to the `gl` screenshot checks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QApplication, QWidget

from simview.ui import theme
from simview.ui.main_window import MainWindow
from simview.ui.start_screen import StartScreen

pytestmark = [
    pytest.mark.visual,
    pytest.mark.skipif(
        os.environ.get("SIMVIEW_VISUAL") != "1", reason="screenshot tests: set SIMVIEW_VISUAL=1"
    ),
]

REFS = Path(__file__).parent / "visual_refs" / sys.platform
SIZE = (1280, 800)
CHANNEL_TOLERANCE = 24  # per-channel difference a pixel may have (antialiasing noise)
MAX_CHANGED = 0.002  # fraction of pixels allowed past the tolerance (0.2%)


def _pixels(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = image.constBits()
    data = np.frombuffer(ptr, np.uint8, count=image.sizeInBytes())
    return data.reshape(image.height(), image.bytesPerLine() // 4, 4)[:, : image.width()].copy()


def _save(pixels: np.ndarray, path: Path) -> None:
    h, w, _ = pixels.shape
    data = np.ascontiguousarray(pixels)
    QImage(data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).save(str(path))


def check_screenshot(widget: QWidget, name: str, out_dir: Path) -> None:
    widget.resize(*SIZE)
    widget.show()
    for _ in range(3):
        QApplication.processEvents()
    actual = _pixels(widget.grab().toImage())
    ref_path = REFS / f"{name}.png"
    if os.environ.get("SIMVIEW_VISUAL_UPDATE") == "1" or not ref_path.exists():
        REFS.mkdir(parents=True, exist_ok=True)
        _save(actual, ref_path)
        pytest.skip(f"reference written: {ref_path}")
    expected = _pixels(QImage(str(ref_path)))
    if expected.shape != actual.shape:
        _save(actual, out_dir / f"{name}.actual.png")
        pytest.fail(f"{name}: size {actual.shape[:2]} != reference {expected.shape[:2]}")
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max(axis=2)
    changed = delta > CHANNEL_TOLERANCE
    fraction = float(changed.mean())
    if fraction > MAX_CHANGED:
        diff = actual.copy()
        diff[changed] = (255, 0, 255, 255)
        _save(actual, out_dir / f"{name}.actual.png")
        _save(diff, out_dir / f"{name}.diff.png")
        pytest.fail(
            f"{name}: {fraction:.2%} of pixels changed (limit {MAX_CHANGED:.2%}); "
            f"actual and diff (changes in magenta) saved in {out_dir}"
        )


@pytest.fixture(params=["dark", "light"])
def themed(request, qapp):
    theme.apply_theme(qapp, request.param)
    yield request.param
    theme.apply_theme(qapp, "dark")  # the session's app is shared; leave it as created


def test_start_screen_matches_its_reference(themed, settings, tmp_path):
    s = StartScreen(settings)
    try:
        check_screenshot(s, f"start_screen_{themed}", tmp_path)
    finally:
        s.close()


def test_empty_main_window_matches_its_reference(themed, settings, tmp_path):
    w = MainWindow(settings)
    try:
        check_screenshot(w, f"main_window_empty_{themed}", tmp_path)
    finally:
        w.close()
