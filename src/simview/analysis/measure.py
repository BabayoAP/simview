"""Plot measurements (IR-05): statistics of a signal between two time cursors."""

from __future__ import annotations

from typing import Any

import numpy as np


def snap(t: Any, x: float) -> float:
    """The sample time in `t` nearest to `x` (cursors sit on samples, not between them)."""
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return float(x)
    i = int(np.clip(np.searchsorted(t, x), 1, t.size - 1)) if t.size > 1 else 0
    if t.size > 1 and abs(t[i - 1] - x) <= abs(t[i] - x):
        i -= 1
    return float(t[i])


def window_stats(t: Any, y: Any, t0: float, t1: float) -> dict[str, float]:
    """Between cursors `t0` and `t1` (either order, both inclusive): the values at each
    cursor, `dt`, `dy`, and min / max / mean / RMS of the finite samples in the window.
    Values are NaN when the window holds no finite sample."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    a, b = sorted((float(t0), float(t1)))
    nan = float("nan")
    out = {"t0": a, "t1": b, "dt": b - a, "y0": nan, "y1": nan, "dy": nan}
    out.update(min=nan, max=nan, mean=nan, rms=nan, n=0.0)
    if t.size == 0:
        return out
    i0 = int(np.clip(np.searchsorted(t, a - 1e-12), 0, t.size - 1))
    i1 = int(np.clip(np.searchsorted(t, b + 1e-12, side="right") - 1, 0, t.size - 1))
    out["y0"], out["y1"] = float(y[i0]), float(y[i1])
    out["dy"] = out["y1"] - out["y0"]
    w = y[i0 : i1 + 1]
    w = w[np.isfinite(w)]
    if w.size:
        out.update(
            min=float(w.min()),
            max=float(w.max()),
            mean=float(w.mean()),
            rms=float(np.sqrt(np.mean(w * w))),
            n=float(w.size),
        )
    return out
