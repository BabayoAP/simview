"""IR-05: cursor measurements agree with DA-05's step_info and with plain NumPy."""

import numpy as np
import pytest

from simview.analysis.measure import snap, window_stats
from simview.analysis.step import step_info
from simview.investigate.annotations import Annotation, DataTip, RunNotes, load_notes, save_notes


def step_response(dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, 5 + dt / 2, dt)
    wn, z = 3.0, 0.5
    wd = wn * np.sqrt(1 - z * z)
    y = 1 - np.exp(-z * wn * t) * (np.cos(wd * t) + z / np.sqrt(1 - z * z) * np.sin(wd * t))
    return t, y


def test_cursors_read_rise_time_within_one_sample_of_step_info() -> None:
    t, y = step_response()
    info = step_info(y, t)
    # what a user does: drag one cursor to where the trace crosses 10 %, the other to 90 %
    c0 = snap(t, t[np.nonzero(y >= 0.1)[0][0]])
    c1 = snap(t, t[np.nonzero(y >= 0.9)[0][0]])
    m = window_stats(t, y, c1, c0)  # either order
    assert abs(m["dt"] - info["rise_time"]) <= t[1] - t[0]


def test_window_stats_match_numpy_and_ignore_nan() -> None:
    t = np.linspace(0, 1, 101)
    y = np.sin(2 * np.pi * t)
    y[50] = np.nan
    m = window_stats(t, y, 0.2, 0.6)
    w = y[20:61]
    w = w[np.isfinite(w)]
    assert m["min"] == pytest.approx(w.min())
    assert m["max"] == pytest.approx(w.max())
    assert m["mean"] == pytest.approx(w.mean())
    assert m["rms"] == pytest.approx(np.sqrt(np.mean(w**2)))
    assert m["dy"] == pytest.approx(y[60] - y[20])
    assert m["dt"] == pytest.approx(0.4)
    assert np.isnan(window_stats(t[:0], y[:0], 0, 1)["mean"])


def test_snap_picks_the_nearest_sample() -> None:
    t = np.array([0.0, 0.1, 0.2])
    assert snap(t, 0.14) == 0.1
    assert snap(t, 0.16) == 0.2
    assert snap(t, -5) == 0.0
    assert snap(t, 5) == 0.2


def test_notes_round_trip_beside_the_run(tmp_path) -> None:
    run = tmp_path / "run-1.parquet"
    notes = RunNotes([Annotation(1.5, "GPS lost here", 0.2, "d0.z")], [DataTip(2.0, "d0.z")])
    path = save_notes(run, notes)
    assert path is not None and path.name == "run-1.notes.json"
    back = load_notes(run)
    assert back.annotations[0].text == "GPS lost here" and back.tips[0].signal == "d0.z"
    save_notes(run, RunNotes())
    assert not path.exists() and not load_notes(run)
