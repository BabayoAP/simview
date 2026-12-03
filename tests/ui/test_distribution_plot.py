"""ML-07: the Distribution plot shows an attached model's policy at the timeline cursor."""

import numpy as np
import pyqtgraph as pg
import pytest

from simview.ipc.record import RowLayout
from simview.ipc.shm import Layout
from simview.ui.plots.panel import PlotPanel, distribution_groups, distribution_signals
from simview.ui.timeline.history import History

SIGNALS = (
    "pi.p_left",
    "pi.p_stay",
    "pi.p_right",
    "act.mu_thrust",
    "act.sigma_thrust",
    "drone.x",
)


def make_history(n=50):
    lay = RowLayout(SIGNALS, ("",) * len(SIGNALS), Layout.build(["drone"], [3], ["drone"], 0))
    h = History(lay, 0.01)
    k = np.arange(n)
    left = np.linspace(0.1, 0.8, n)
    cols = [k, left, np.full(n, 0.1), 0.9 - left, np.linspace(-1, 1, n), np.full(n, 0.5), k * 0.0]
    cols += [np.zeros(n)] * 3  # marker
    h.append(np.column_stack(cols))
    return h


@pytest.fixture
def panel(qapp):
    p = PlotPanel(lambda: None)
    p.resize(800, 400)
    p.set_history(make_history())
    p.show()
    yield p
    p.close()


def test_groups_and_dropping_one_signal_brings_the_model():
    groups = distribution_groups(list(SIGNALS))
    assert [lab for lab, _ in groups["pi"]["p"]] == ["left", "stay", "right"]
    assert groups["act"]["mu"] == [("thrust", "act.mu_thrust")]
    assert "drone" not in groups
    assert distribution_signals(["pi.p_stay"], list(SIGNALS)) == [
        "pi.p_left",
        "pi.p_stay",
        "pi.p_right",
    ]
    assert distribution_signals(["pi"], list(SIGNALS))[0] == "pi.p_left"  # a group header
    assert distribution_signals(["drone.x"], list(SIGNALS)) == []


def test_bars_follow_the_cursor(panel, qapp):
    view = panel.add_plot("distribution", ["pi.p_left"])
    assert view.names == ["pi.p_left", "pi.p_stay", "pi.p_right"]
    bars = [i for i in view.dist_items if isinstance(i, pg.BarGraphItem)]
    assert len(bars) == 1
    h = panel.history
    panel.set_cursor(0)
    heights = np.asarray(bars[0].opts["height"])
    assert np.allclose(heights, [0.1, 0.1, 0.8])
    panel.set_cursor(h.n - 1)
    heights = np.asarray(bars[0].opts["height"])
    assert np.allclose(heights, [0.8, 0.1, 0.1])
    assert view.plot.getAxis("left").labelText == "Probability"
    assert view.dist_items[0] is bars[0]  # reused, not rebuilt, as the cursor moves


def test_gaussian_density_peaks_at_the_mean(panel, qapp):
    view = panel.add_plot("distribution", ["act.mu_thrust"])
    assert set(view.names) == {"act.mu_thrust", "act.sigma_thrust"}
    panel.set_cursor(panel.history.n - 1)  # mu = 1, sigma = 0.5
    (curve,) = view.dist_items
    x, y = curve.getData()
    assert abs(x[int(np.argmax(y))] - 1.0) < 0.05
    assert np.isclose(y.max(), 1 / (0.5 * np.sqrt(2 * np.pi)), rtol=1e-2)
    assert view.plot.getAxis("left").labelText == "Density"


def test_live_without_cursor_shows_the_newest_row(panel, qapp):
    view = panel.add_plot("distribution", ["pi.p_right"])
    panel.set_cursor(None)
    view.refresh()
    heights = np.asarray(view.dist_items[0].opts["height"])
    assert np.allclose(heights, [0.8, 0.1, 0.1])


def test_add_button_exists(panel):
    assert "distribution" in panel.add_buttons
    assert panel.add_buttons["distribution"].toolTip() == "Add a policy distribution"
