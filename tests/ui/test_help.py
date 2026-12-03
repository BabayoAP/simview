"""IR-09: F1 help for every panel and block, tooltips with shortcuts, the guided first run."""

import re
import time

import pytest
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QToolBar

from simview.blocks.library import BLOCKS
from simview.ui.help import CENTRAL_TOPICS, has_page, page_markdown, topic_for
from simview.ui.main_window import DOCKS, MainWindow
from simview.ui.tour import SETTING, STEPS

NATIVE = QKeySequence.SequenceFormat.NativeText


@pytest.fixture
def window(qapp, settings):
    w = MainWindow(settings)
    w.show()
    yield w
    w.close_scene()
    w.close()


def test_every_panel_has_a_page_that_f1_reaches(qapp, window):
    for name, _title, _ in DOCKS:
        dock = window.docks[name]
        dock.show()
        inner = dock.widget()
        assert topic_for(window, inner) == name, name  # walked up from inside the panel
        assert has_page(name)
        md = page_markdown(name)
        assert md.startswith("# ") and len(md) > 120, name
    for topic in CENTRAL_TOPICS:
        assert has_page(topic)
    assert topic_for(window, window.central) == "viewport"
    # the real key: focus inside the Plots dock, press F1
    window.docks["runs"].widget().setFocus()
    qapp.processEvents()
    help_ = window.show_help()
    window.actions_.get("help.context").trigger()
    assert window.actions_.get("help.context").shortcut().toString() == "F1"
    assert help_.topic in {n for n, _, _ in DOCKS} | {"index"}


def test_every_block_type_has_a_page_from_its_selection(qapp, window):
    editor = window.block_editor
    window.show_central(1)
    for type_name in BLOCKS:
        if type_name in ("Inport", "Outport"):
            continue  # only inside subsystems; their pages are still checked below
        editor.new()
        bid = editor.add_block(type_name, (0, 0))
        editor.view.select([bid])
        assert topic_for(window, editor) == f"blocks/{type_name}"
    for type_name, cls in BLOCKS.items():
        md = page_markdown(f"blocks/{type_name}")
        assert cls.doc in md and "Parameter" in md or not cls.defaults
    editor.new()
    assert topic_for(window, editor) == "diagram"


def test_every_link_in_help_goes_to_a_page(qapp, window):
    topics = ["index", "blocks", "shortcuts", *CENTRAL_TOPICS, *(n for n, _, _ in DOCKS)]
    topics += [f"blocks/{b}" for b in BLOCKS]
    for t in topics:
        for link in re.findall(r"\]\(([^)]+)\)", page_markdown(t)):
            assert has_page(link), (t, link)
    h = window.show_help("index")
    from qtpy.QtCore import QUrl

    h._link(QUrl("plots"))
    assert h.topic == "plots" and "Measure" in h.browser.toPlainText()
    h.go_back()
    assert h.topic == "index"


def test_every_toolbar_action_has_a_tooltip_with_its_shortcut(qapp, window):
    (tb,) = window.findChildren(QToolBar)
    for action in tb.actions():
        if action.isSeparator() or not action.text():
            continue
        tip = action.toolTip()
        assert tip, action.text()
        key = action.shortcut().toString(NATIVE)
        assert not key or key in tip
    assert window.actions_.get("sim.run").toolTip() == "Run (Space)"
    for action in window.actions_.all():  # and the palette's actions
        key = action.shortcut().toString(NATIVE)
        assert action.toolTip() and (not key or key in action.toolTip()), action.text()
    for widget in tb.findChildren(type(window.page_buttons[0])):
        if widget.isVisible() and (widget.text() or not widget.icon().isNull()):
            assert widget.toolTip(), widget.text()


def pump(qapp, until, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if until():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_guided_first_run_completes_on_the_uc2_template(qapp, window):
    from simview.investigate.runs import Catalog
    from simview.templates import scene_path

    tour = window.start_tour()
    assert tour.isVisible() and tour.step.key == "template"
    window.load_scene(scene_path("drone_delivery"))  # 1. open the template
    pump(qapp, lambda: tour.index >= 1)
    assert tour.step.key == "run" and "2 of 5" in tour.counter.text()
    window.run()  # 2. run
    pump(qapp, lambda: tour.index >= 2)
    window.pause()
    window.plots.plot_signals(["d0.z"])  # 3. plot (what a double-click in Signals does)
    pump(qapp, lambda: tour.index >= 3)
    window.robustness.set_user_data(  # 4. a fault, then Apply
        {"faults": [{"kind": "gps_outage", "target": "d1.gps", "start": 0.5, "duration": 1.0}]}
    )
    window.robustness.apply()
    pump(qapp, lambda: tour.index >= 4)
    first = Catalog(window.runs_folder()).runs()[0]  # Apply saved the first run
    pump(qapp, lambda: window.client is not None and window.client.description is not None)
    window.run()
    pump(qapp, lambda: window.history is not None and window.history.n > 10)
    window.pause()
    window.overlay_runs([first])  # 5. compare: the earlier run, dashed
    pump(qapp, lambda: tour.step is None)
    assert tour.title.text() == "You're set"
    tour.skip.click()  # "Close"
    assert window.settings.value(SETTING, False, type=bool)
    assert len(STEPS) == 6  # the variation step is skipped where faults apply


def _entity_names(window):
    return [e["name"] for e in window.robustness.info.get("targets", {}).get("entities", [])]


def test_tour_only_asks_for_what_the_open_template_can_do(qapp, window):
    from simview.templates import scene_path
    from simview.ui import tour as tour_mod

    keys = {}
    for name in ("drone_delivery", "ur5_ik"):
        before = _entity_names(window)
        window.load_scene(scene_path(name))
        pump(qapp, lambda: _entity_names(window) not in ([], before))  # noqa: B023
        tour = tour_mod.TourCard(window)
        tour.index = 3  # past template, run, plot
        step = tour.step
        keys[name] = step.key
        text = step.text_for(window)
        assert step.key == "fault"
        kind, target = tour_mod._suggest_fault(window)
        assert target in text and "Add Fault" in text
        keys[name + ".kind"] = kind
        tour.deleteLater()
    assert keys["drone_delivery.kind"] == "gps_outage"  # it has a GPS
    assert keys["ur5_ik.kind"] != "gps_outage"  # a robot arm has none: never asked for one


def test_tour_can_be_skipped_and_is_not_shown_again(qapp, settings):
    from simview.ui.app import Controller

    w = MainWindow(settings)
    tour = w.start_tour()
    tour.skip.click()
    assert not tour.isVisible() and settings.value(SETTING, False, type=bool)
    w.close()
    c = Controller(settings)
    window = c.open_window("x", "x")
    assert window.tour is None  # open_template starts it only while the setting is unset
    window.close()
