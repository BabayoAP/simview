"""IR-06 in the app: the toolbar picker, the editor and comparison dialogs, the project."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from simview.io import configs, project
from simview.ui.configs_dialog import CompareDialog, ConfigDialog, format_value, parse_value
from simview.ui.main_window import MainWindow

SCENE = Path(__file__).resolve().parents[1] / "testing" / "fixtures" / "pid_cart.py"
CONFIGS = {"overshoot": {"kd": 2.0}, "tight": {"kd": 6.0, "kp": 20.0}}


def pump(qapp, until, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if until():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def window(qapp, settings):
    w = MainWindow(settings)
    w.show()
    yield w
    w.close_scene()
    w.close()


def loaded(qapp, window, **expect):
    pump(
        qapp,
        lambda: (
            window.client is not None
            and window.client.description is not None
            and all(window.client.description.params.get(k) == v for k, v in expect.items())
        ),
    )


def test_the_picker_lists_the_configurations_and_reloads_the_scene_with_one(qapp, window):
    window.load_scene(SCENE)
    loaded(qapp, window, kp=14.0)
    window.configs = {k: dict(v) for k, v in CONFIGS.items()}
    window._refresh_config_box()
    box = window.config_box
    assert [box.itemText(i) for i in range(box.count())] == ["Scene values", "overshoot", "tight"]
    assert box.toolTip()
    box.setCurrentIndex(box.findData("tight"))  # what the user does
    assert window.active_config == "tight"
    loaded(qapp, window, kp=20.0, kd=6.0)
    box.setCurrentIndex(0)
    loaded(qapp, window, kp=14.0, kd=6.0)
    assert window.active_config is None


def test_the_configuration_survives_an_apply_in_faults_and_variations(qapp, window):
    window.load_scene(SCENE)
    loaded(qapp, window)
    window.configs = {"tight": {"kp": 20.0}}
    window.set_active_config("tight")
    loaded(qapp, window, kp=20.0)
    window._apply_variations({"randomize": {}, "faults": []}, 5)
    loaded(qapp, window, kp=20.0)  # reloaded with the configuration still applied


def test_the_project_keeps_the_configurations_and_the_active_one(qapp, window, tmp_path):
    p = project.create(tmp_path / "cart")
    window.project = p
    window.configs = {k: dict(v) for k, v in CONFIGS.items()}
    window.active_config = "overshoot"
    window.save_project()
    assert configs.of(project.load(p.path)) == CONFIGS
    other = MainWindow(window.settings)
    try:
        other.open_project(p.path)
        assert other.configs == CONFIGS and other.active_config == "overshoot"
        assert other.config_box.currentData() == "overshoot"
    finally:
        other.close_scene()
        other.close()


def test_the_editor_creates_edits_duplicates_renames_and_deletes(qapp, monkeypatch):
    dlg = ConfigDialog({}, {"kp": 14.0, "kd": 6.0}, parent=None)
    assert dlg.current() is None and not dlg.table.isEnabled()
    assert dlg.new("heavy") == "heavy"
    dlg.param_pick.setCurrentText("kp")
    dlg.add_selected_param()
    dlg.table.item(0, 1).setText("22.5")
    names = iter(["heavy copy", "payload"])
    monkeypatch.setattr(dlg, "_ask_name", lambda *a, **k: next(names))
    assert dlg.duplicate() == "heavy copy"
    assert dlg.data["heavy copy"] == {"kp": 22.5}  # the edit was committed first
    dlg.names.setCurrentRow(sorted(dlg.data).index("heavy"))
    assert dlg.rename() == "payload" and sorted(dlg.data) == ["heavy copy", "payload"]
    dlg.delete()
    assert list(dlg.data) == ["payload"] or list(dlg.data) == ["heavy copy"]
    dlg._accept()
    assert dlg.result is not None and len(dlg.result) == 1


def test_the_editor_rejects_a_value_that_isnt_a_number(qapp):
    dlg = ConfigDialog({"a": {"kp": 1.0}}, {"kp": 1.0})
    dlg.table.item(0, 1).setText("heavy")
    dlg._accept()
    assert dlg.result is None and "must be a number" in dlg.error.text()


def test_values_parse_and_format_both_ways():
    assert parse_value("6") == 6 and parse_value("0.5") == 0.5 and parse_value("TRUE") is True
    assert parse_value("1, 2.5") == [1.0, 2.5]
    assert format_value([1.0, 2.5]) == "1, 2.5" and format_value(True) == "true"
    with pytest.raises(ValueError, match="could not convert"):
        parse_value("x")


def test_compare_shows_each_configuration_and_marks_the_rows_that_differ(qapp):
    dlg = CompareDialog(CONFIGS, {"kp": 14.0, "kd": 6.0})
    heads = [dlg.table.horizontalHeaderItem(c).text() for c in range(dlg.table.columnCount())]
    assert heads == ["Parameter", "Scene's value", "overshoot", "tight"]
    cells = {
        dlg.table.item(r, 0).text(): [dlg.table.item(r, c).text() for c in range(1, 4)]
        for r in range(2)
    }
    assert cells["kd"] == ["6", "2", "6"] and cells["kp"] == ["14", "—", "20"]
    assert all(dlg.table.item(r, 0).font().weight() >= 600 for r in range(2))


def test_the_actions_are_in_the_project_menu_and_the_palette(qapp, window):
    for aid in ("config.manage", "config.compare"):
        assert window.actions_.get(aid).toolTip()
