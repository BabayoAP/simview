"""IR-04 in the app: build a two-drone delivery scene with GPS and IMU without typing code;
the file runs headless, re-opens in the builder with the same content, and a hand-written
function outside the block survives."""

from __future__ import annotations

import time

import pytest

from simview.builder import BEGIN, read_scene
from simview.runner.headless import load_scene
from simview.ui.main_window import MainWindow
from simview.ui.scene_builder import FieldEditor, SceneBuilder, open_builder


def pump(qapp, until, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if until():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def builder(qapp):
    b = SceneBuilder()
    b.show()
    yield b
    b.close()


def set_field(b, name, text):
    ed = b._editors[name]
    ed.edit.setText(text)
    ed.edit.textEdited.emit(text)


def pick(b, entity, sensor=None):
    for i in range(b.tree.topLevelItemCount()):
        top = b.tree.topLevelItem(i)
        if top.data(0, 256) == (entity, None):
            if sensor is None:
                b.tree.setCurrentItem(top)
                return
            for j in range(top.childCount()):
                if top.child(j).data(0, 256) == (entity, sensor):
                    b.tree.setCurrentItem(top.child(j))
                    return
    raise AssertionError((entity, sensor))


def test_build_a_two_drone_scene_with_gps_and_imu_without_typing_code(qapp, builder, tmp_path):
    b = builder
    b.add_entity("Wind")
    pick(b, "w0")
    set_field(b, "mean", "3, 1.5, 0")
    for i in range(2):
        d = b.add_entity("Quadrotor")
        assert d.name == f"q{i}" or d.name.startswith("q")
        pick(b, d.name)
        set_field(b, "pos", f"{-3 + 6 * i}, 0, 1")
        b._editors["wind"].edit.setCurrentIndex(b._editors["wind"].edit.findData("w0"))
        b._editors["wind"].edit.currentIndexChanged.emit(0)
        b.add_sensor("GPS")
        pick(b, d.name, "gps")
        set_field(b, "noise_std", "0.8")
        pick(b, d.name)
        b.add_sensor("IMU")
    assert "Quadrotor(" in b.code.toPlainText() and "GPS(" in b.code.toPlainText()
    path = b.save(tmp_path / "scene.py")
    assert path is not None and not b.message.text()
    scene = load_scene(path)
    quads = [e for n, e in scene.entities.items() if n.startswith("q")]
    assert len(quads) == 2
    for q in quads:
        assert set(q.sensors) == {"gps", "imu"}
    assert read_scene(path) == b.spec  # the same content when re-opened


def test_hand_written_code_survives_a_save_from_the_builder(qapp, builder, tmp_path):
    builder.add_entity("Wind")
    path = builder.save(tmp_path / "scene.py")
    path.write_text(path.read_text() + "\n\ndef mine():\n    return 42\n")
    spec, why = open_builder(path)
    assert spec is not None and not why
    again = SceneBuilder(spec, path)
    again.add_entity("Wind")
    again.save()
    text = path.read_text()
    assert "def mine():" in text and text.count(BEGIN) == 1 and "w1" in text
    again.close()


def test_a_hand_written_scene_is_not_opened_for_editing(tmp_path):
    f = tmp_path / "mine.py"
    f.write_text("import simview as sv\nscene = sv.Scene()\n")
    spec, why = open_builder(f)
    assert spec is None and "written by hand" in why


def test_bad_input_is_explained_and_never_written(qapp, builder, tmp_path):
    b = builder
    b.add_entity("Wind")
    set_field(b, "mean", "1, 2")
    assert "needs 3 numbers" in b.message.text()
    set_field(b, "mean", "1, 2, x")
    assert "not a number" in b.message.text()
    set_field(b, "mean", "")
    b.dt.setText("0.003")
    b.dt.textEdited.emit("0.003")
    b.add_sensor("GPS")  # needs an entity with sensors: a Wind accepts one in the builder
    pick(b, "w0")
    b.add_sensor("GPS")
    assert "must divide" in b.message.text() and not b.save_button.isEnabled()
    assert b.save(tmp_path / "x.py") is None and not (tmp_path / "x.py").exists()


def test_removing_an_entity_unlinks_what_pointed_at_it(qapp, builder):
    b = builder
    b.add_entity("Wind")
    q = b.add_entity("Quadrotor")
    pick(b, q.name)
    ed = b._editors["wind"]
    ed.edit.setCurrentIndex(ed.edit.findData("w0"))
    ed.edit.currentIndexChanged.emit(0)
    assert q.args["wind"] == {"ref": "w0"}
    pick(b, "w0")
    b.remove_selected()
    assert "wind" not in q.args and b.spec.problems() == []


def test_renaming_follows_references_and_scene_settings_apply(qapp, builder):
    b = builder
    b.add_entity("Wind")
    q = b.add_entity("Quadrotor")
    pick(b, q.name)
    ed = b._editors["wind"]
    ed.edit.setCurrentIndex(ed.edit.findData("w0"))
    ed.edit.currentIndexChanged.emit(0)
    pick(b, "w0")
    name = b.form.itemAt(0, b.form.ItemRole.FieldRole).widget()
    name.setText("gusts")
    name.editingFinished.emit()
    assert q.args["wind"] == {"ref": "gusts"} and "gusts = scene.add_entity" in b.code.toPlainText()
    b.seed.setText("9")
    b.seed.textEdited.emit("9")
    b.ground.setChecked(False)
    assert b.spec.seed == 9 and not b.spec.ground and "seed=9" in b.code.toPlainText()
    b._add_param_row("gps_noise", "0.8")
    b._params_changed()
    assert b.spec.params == {"gps_noise": 0.8}


def test_faults_and_a_diagram_are_written(qapp, tmp_path):
    entries = {
        "randomize": {"q*.mass": {"scale": "uniform(0.9, 1.1)"}},
        "faults": [{"kind": "gps_outage", "target": "q0.gps", "start": 2.0, "duration": 1.0}],
    }
    b = SceneBuilder(faults_source=lambda: entries)
    q = b.add_entity("Quadrotor")
    pick(b, q.name)
    b.add_sensor("GPS")
    b.pull_faults()
    assert "1 fault and 1 variation" in b.faults_label.text()
    b.diagram.setText("loop.svd")
    b.diagram_rate.setText("100")
    b.diagram.textEdited.emit("loop.svd")
    text = b.code.toPlainText()
    assert "add_variations" in text and "add_diagram('loop.svd', rate=100.0)" in text
    b.clear_faults()
    assert "add_variations" not in b.code.toPlainText()
    b.close()


def test_a_field_left_at_its_default_is_not_written(qapp):
    from simview.builder import entity_catalog

    quad = next(t for t in entity_catalog() if t.name == "Quadrotor")
    mass = next(f for f in quad.fields if f.name == "mass")
    ed = FieldEditor(mass, [])
    assert ed.value() is None
    ed.edit.setText("1.5")
    assert ed.value() == 1.5
    flag = FieldEditor(next(f for f in entity_catalog()[0].fields if f.name == "static"), [])
    assert flag.value() is None
    flag.edit.setChecked(True)
    assert flag.value() is True


def test_the_main_window_opens_the_builder_and_runs_what_it_saved(qapp, settings, tmp_path):
    w = MainWindow(settings)
    w.show()
    try:
        b = w.open_scene_builder()
        b.add_entity("Wind")
        path = b.save(tmp_path / "scene.py")
        pump(qapp, lambda: w.client is not None and w.client.description is not None)
        assert w.scene_path == path
        again = w.open_scene_builder()  # the open scene was built here, so it opens for editing
        assert [e.name for e in again.spec.entities] == ["w0"] and again.path == path
        again.close()
        b.close()
    finally:
        w.close_scene()
        w.close()
