"""The Faults & Variations panel (SR-01/02 without code) and its round trip through the sim
process."""

from __future__ import annotations

import pytest

from simview.core.variation import describe_targets
from simview.ipc import protocol as proto
from simview.ipc.client import SimClient
from simview.runner.headless import load_scene
from simview.templates import scene_path
from simview.ui.robustness_panel import FaultDialog, RobustnessPanel, VariationDialog, glob_groups
from tests.ipc.test_process import scene_file, wait_for

DRONES = """
    import simview as sv
    from simview.sensors import GPS

    scene = sv.Scene(dt=0.01)
    for name in ("d0", "d1"):
        q = scene.add_entity(sv.aero.Quadrotor((0.0, 0.0, 5.0), name=name))
        q.attach(GPS(10.0))
"""


@pytest.fixture(scope="module")
def targets():
    return describe_targets(load_scene(scene_path("drone_delivery")))


def test_glob_groups_offer_one_pattern_per_family(targets):
    assert glob_groups(targets) == ["d*"]


def test_fault_dialog_offers_only_real_targets(qapp, targets):
    dlg = FaultDialog(targets)
    kinds = [dlg.kind.itemData(i) for i in range(dlg.kind.count())]
    assert kinds[0] == "gps_outage" and "rotor_loss" in kinds
    assert "coast on the IMU" in dlg.help.text()
    dlg.kind.setCurrentIndex(kinds.index("gps_outage"))
    gps = [dlg.target.itemData(i) for i in range(dlg.target.count())]
    assert gps == ["d0.gps", "d1.gps", "d2.gps"]  # GPS sensors only, no IMUs
    dlg.kind.setCurrentIndex(kinds.index("rotor_loss"))
    quads = [dlg.target.itemData(i) for i in range(dlg.target.count())]
    assert quads == ["d0", "d1", "d2"]  # not the wind
    assert set(dlg.options) == {"rotor", "fraction", "arm", "yaw_coeff"}
    dlg.start.setText("uniform(5, 20)")
    dlg.options["fraction"].setText("0.5")
    dlg.accept()
    assert dlg.result_data == {
        "kind": "rotor_loss",
        "target": "d0",
        "start": "uniform(5, 20)",
        "duration": 10.0,
        "rotor": 0.0,
        "fraction": 0.5,
        "arm": 0.17,
        "yaw_coeff": 0.016,
    }


def test_fault_dialog_keeps_bad_input_open_with_the_reason(qapp, targets):
    dlg = FaultDialog(targets)
    kinds = [dlg.kind.itemData(i) for i in range(dlg.kind.count())]
    dlg.kind.setCurrentIndex(kinds.index("bias"))
    dlg.accept()  # bias needs a value
    assert dlg.result_data is None and "needs option 'value'" in dlg.error.text()
    dlg.start.setText("soon")
    dlg.options["value"].setText("1, 0, 0")
    dlg.accept()
    assert dlg.result_data is None and "'soon' is not a number" in dlg.error.text()
    dlg.start.setText("3")
    dlg.accept()
    assert dlg.result_data["value"] == [1.0, 0.0, 0.0]


def test_variation_dialog_builds_glob_and_sensor_paths(qapp, targets):
    dlg = VariationDialog(targets)
    assert dlg.entity.currentData() == "d*"
    attrs = [dlg.attribute.itemText(i) for i in range(dlg.attribute.count())]
    assert "mass" in attrs and "tick" not in attrs
    assert dlg.attribute.currentText() == "mass"  # the usual first choice
    dlg.accept()
    assert dlg.result_path == "d*.mass"
    assert dlg.result_value == {"scale": "uniform(0.9, 1.1)"}

    dlg = VariationDialog(targets)
    dlg.entity.setCurrentIndex(dlg.entity.findData("d0"))
    dlg.sensor.setCurrentIndex(dlg.sensor.findData("gps"))
    dlg.attribute.setCurrentText("mount_pos")
    dlg.mode.setCurrentIndex(dlg.mode.findData("offset"))
    dlg.value.setText("normal(0, 0.05)")
    dlg.each.setChecked(True)
    dlg.accept()
    assert dlg.result_path == "d0.gps.mount_pos"
    assert dlg.result_value == {"offset": "normal(0, 0.05)", "each": True}


def test_panel_lists_scene_and_user_entries_with_this_runs_draws(qapp, targets):
    panel = RobustnessPanel()
    assert panel.stack.currentWidget() is panel.empty
    panel.set_user_data(
        {
            "randomize": {"d*.mass": {"scale": "uniform(0.9, 1.1)"}},
            "faults": [{"kind": "gps_outage", "target": "d0.gps", "start": 8, "duration": 10}],
        }
    )
    panel.set_info(
        {
            "targets": targets,
            "declared": {"randomize": [], "faults": []},
            "seed": 7,
            "drawn": {
                "randomized": {"d0.mass": 1.6, "d1.mass": 1.4},
                "faults": [
                    {
                        "name": "gps_outage_d0_gps",
                        "kind": "gps_outage",
                        "target": "d0.gps",
                        "occurs": True,
                        "start": 8.0,
                        "end": 18.0,
                    }
                ],
            },
        }
    )
    f = panel.faults.topLevelItem(0)
    assert [f.text(c) for c in range(5)] == ["GPS outage", "d0.gps", "8", "10", "8.00 s to 18.00 s"]
    v = panel.variations.topLevelItem(0)
    assert v.text(1) == "scale by uniform(0.9, 1.1)"
    assert v.text(2) == "d0.mass = 1.6; d1.mass = 1.4"
    assert panel.seed_label.text() == "seed 7"

    sent = []
    panel.apply_requested.connect(lambda data, seed: sent.append((data, seed)))
    panel.variations.setCurrentItem(v)
    panel.remove_selected()
    assert panel.message.text().startswith("Changed")
    panel.apply()
    assert sent[-1] == (
        {"randomize": {}, "faults": [panel.user_faults[0]]},
        None,
    )


def test_sim_process_applies_panel_entries_and_reports_back(tmp_path):
    client = SimClient()
    try:
        client.start(scene_file(tmp_path, DRONES))
        ready, _ = wait_for(client, proto.READY)
        info = ready["robustness"]
        assert [e["name"] for e in info["targets"]["entities"]] == ["d0", "d1"]
        assert info["drawn"] == {} and info["error"] == ""
        data = {
            "randomize": {"d*.mass": {"scale": "uniform(0.9, 1.1)"}},
            "faults": [{"kind": "gps_outage", "target": "d1.gps", "start": 0.5, "duration": 1}],
        }
        client.set_variations(data, seed=42)
        ready, _ = wait_for(client, proto.READY)
        info = ready["robustness"]
        assert info["seed"] == 42 and ready["description"].seed == 42
        assert set(info["drawn"]["randomized"]) == {"d0.mass", "d1.mass"}
        assert info["drawn"]["faults"][0]["start"] == 0.5
        assert "fault.gps_outage_d1_gps" in ready["rows"].signals

        client.set_variations({"faults": [{"kind": "rotor_loss", "target": "d9"}]}, seed=42)
        ready, seen = wait_for(client, proto.READY)
        assert "target must be an entity" in ready["robustness"]["error"]
        assert "fault.rotor_loss_d9" not in ready["rows"].signals  # loaded without it
        assert any(e["event"] == proto.LOG and "d9" in e["text"] for e in seen)
        assert client.alive
    finally:
        client.stop()
