"""UC-7 / M14b done-when: the Autonomous Fleet template, cars driven by FleetSim's
on-board software in-process and as uploaded bundles (FD-03, FD-04)."""

import numpy as np
import pytest

pytest.importorskip("fleetsim")

import simview as sv  # noqa: E402
from simview.runner.headless import load_scene  # noqa: E402
from simview.templates import scene_path  # noqa: E402

CARS = ("c1", "c2", "c3", "c4")


@pytest.fixture(scope="module")
def fleet_run(tmp_path_factory):
    scene = load_scene(scene_path("fleet_drive"))
    run = sv.run(scene, 40.0, out=tmp_path_factory.mktemp("fleet") / "f.parquet")
    return scene, run


def test_template_contents():
    scene = load_scene(scene_path("fleet_drive"))
    assert set(scene.entities) == {*CARS, "npc0", "npc1"}
    for c in CARS:
        assert {"lidar", "gps"} <= set(scene[c].sensors)


def test_the_fleet_drives_through_a_hard_stop_without_contact(fleet_run):
    """FD-03: no two vehicles in a lane ever touch; the cars behind the NPC that brakes
    to 1 m/s slow for it and recover to cruise."""
    scene, run = fleet_run
    assert run["min_gap"].min() > 1.0
    assert run["c1.v"][1500:2200].min() < 3.0  # slowed behind npc0's stop
    for c in CARS:
        assert run[f"{c}.v"][-300:].mean() > 8.0  # moving again at the end


def test_every_car_keeps_its_lane_through_the_bend(fleet_run):
    scene, run = fleet_run
    import importlib.util  # the template module, for its road

    spec = importlib.util.spec_from_file_location("fd", scene_path("fleet_drive"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    road = mod.road
    for c in CARS:
        xy = np.c_[run[f"{c}.x"], run[f"{c}.y"]][::20]
        yaw = run[f"{c}.yaw"][::20]
        centre = xy + 1.35 * np.c_[np.cos(yaw), np.sin(yaw)]
        n = np.array([road.centerline.nearest(p).cross_track for p in centre]) + road.width / 2
        lane = np.minimum(n // road.lane_width, road.lanes - 1)
        cte = n - (lane + 0.5) * road.lane_width
        assert np.abs(cte).max() < 0.5, c


def test_an_uploaded_bundle_drives_exactly_like_the_in_process_driver(
    fleet_run, tmp_path, monkeypatch
):
    """FD-04, the point of M14b: each car running the uploadable bundle as its own process
    produces a run identical in every logged signal to the in-process driver."""
    from fleetsim.onboard.bundle import build_bundle, read_manifest

    bundle = tmp_path / "driver.pyz"
    build_bundle(bundle)
    monkeypatch.setenv("FLEETSIM_BUNDLE", str(bundle))
    scene = load_scene(scene_path("fleet_drive"))
    uploaded = sv.run(scene, 10.0, out=tmp_path / "up.parquet")
    _, local = fleet_run
    n = len(uploaded["t"])
    for name in (
        "min_gap",
        *(f"{c}.{k}" for c in CARS for k in ("x", "y", "v")),
        *(f"{c}_maneuver" for c in CARS),
    ):
        np.testing.assert_array_equal(uploaded[name], local[name][:n], err_msg=name)
    assert read_manifest(bundle)["io_contract"] == "1.0"
