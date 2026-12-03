"""Fleet toolbox (PRD §5.20, FD-01..FD-07): FleetSim's on-board driver on SimView cars.
UC-7 done-when lives in tests/templates/test_fleet_drive.py."""

import numpy as np
import pytest

pytest.importorskip("fleetsim")

from fleetsim.onboard import VehicleIO  # noqa: E402
from fleetsim.onboard.io import SensorBundle  # noqa: E402

import simview as sv  # noqa: E402
from simview.toolboxes import fleet  # noqa: E402

vh = sv.vehicles


def _road():
    return vh.Road(vh.straight((0.0, 0.0), 0.0, 400.0, step=2.0), lanes=2, lane_width=3.5)


def _scene(n_cars=1, obstacle_s=None):
    road = _road()
    scene = sv.Scene(dt=0.01, seed=0)
    scene.add_ground()
    cars = fleet.Fleet(scene)
    for i in range(n_cars):
        fleet.add_car(scene, cars, f"c{i}", road, lane=0, s=40.0 - 25.0 * i, speed=8.0)
    if obstacle_s is not None:
        p = road.lane(0).point_at(obstacle_s)
        scene.add_box("block", (2.0, 2.0, 1.5), pos=(float(p[0]), float(p[1]), 0.75), static=True)
    return scene, road, cars


def test_a_simulated_car_implements_fleetsims_vehicle_interface():
    """FD-01: the car is a SimView entity with a body, lidar and GPS, behind VehicleIO."""
    scene, road, cars = _scene()
    io = cars.ios["c0"]
    assert isinstance(io, VehicleIO)
    assert isinstance(scene["c0"], vh.KinematicBicycle)
    assert {"lidar", "gps"} <= set(scene["c0"].sensors)
    lanes = io.lane_map().lanes
    assert [ln.index for ln in lanes] == [0, 1]
    assert lanes[0].points[0][1] == pytest.approx(-1.75)  # lane 0 is the right lane


def test_the_driver_reads_the_scan_simview_cast_against_the_scene(tmp_path):
    """FD-02: the lidar points in the bundle are SimView's ray-cast hits, moved into the
    vehicle frame (rear axle): a box 30 m down the lane shows up 30 m ahead."""
    scene, road, cars = _scene(obstacle_s=70.0)
    seen = {}

    @scene.controller(rate=10)
    def grab(t, state, ctx):
        if ctx.tick == 0:
            seen["bundle"] = cars.ios["c0"].read()

    cars.ios["c0"].set_time(0.0)
    sv.run(scene, 0.05, out=tmp_path / "r.parquet")
    b = seen["bundle"]
    assert isinstance(b, SensorBundle) and b.gnss is not None and b.odometry is not None
    pts = np.array(b.lidar[0].points)
    obj = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 3.0)]
    assert len(obj) >= 8
    # the box's near face is at s = 69 m; the car's rear axle at s = 40 m
    assert obj[:, 0].min() == pytest.approx(29.0, abs=0.3)
    assert np.abs(obj[:, 1]).max() < 1.1


def test_cars_stop_for_an_obstacle_they_only_know_from_lidar(tmp_path):
    """FD-03: FleetSim's agent stack, fed SimView's lidar, stops the car before a box in
    its lane that no map, message or ground truth tells it about."""
    scene, road, cars = _scene(obstacle_s=110.0)
    cars.drive(config={"cruise_mps": 10.0})
    run = sv.run(scene, 20.0, out=tmp_path / "r.parquet")
    front = run["c0.x"] + 1.35 + 2.25
    assert front.max() < 109.0  # the box's near face
    assert run["c0.v"][-1] < 0.2


def test_peers_hear_each_other_over_the_radio(tmp_path):
    """FD-05: CAMs go over the scene's radio, one step late, to cars in range."""
    scene, road, cars = _scene(n_cars=2)
    cars.drive()
    sv.run(scene, 2.0, out=tmp_path / "r.parquet")
    assert cars.radio.sent > 0 and cars.radio.delivered > 0
    assert cars.status("c1")["v2x_heard"] == 1
    sources = {t["source"] for t in cars.status("c1")["tracks"]}
    assert sources & {"V2X", "FUSED"}


class _Recorder:
    def __init__(self):
        self.calls = []

    def __getattr__(self, kind):
        return lambda *a, **k: self.calls.append((kind, a, k))


def test_each_car_draws_its_scan_beliefs_goal_and_label(tmp_path):
    """FD-06: the 3D view shows the car's mind next to the truth (manual check of the
    look is in docs/PROGRESS.md; this pins what is drawn)."""
    scene, road, cars = _scene(n_cars=2)
    cars.drive()
    sv.run(scene, 2.0, out=tmp_path / "r.parquet")
    rec = _Recorder()
    cars._draw(rec, "c1")
    kinds = [c[0] for c in rec.calls]
    assert kinds.count("points") == 1
    assert kinds.count("line") >= 4  # at least one believed box
    assert kinds.count("point") == 1  # pursuit goal
    label = [c for c in rec.calls if c[0] == "text"][0][1][1]
    assert label.startswith("c1 FOLLOW")
    colors = {c[2]["color"] for c in rec.calls if c[0] in ("line", "point", "points")}
    assert colors <= {"text.secondary", "state.warning", "accent", "state.success"}  # tokens


def test_a_missing_bundle_is_reported_at_scene_load():
    scene, road, cars = _scene()
    with pytest.raises(FileNotFoundError, match="bundle"):
        cars.drive(bundle="no_such_driver.pyz")


def test_min_bumper_gap_is_bumper_to_bumper_in_the_same_lane():
    scene, road, cars = _scene(n_cars=2)
    assert fleet.min_bumper_gap([scene["c0"], scene["c1"]], road) == pytest.approx(25.0 - 4.5)


def test_the_fleet_toolbox_and_template_register_when_fleetsim_is_installed():
    """FD-07 / TB-02: the start screen offers the card only when it can open."""
    from simview.templates import template

    spec = template("fleet_drive")
    assert spec is not None and spec.scene is not None and spec.scene.is_file()
