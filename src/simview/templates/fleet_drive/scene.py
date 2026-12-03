"""Autonomous Fleet template (UC-7): four cars driven by FleetSim's on-board software.

    simview run scene.py --headless --duration 40

Every blue car is a simulated object (a bicycle model with a body in the MuJoCo scene)
carrying a ray-cast lidar and a GPS. Its driver is FleetSim's agent stack, reading only
what those sensors measure through FleetSim's vehicle interface (`VehicleIO`) and
driving with steering and throttle; the cars also talk over a V2X radio. The grey cars
are scripted traffic; the one ahead in the right lane brakes hard at t = 12 s.

The same driver can run as the file you would upload to a real car: build it with
`python -m fleetsim.onboard package --out driver.pyz` and set BUNDLE below (or the
FLEETSIM_BUNDLE environment variable). Each car then runs the bundle as its own process.

In the 3D view: grey dots are lidar returns off obstacles (ground hits hidden), orange
boxes what each car sensed, blue boxes what it heard over V2X or fused, green dots its
steering goals, and the label its maneuver. Plots to try: c1.v with c1_target,
min_gap, c3_maneuver.
"""

import os

import numpy as np

import simview as sv
from simview.core.scene import Context
from simview.toolboxes import fleet

vh = sv.vehicles

BUNDLE = os.environ.get("FLEETSIM_BUNDLE") or None  # e.g. "driver.pyz"

road = vh.Road(
    vh.join(
        vh.straight((0.0, 0.0), 0.0, 260.0, step=2.0),
        vh.arc((260.0, 300.0), 300.0, -np.pi / 2, np.pi / 6, step=2.0),
        vh.straight(
            (260.0 + 300.0 * np.sin(np.pi / 6), 300.0 - 300.0 * np.cos(np.pi / 6)),
            np.pi / 6,
            300.0,
            step=2.0,
        ),
    ),
    lanes=2,
    lane_width=3.5,
)

scene = sv.Scene(dt=0.01, seed=0)
scene.add_ground()

# -- scripted traffic -------------------------------------------------------------------
GREY = (0.55, 0.55, 0.58, 1.0)
traffic = [  # (lane, start s, speed m/s or a (t, v) schedule)
    (0, 70.0, [(0.0, 10.0), (12.0, 10.0), (14.5, 1.0), (20.0, 1.0), (24.0, 9.0)]),  # brakes
    (1, 120.0, 11.0),
]
npcs = []
for i, (lane, start, speed) in enumerate(traffic):
    npc = scene.add_entity(vh.ScriptedNPC(road.lane(lane), speed, start=start, name=f"npc{i}"))
    scene.attach_shape(npc, "box", fleet.CAR, rgba=GREY, pos=(fleet.BODY_X, 0.0, 0.75))
    scene.trail(npc.name, seconds=4.0)
    npcs.append(npc)

# -- the autonomous fleet ---------------------------------------------------------------
cars = fleet.Fleet(scene, fleet.Radio(range_m=300.0))
for name, lane, s, v in (
    ("c1", 0, 45.0, 9.0),
    ("c2", 0, 20.0, 9.0),
    ("c3", 1, 60.0, 10.0),
    ("c4", 1, 30.0, 10.0),
):
    fleet.add_car(scene, cars, name, road, lane=lane, s=s, speed=v)
    scene.trail(name, seconds=8.0)

cars.drive(bundle=BUNDLE, config={"cruise_mps": 12.0, "lanes": 2})


@scene.controller(rate=1)
def draw_road(t: float, state: sv.Scene, ctx: Context) -> None:
    if ctx.tick == 0:
        road.draw(ctx.draw)


# -- what to watch ----------------------------------------------------------------------
everyone = [io.car for io in cars.ios.values()] + npcs
scene.log("min_gap", lambda sim: min(fleet.min_bumper_gap(everyone, road), 60.0), "m")
for name in sorted(cars.ios):
    scene.log(f"{name}_target", lambda sim, n=name: cars.status(n).get("target_speed", 0.0), "m/s")
    scene.log(f"{name}_maneuver", lambda sim, n=name: cars.maneuver_index(n))
    scene.log(f"{name}_tracks", lambda sim, n=name: len(cars.status(n).get("tracks", ())))
scene.metric("min_gap", lambda run: float(np.min(run["min_gap"])))
