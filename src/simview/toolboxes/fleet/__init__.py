"""Fleet toolbox (PRD §5.20, FD): autonomous cars driven by FleetSim's on-board software.

    from simview.toolboxes import fleet
    cars = fleet.Fleet(scene)
    fleet.add_car(scene, cars, "c1", road, lane=0, s=20.0, speed=8.0)
    cars.drive()                              # FleetSim's driver, in-process
    cars.drive(bundle="driver.pyz")           # the uploadable bundle, one process per car

Each car is a SimView entity (a kinematic bicycle with a body box in the MuJoCo scene),
carrying a ray-cast lidar and a GPS. Its driver reads those sensors through FleetSim's
`VehicleIO` contract -- the same contract a physical car implements -- and drives it
with steering and throttle. Needs the optional `fleetsim` package (`pip install
simview[fleet]`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from simview.toolboxes.fleet.drive import MANEUVERS, Fleet, min_bumper_gap
from simview.toolboxes.fleet.io import Radio, SimVehicleIO, lane_map

__all__ = ["Fleet", "Radio", "SimVehicleIO", "add_car", "lane_map", "min_bumper_gap", "MANEUVERS"]

CAR = (4.5, 1.8, 1.5)  # body box (m)
BODY_X = 1.35  # body centre ahead of the rear axle (m)


def add_car(
    scene: Any,
    fleet: Fleet,
    name: str,
    road: Any,
    *,
    lane: int,
    s: float,
    speed: float = 0.0,
    rgba: tuple[float, float, float, float] = (0.04, 0.44, 0.93, 1.0),
    lidar_beams: int = 16,
    lidar_range: float = 60.0,
    gps_noise: float = 0.2,
    max_speed: float = 20.0,
) -> SimVehicleIO:
    """A FleetSim-ready car on `road`: lane `lane`, `s` metres along it (FD-01)."""
    from simview.sensors import GPS, Lidar
    from simview.toolboxes.vehicles import KinematicBicycle

    path = road.lane(lane)
    p = path.point_at(s)
    yaw = path.heading_at(s)
    car = scene.add_entity(
        KinematicBicycle(
            [float(p[0]), float(p[1]), float(yaw), float(speed)],
            name=name,
            max_speed=max_speed,
            max_accel=6.0,
        )
    )
    scene.attach_shape(car, "box", CAR, rgba=rgba, pos=(BODY_X, 0.0, CAR[2] / 2))
    lidar = Lidar(
        10.0,
        beams=lidar_beams,
        vertical_fov=(np.radians(-15.0), np.radians(5.0)),
        horizontal_resolution=np.radians(1.0),
        max_range=lidar_range,
        noise_std=0.02,
        pos=(BODY_X, 0.0, 1.9),
    )
    gps = GPS(10.0, noise_std=(gps_noise, gps_noise, 0.0))
    car.attach(lidar)
    car.attach(gps)
    return fleet.add(
        SimVehicleIO(
            scene,
            car,
            road,
            lidar=lidar,
            gps=gps,
            radio=fleet.radio,
            dimensions=CAR,
            body_center_x=BODY_X,
        )
    )
