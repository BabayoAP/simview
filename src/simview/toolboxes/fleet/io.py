"""A simulated car's hardware, as FleetSim's driver sees it (FD-01, FD-02).

`SimVehicleIO` implements FleetSim's `VehicleIO` contract on a SimView car: the lidar
points are the ones SimView's ray-cast lidar (SN-03) just measured against the scene's
MuJoCo geometry, the GNSS position is SimView's GPS sensor (SN-01), and the actuator
command becomes the bicycle model's input `u = [accel, steer]`. Nothing is handed to the
driver that a car's own sensors would not deliver: no entity states, no ground truth.

`Radio` is the cars' shared V2X channel: a broadcast reaches every car within range on
the next driver step (one step of latency, like FleetSim's transport's minimum).
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from fleetsim.onboard.io import (
    ActuatorCommand,
    GnssFix,
    ImuSample,
    LaneCenterline,
    LaneMap,
    LidarScan,
    SensorBundle,
    VehicleSpec,
    WheelOdometry,
)

if TYPE_CHECKING:
    from simview.sensors import GPS, Lidar
    from simview.toolboxes.vehicles import KinematicBicycle, Road


def lane_map(road: Road, speed_limit: float = 13.9, step: float = 2.0) -> LaneMap:
    """The car's HD map: each lane's centreline, sampled every `step` metres."""
    lanes = []
    for i in range(road.lanes):
        path = road.lane(i)
        s = np.arange(0.0, path.length + step, step)
        pts = tuple(
            (float(p[0]), float(p[1])) for p in (path.point_at(min(v, path.length)) for v in s)
        )
        lanes.append(LaneCenterline(i, pts))
    return LaneMap(tuple(lanes), lane_width_m=road.lane_width, speed_limit_mps=speed_limit)


class Radio:
    """Shared broadcast channel. Deterministic: deliveries are in sender-name order."""

    def __init__(self, range_m: float = 300.0) -> None:
        self.range_m = float(range_m)
        self._air: list[tuple[str, np.ndarray, bytes]] = []
        self._inbox: dict[str, list[bytes]] = {}
        self.sent = 0
        self.delivered = 0

    def reset(self) -> None:
        self._air.clear()
        self._inbox = {k: [] for k in self._inbox}
        self.sent = self.delivered = 0

    def join(self, name: str) -> None:
        self._inbox.setdefault(name, [])

    def send(self, sender: str, position: np.ndarray, payload: bytes) -> None:
        self._air.append((sender, np.asarray(position[:2], dtype=float), payload))
        self.sent += 1

    def deliver(self, positions: dict[str, np.ndarray]) -> None:
        """Move what is on air into the inboxes of cars in range (once per step)."""
        for sender, pos, payload in sorted(self._air, key=lambda m: m[0]):
            for name in sorted(positions):
                if name != sender and np.hypot(*(positions[name][:2] - pos)) <= self.range_m:
                    self._inbox[name].append(payload)
                    self.delivered += 1
        self._air.clear()

    def receive(self, name: str) -> list[bytes]:
        heard, self._inbox[name] = self._inbox[name], []
        return heard


class SimVehicleIO:
    """FleetSim's `VehicleIO` on one SimView car."""

    def __init__(
        self,
        scene: object,
        car: KinematicBicycle,
        road: Road,
        *,
        lidar: Lidar,
        gps: GPS,
        radio: Radio | None = None,
        dimensions: tuple[float, float, float] = (4.5, 1.8, 1.5),
        body_center_x: float = 1.35,
        heading_noise: float = 0.005,
        speed_noise: float = 0.05,
        speed_limit: float = 13.9,
    ) -> None:
        self.scene = scene
        self.car = car
        self.lidar = lidar
        self.gps = gps
        self.radio = radio
        self.heading_noise = float(heading_noise)
        self.speed_noise = float(speed_noise)
        self._spec = VehicleSpec(
            vehicle_id=car.name,
            wheelbase_m=car.wheelbase,
            max_steer_rad=car.max_steer,
            max_accel_mps2=car.max_accel,
            max_decel_mps2=car.max_accel,
            dimensions=tuple(float(d) for d in dimensions),
            body_center_x_m=float(body_center_x),
        )
        self._map = lane_map(road, speed_limit)
        self._rng = np.random.default_rng()
        self._t = 0.0
        if radio is not None:
            radio.join(car.name)

    def reset(self, seed: int) -> None:
        key = zlib.crc32(f"{self.car.name}.fleet_io".encode())
        self._rng = np.random.Generator(np.random.PCG64([seed, key]))

    def set_time(self, t: float) -> None:
        self._t = float(t)

    # -- VehicleIO -----------------------------------------------------------------------

    @property
    def spec(self) -> VehicleSpec:
        return self._spec

    def lane_map(self) -> LaneMap:
        return self._map

    def read(self) -> SensorBundle:
        t = self._t
        x, y, yaw, v = (float(c) for c in self.car.x)
        # lidar: the scan SimView just cast, sensor frame -> vehicle frame (rear axle)
        local = self.lidar.points_local
        if len(local):
            m = self.lidar.mount
            pts = local @ m[:3, :3].T + m[:3, 3]
            points = tuple(map(tuple, pts.tolist()))
        else:
            points = ()
        scan = LidarScan(self.lidar.name, float(self.lidar.t), points, self.lidar.max_range)
        # GNSS/INS: SimView's GPS position (mounted at the rear axle), heading with noise
        gx, gy = (float(c) for c in self.gps.position[:2])
        sigma = float(np.max(self.gps.noise_std[:2])) or 0.05
        fix = GnssFix(
            float(self.gps.t),
            (gx, gy),
            yaw + self.heading_noise * float(self._rng.standard_normal()),
            position_sigma_m=sigma,
            heading_sigma_rad=max(self.heading_noise, 1e-3),
        )
        steer = self.car.steer
        speed = v + self.speed_noise * float(self._rng.standard_normal())
        return SensorBundle(
            stamp_s=t,
            lidar=(scan,),
            gnss=fix if np.isfinite(gx) else None,
            imu=ImuSample(
                t,
                v * np.tan(steer) / self.car.wheelbase,
                float(self.car.u[0]) if len(self.car.u) else 0.0,
            ),
            odometry=WheelOdometry(t, max(0.0, speed)),
        )

    def actuate(self, command: ActuatorCommand) -> None:
        self.command = command

    def radio_send(self, payload: bytes) -> None:
        if self.radio is not None:
            self.radio.send(self.car.name, self.car.x[:2], payload)

    def radio_receive(self) -> Sequence[bytes]:
        return self.radio.receive(self.car.name) if self.radio is not None else []
