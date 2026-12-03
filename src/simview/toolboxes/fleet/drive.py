"""FleetSim drivers on SimView cars, and what they believe, drawn (FD-03..FD-06).

`Fleet.drive(...)` puts FleetSim's on-board driver on each car, in one of two ways:

- in-process (`bundle=None`): `fleetsim.onboard.OnboardDriver` runs inside the sim, fast,
  for developing the software;
- uploaded (`bundle="driver.pyz"`): the driver bundle runs as the car's own process
  (`fleetsim.onboard.adapters.stdio.BundleProcess`), exactly the file that goes on a
  real car, talking to the car over its sensor bus and nothing else.

Both step in lockstep with the physics at the driver rate, cars in name order, so a run
is deterministic either way and the two modes drive identically (FD-04).

Drawn every step, per car: its lidar returns, the boxes it believes in (sensed in
`state.warning`, heard over V2X or fused in `accent`), its pursuit goal and a label
with its maneuver and speed. That is the car's mind next to the truth in the 3D view.
"""

from __future__ import annotations

import atexit
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from simview.toolboxes.fleet.io import Radio, SimVehicleIO

MANEUVERS = ("FOLLOW", "PLATOON_FOLLOW", "YIELD", "STOP", "MERGE", "MRC", "LANE_CHANGE")


class _InProcess:
    def __init__(self, io: SimVehicleIO, config: Any) -> None:
        from fleetsim.onboard import OnboardDriver

        self.io = io
        self.driver = OnboardDriver(io, config)
        self.manifest: dict[str, Any] | None = None

    def step(self) -> tuple[float, float]:
        cmd = self.driver.step()
        return cmd.accel_mps2, cmd.steer_rad

    def status(self) -> dict[str, Any]:
        return self.driver.status()

    def close(self) -> None:
        pass


class _Uploaded:
    def __init__(self, io: SimVehicleIO, bundle: Path) -> None:
        from fleetsim.onboard.adapters.stdio import BundleProcess

        self.io = io
        self.proc = BundleProcess(str(bundle), io.spec, io.lane_map())
        self.manifest = self.proc.manifest
        atexit.register(self.proc.close)

    def step(self) -> tuple[float, float]:
        cmd, radio = self.proc.step(self.io.read(), self.io.radio_receive())
        for payload in radio:
            self.io.radio_send(payload)
        return cmd.accel_mps2, cmd.steer_rad

    def status(self) -> dict[str, Any]:
        return self.proc.status

    def close(self) -> None:
        self.proc.close()


class Fleet:
    """The cars of one scene and the drivers on them."""

    def __init__(self, scene: Any, radio: Radio | None = None) -> None:
        self.scene = scene
        self.radio = radio if radio is not None else Radio()
        self.ios: dict[str, SimVehicleIO] = {}
        self.drivers: dict[str, Any] = {}
        self._make: Any = None

    def add(self, io: SimVehicleIO) -> SimVehicleIO:
        self.ios[io.car.name] = io
        return io

    def status(self, name: str) -> dict[str, Any]:
        d = self.drivers.get(name)
        return d.status() if d is not None else {}

    def maneuver_index(self, name: str) -> float:
        m = self.status(name).get("maneuver")
        return float(MANEUVERS.index(m)) if m in MANEUVERS else math.nan

    def drive(
        self,
        *,
        bundle: str | Path | None = None,
        config: dict[str, Any] | None = None,
        rate: float = 10.0,
        show: bool = True,
    ) -> None:
        """Put a driver on every car and step them at `rate` Hz (FD-03). `config` is a
        FleetSim `DriverConfig` as a dict (ignored for a bundle, which carries its own)."""
        from fleetsim.onboard.config import config_from_dict

        cfg = config_from_dict({**(config or {}), "rate_hz": rate})
        if bundle is not None:
            bundle = Path(bundle)
            if not bundle.is_file():
                raise FileNotFoundError(f"driver bundle not found: {bundle}")

        def make(io: SimVehicleIO) -> Any:
            return _Uploaded(io, bundle) if bundle is not None else _InProcess(io, cfg)

        self._make = make

        @self.scene.controller(rate=rate)
        def fleet_drivers(t: float, state: Any, ctx: Any) -> dict[str, list[float]]:
            if ctx.tick == 0:
                self._start(ctx)
            positions = {n: io.car.x[:2].copy() for n, io in self.ios.items()}
            self.radio.deliver(positions)
            out = {}
            for name in sorted(self.ios):
                io = self.ios[name]
                io.set_time(t)
                accel, steer = self.drivers[name].step()
                out[name] = [accel, steer]
            if show:
                for name in sorted(self.ios):
                    self._draw(ctx.draw, name)
            return out

    def _start(self, ctx: Any) -> None:
        for d in self.drivers.values():
            d.close()
        self.radio.reset()
        seed = int(getattr(self.scene, "seed", 0) or 0)
        self.drivers = {}
        for name in sorted(self.ios):
            io = self.ios[name]
            io.reset(seed)
            self.drivers[name] = self._make(io)

    def _draw(self, draw: Any, name: str) -> None:
        io = self.ios[name]
        st = self.status(name)
        pts = io.lidar.points
        # obstacle returns only: four lidars' ground rings bury everything else
        draw.points(pts[pts[:, 2] > 0.3] if len(pts) else pts, color="text.secondary", size=2.0)
        for tr in st.get("tracks", ()):
            color = "state.warning" if tr["source"] == "SENSED" else "accent"
            _box(draw, tr["position"], tr["velocity"], tr["dimensions"], color)
        goal = st.get("goal")
        if goal:
            draw.point((goal[0], goal[1], 0.2), color="state.success", size=6.0)
        x, y, _, v = io.car.x
        draw.text(
            (float(x), float(y), 2.6), f"{name} {st.get('maneuver') or '-'} {v:4.1f} m/s", size=10.0
        )


def _box(
    draw: Any, front: Sequence[float], vel: Sequence[float], dims: Sequence[float], color: str
) -> None:
    """A believed object: FleetSim positions are front bumpers, so the box extends back."""
    heading = math.atan2(vel[1], vel[0]) if math.hypot(*vel) > 0.5 else 0.0
    length, width = float(dims[0]), float(dims[1])
    c, s = math.cos(heading), math.sin(heading)
    fx, fy = float(front[0]), float(front[1])
    corners = []
    for dx, dy in (
        (0.0, width / 2),
        (-length, width / 2),
        (-length, -width / 2),
        (0.0, -width / 2),
    ):
        corners.append((fx + dx * c - dy * s, fy + dx * s + dy * c, 0.4))
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        draw.line(a, b, color=color, width=2.0)


def min_bumper_gap(
    cars: Sequence[Any], road: Any, length: float = 4.5, body_center_x: float = 1.35
) -> float:
    """Ground truth: the smallest bumper-to-bumper gap between cars in the same lane
    (m, inf with none). For logs and checks only; never handed to a driver."""
    best = math.inf
    pos = []
    for car in cars:
        x, y, yaw = (float(c) for c in car.x[:3])
        centre = np.array([x + body_center_x * math.cos(yaw), y + body_center_x * math.sin(yaw)])
        lane = road.lane_of(centre)
        s = road.centerline.nearest(centre).s
        pos.append((lane, s))
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            (li, si), (lj, sj) = pos[i], pos[j]
            if li is not None and li == lj:
                best = min(best, abs(si - sj) - length)
    return best
