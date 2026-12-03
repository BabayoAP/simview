"""SimView's own toolboxes, registered through the same entry point as third-party ones
(TB-01, TB-02, PRD §8 layout). Kept import-light: everything is named by string."""

from __future__ import annotations

from simview.toolboxes.registry import Toolbox


def robotics(tb: Toolbox) -> None:
    tb.add_module("robotics", "simview.toolboxes.robotics")
    tb.add_entity("simview.physics.mujoco_world:Robot")


def aero(tb: Toolbox) -> None:
    tb.add_module("aero", "simview.toolboxes.aero")
    tb.add_entity("simview.toolboxes.aero:Quadrotor")
    tb.add_entity("simview.toolboxes.aero:Wind")


def vehicles(tb: Toolbox) -> None:
    tb.add_module("vehicles", "simview.toolboxes.vehicles")
    tb.add_entity("simview.toolboxes.vehicles:KinematicBicycle")
    tb.add_entity("simview.toolboxes.vehicles:ScriptedNPC")


def perception(tb: Toolbox) -> None:
    tb.add_module("perception", "simview.perception")
    tb.add_sensor("simview.perception.rig:CameraRig")
    from simview.templates import ROOT  # a plain Path; imports nothing heavy

    tb.add_template(
        "vision_drive",
        "Vision Drive",
        "Camera-only car: 8 cameras, occupancy grid, no lidar.",
        ROOT / "vision_drive" / "scene.py",
        icon="eye",
    )


def fleet(tb: Toolbox) -> None:
    """FD (PRD §5.20): FleetSim's on-board driver on SimView cars. Registered only when
    the optional `fleetsim` package is installed (`simview[fleet]`), so the start screen
    never offers a card that cannot open."""
    import importlib.util

    if importlib.util.find_spec("fleetsim") is None:
        return
    tb.add_module("fleet", "simview.toolboxes.fleet")
    from simview.templates import ROOT

    tb.add_template(
        "fleet_drive",
        "Autonomous Fleet",
        "Four cars driven by FleetSim's on-board software, lidar + V2X.",
        ROOT / "fleet_drive" / "scene.py",
        icon="car",
    )
