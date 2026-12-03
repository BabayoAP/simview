"""The data a scene builder edits. Plain dataclasses, JSON in and out."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from typing import Any

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_identifier(name: str) -> bool:
    return bool(_IDENT.match(name)) and not keyword.iskeyword(name)


@dataclass
class SensorSpec:
    type: str  # "GPS", "IMU", ...
    name: str
    args: dict[str, Any] = field(default_factory=dict)  # only what differs from the default

    def to_json(self) -> dict[str, Any]:
        return {"type": self.type, "name": self.name, "args": dict(self.args)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SensorSpec:
        return cls(str(d["type"]), str(d["name"]), dict(d.get("args", {})))


@dataclass
class EntitySpec:
    """One thing in the scene. `kind` is "entity" (a toolbox type, e.g. "Quadrotor") or
    "shape" (ground, box, sphere, cylinder). An argument may be `{"ref": "<entity name>"}`."""

    kind: str
    type: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    sensors: list[SensorSpec] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "type": self.type,
            "name": self.name,
            "args": dict(self.args),
            "sensors": [s.to_json() for s in self.sensors],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EntitySpec:
        return cls(
            str(d["kind"]),
            str(d["type"]),
            str(d["name"]),
            dict(d.get("args", {})),
            [SensorSpec.from_json(s) for s in d.get("sensors", [])],
        )


@dataclass
class SceneSpec:
    dt: float = 1e-3
    seed: int = 0
    ground: bool = True
    params: dict[str, float] = field(default_factory=dict)  # scene.params.<name> = value
    entities: list[EntitySpec] = field(default_factory=list)
    randomize: dict[str, Any] = field(default_factory=dict)  # same data as the GUI's variations
    faults: list[dict[str, Any]] = field(default_factory=list)
    diagram: str | None = None  # path of a .svd, relative to the scene file
    diagram_rate: float | None = None

    def entity(self, name: str) -> EntitySpec | None:
        return next((e for e in self.entities if e.name == name), None)

    def unique_name(self, base: str) -> str:
        names = {e.name for e in self.entities}
        if base not in names:
            return base
        i = 2
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def problems(self) -> list[str]:
        """Everything that would stop the written file from running."""
        out: list[str] = []
        seen: set[str] = set()
        for e in self.entities:
            if not is_identifier(e.name):
                out.append(f"{e.name!r} isn't a valid name (letters, digits and _; no spaces)")
            if e.name in seen:
                out.append(f"two entities are named {e.name!r}")
            seen.add(e.name)
            sensor_names: set[str] = set()
            for s in e.sensors:
                if not is_identifier(s.name) or s.name in sensor_names:
                    out.append(f"{e.name}: sensor name {s.name!r} is invalid or repeated")
                sensor_names.add(s.name)
            for key, val in e.args.items():
                if isinstance(val, dict) and "ref" in val and self.entity(val["ref"]) is None:
                    out.append(f"{e.name}.{key} refers to {val['ref']!r}, which isn't in the scene")
        for n in self.params:
            if not is_identifier(n):
                out.append(f"parameter {n!r} isn't a valid name")
        if self.dt <= 0:
            out.append("the time step must be positive")
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "seed": self.seed,
            "ground": self.ground,
            "params": dict(self.params),
            "entities": [e.to_json() for e in self.entities],
            "randomize": dict(self.randomize),
            "faults": [dict(f) for f in self.faults],
            "diagram": self.diagram,
            "diagram_rate": self.diagram_rate,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SceneSpec:
        return cls(
            dt=float(d.get("dt", 1e-3)),
            seed=int(d.get("seed", 0)),
            ground=bool(d.get("ground", True)),
            params={str(k): float(v) for k, v in d.get("params", {}).items()},
            entities=[EntitySpec.from_json(e) for e in d.get("entities", [])],
            randomize=dict(d.get("randomize", {})),
            faults=[dict(f) for f in d.get("faults", [])],
            diagram=d.get("diagram"),
            diagram_rate=d.get("diagram_rate"),
        )
