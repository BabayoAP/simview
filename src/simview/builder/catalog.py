"""What the builder can add: entity and sensor types, with the options each one takes.

Options come from the constructors' own signatures, so a toolbox that registers an entity
shows up here with its parameters and no extra work. Types that need arguments a form can't
give (a path object, a callable) are left out."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Field:
    name: str
    kind: str  # "float" | "int" | "bool" | "str" | "vec" | "ref"
    default: Any = None
    size: int = 0  # vec length
    ref_type: str = ""  # for "ref": entity type name it must be ("" = any entity)
    optional: bool = False  # None is a valid value
    required: bool = False


@dataclass(frozen=True)
class TypeInfo:
    kind: str  # "entity" | "shape" | "sensor"
    name: str
    toolbox: str
    module: str  # import path of the class ("" for shapes)
    doc: str
    fields: tuple[Field, ...] = field(default_factory=tuple)
    supported: bool = True


def _vec(v: Any) -> list[float] | None:  # noqa: ANN401
    if isinstance(v, str | bytes) or not hasattr(v, "__len__"):
        return None
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return None


def _fields_of(cls: type) -> tuple[tuple[Field, ...], bool]:
    """(fields, supported): `supported` is False if a required argument can't be a form field."""
    out: list[Field] = []
    supported = True
    for p in inspect.signature(cls.__init__).parameters.values():
        if p.name in ("self", "name") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = str(p.annotation)
        d = p.default
        if d is p.empty:
            supported = False
            continue
        if isinstance(d, bool):
            out.append(Field(p.name, "bool", d))
        elif isinstance(d, int | np.integer):
            out.append(Field(p.name, "int", int(d)))
        elif isinstance(d, float | np.floating):
            out.append(Field(p.name, "float", float(d)))
        elif isinstance(d, str):
            out.append(Field(p.name, "str", d))
        elif (v := _vec(d)) is not None:
            out.append(Field(p.name, "vec", v, size=len(v)))
        elif d is None and "float" in ann:
            out.append(Field(p.name, "float", None, optional=True))
        elif d is None and "Entity" in ann:
            out.append(Field(p.name, "ref", None, optional=True))
        elif d is None and ann.replace(" | None", "").isidentifier() and ann[0].isupper():
            out.append(
                Field(p.name, "ref", None, ref_type=ann.replace(" | None", ""), optional=True)
            )
    return tuple(out), supported


def _info(kind: str, cls: type, toolbox: str) -> TypeInfo:
    fields, supported = _fields_of(cls)
    doc = (inspect.getdoc(cls) or "").strip().splitlines()
    return TypeInfo(
        kind, cls.__name__, toolbox, f"{cls.__module__}:{cls.__name__}",
        doc[0] if doc else "", fields, supported,
    )  # fmt: skip


_XYZ = (0.0, 0.0, 0.0)
_RGBA = Field("rgba", "vec", None, size=4, optional=True)
_COMMON = (
    Field("pos", "vec", _XYZ, size=3),
    Field("mass", "float", None, optional=True),
    Field("static", "bool", False),
    Field("friction", "float", None, optional=True),
    _RGBA,
)
SHAPES: tuple[TypeInfo, ...] = (
    TypeInfo("shape", "box", "scene", "", "A box with full edge lengths (x, y, z).",
             (Field("size", "vec", [1.0, 1.0, 1.0], size=3, required=True), *_COMMON)),
    TypeInfo("shape", "sphere", "scene", "", "A sphere.",
             (Field("diameter", "float", 1.0, required=True), *_COMMON)),
    TypeInfo("shape", "cylinder", "scene", "", "A cylinder, axis along z.",
             (Field("diameter", "float", 1.0, required=True),
              Field("length", "float", 1.0, required=True), *_COMMON)),
)  # fmt: skip

_SENSORS = ("GPS", "IMU", "Lidar", "Seeker")


def entity_catalog() -> list[TypeInfo]:
    """Shapes, then every registered entity type a form can fill in (robots are loaded from
    files, so they're added with `scene.add_robot`, not here)."""
    from simview.toolboxes import registry

    out = list(SHAPES)
    for name, cls in registry.entity_types().items():
        if name == "Robot":
            continue
        info = _info("entity", cls, _toolbox_of(cls))
        if info.supported:
            out.append(info)
    return out


def sensor_catalog() -> list[TypeInfo]:
    import simview.sensors as sensors
    from simview.toolboxes import registry

    out: list[TypeInfo] = []
    for name in _SENSORS:
        cls = getattr(sensors, name)
        out.append(_info("sensor", cls, "sensors"))
    for name, cls in registry.sensor_types().items():
        info = _info("sensor", cls, _toolbox_of(cls))
        if info.supported and name not in _SENSORS:
            out.append(info)
    return [i for i in out if i.supported]


def _toolbox_of(cls: type) -> str:
    parts = cls.__module__.split(".")
    if "toolboxes" in parts:
        return parts[parts.index("toolboxes") + 1]
    return parts[0]
