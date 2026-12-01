"""Domain randomization (SR-01) and fault injection (SR-02).

Both are declared on the scene and take effect when a run (or RL episode) starts. Each run
draws its samples from a generator seeded by the scene seed, so the same seed gives the same
world and the same faults, byte for byte (NF-06), and a new seed gives new ones (D-149).

Randomization: a target path and a distribution.

    scene.randomize({
        "d*.mass": {"scale": "uniform(0.9, 1.1)"},       # every drone's mass, +-10 %
        "d0.gps.noise_std": "uniform(0.5, 2.0)",          # metres, absolute
        "d0.imu.delay": "choice(0, 0.005, 0.01)",         # sensor delay, seconds
        "d0.camera.mount_rpy": {"offset": "normal(0, 0.01)", "each": True},  # mount jitter
        "world.friction": {"scale": "uniform(0.7, 1.3)"}, # every MuJoCo geom
    })

A path is `<entity>.<attribute>` or `<entity>.<sensor>.<attribute>`; the entity part may be a
glob (`d*`), and each match gets its own draw. `world.friction` / `world.damping` reach the
shared MuJoCo world. Values are absolute, or `scale` (times the nominal value) or `offset`
(added to it). Array attributes get one draw for every element, or one each with `each`.

Faults: a kind, a target, and a window (`start`, `duration`; numbers or distributions), with an
optional `probability` that the fault happens in a run at all.

    scene.fault("gps_outage", "d0.gps", start=10, duration=10)
    scene.fault("rotor_loss", "d1", start="uniform(5, 20)", duration=5, rotor=2, fraction=0.6)

Every fault logs a `fault.<name>` signal (1 while active, else 0), so RI scenarios and test
criteria can find it, and the run's metadata lists what was sampled.
"""

from __future__ import annotations

import fnmatch
import re
import zlib
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from simview.core.distributions import (
    Choice,
    Distribution,
    DistributionError,
    Normal,
    Uniform,
    from_data,
    sample,
    to_data,
)

if TYPE_CHECKING:
    from simview.core.entity import Entity
    from simview.core.scene import Scene
    from simview.core.scheduler import Sim

FAULT_PREFIX = "fault."
WORLD = "world"
SENSOR_FAULTS = ("dropout", "gps_outage", "freeze", "bias", "noise")
ENTITY_FAULTS = ("stuck", "rotor_loss", "command_delay")
FAULT_KINDS = SENSOR_FAULTS + ENTITY_FAULTS
# Options each fault kind takes (beyond kind, target, start, duration, probability, name).
FAULT_OPTIONS: dict[str, dict[str, float | None]] = {
    "dropout": {},
    "gps_outage": {},
    "freeze": {},
    "bias": {"value": None},
    "noise": {"std": None},
    "stuck": {},
    "rotor_loss": {"rotor": 0.0, "fraction": 1.0, "arm": 0.17, "yaw_coeff": 0.016},
    "command_delay": {"delay": None},
}
_SALT = zlib.crc32(b"simview.variation")
# Runtime state, not parameters: overwritten each tick or read once when a run is set up.
# Start states are randomized through `x0` (D-149).
_NOT_PARAMETERS = {"x", "t", "tick", "value", "rate", "mount"}


class VariationError(ValueError):
    """A randomization or fault that can't be applied to this scene."""


# -- randomization -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Randomization:
    """One declared randomization: `path` (entity part may be a glob), a distribution, how
    the draw combines with the nominal value, and whether array elements draw separately."""

    path: str
    dist: float | Distribution
    mode: str = "set"  # "set" | "scale" | "offset"
    each: bool = False

    def to_data(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, self.mode: to_data(self.dist)}
        if self.each:
            out["each"] = True
        return out


def randomization_from_data(path: str, value: Any) -> Randomization:  # noqa: ANN401
    """`value` is a distribution (any data form) for an absolute value, or a table with one of
    `set` / `scale` / `offset` and optionally `each = true`."""
    where = f"randomize {path!r}"
    if isinstance(value, Randomization):
        return value
    mode, each = "set", False
    if isinstance(value, Mapping) and any(k in value for k in ("set", "scale", "offset")):
        modes = [k for k in ("set", "scale", "offset") if k in value]
        extra = sorted(set(value) - {"set", "scale", "offset", "each"})
        if len(modes) != 1 or extra:
            raise VariationError(
                f"{where}: give one of set / scale / offset (and each), got {dict(value)}"
            )
        mode, each = modes[0], bool(value.get("each", False))
        value = value[mode]
    elif isinstance(value, Mapping) and "each" in value:
        each = bool(value["each"])
        value = {k: v for k, v in value.items() if k != "each"}
    try:
        dist = from_data(value, where)
    except DistributionError as exc:
        raise VariationError(str(exc)) from None
    return Randomization(path, dist, mode, each)


def _numeric(value: Any) -> bool:  # noqa: ANN401
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return True
    return isinstance(value, np.ndarray) and value.dtype.kind == "f" and value.size > 0


def _numeric_attrs(obj: object) -> list[str]:
    names = [n for n in vars(obj) if not n.startswith("_") and n not in _NOT_PARAMETERS]
    names += [n for n in ("mount_pos", "mount_rpy", "friction", "damping") if hasattr(type(obj), n)]
    out = []
    for n in sorted(set(names)):
        try:
            if _numeric(getattr(obj, n)):
                out.append(n)
        except Exception:  # noqa: BLE001, S112 - a property that can't be read yet
            continue
    return out


@dataclass
class _Target:
    obj: object
    attr: str
    label: str  # concrete path, e.g. "d1.mass"
    nominal: Any


def _resolve(scene: Scene, path: str) -> list[_Target]:
    parts = path.split(".")
    if len(parts) not in (2, 3) or not all(parts):
        raise VariationError(
            f"randomize {path!r}: use <entity>.<attribute> or <entity>.<sensor>.<attribute>"
        )
    head, attr = parts[0], parts[-1]
    if head == "params" or attr == "params":
        raise VariationError(
            f"randomize {path!r}: scene parameters are set while the scene file runs; sweep them "
            "with params (sv.sweep / [scenario.params]) instead"
        )
    objs: list[tuple[str, object]] = []
    if head == WORLD and len(parts) == 2 and WORLD not in scene.entities:
        if scene.world is None:
            raise VariationError(f"randomize {path!r}: the scene has no MuJoCo world")
        objs = [(WORLD, scene.world)]
    else:
        names = [n for n in scene.entities if fnmatch.fnmatchcase(n, head)]
        if not names:
            known = ", ".join(scene.entities) or "none"
            raise VariationError(
                f"randomize {path!r}: no entity matches {head!r} (entities: {known})"
            )
        for n in names:
            e = scene.entities[n]
            if len(parts) == 3:
                s = e.sensors.get(parts[1])
                if s is None:
                    if fnmatch.translate(head) != head and len(names) > 1:
                        continue  # a glob may match entities without this sensor
                    known = ", ".join(e.sensors) or "none"
                    raise VariationError(
                        f"randomize {path!r}: {n} has no sensor {parts[1]!r} (sensors: {known})"
                    )
                objs.append((f"{n}.{parts[1]}", s))
            else:
                objs.append((n, e))
        if not objs:
            raise VariationError(f"randomize {path!r}: no matching entity has sensor {parts[1]!r}")
    if attr in _NOT_PARAMETERS:
        hint = " (randomize x0 for the start state)" if attr == "x" else ""
        raise VariationError(f"randomize {path!r}: {attr!r} is run state, not a parameter{hint}")
    targets = []
    for label, obj in objs:
        try:
            value = getattr(obj, attr)
        except AttributeError:
            value = None
        if not _numeric(value):
            known = ", ".join(_numeric_attrs(obj)) or "none"
            raise VariationError(
                f"randomize {path!r}: {label} has no numeric attribute {attr!r} "
                f"(numeric attributes: {known})"
            )
        nominal = value.copy() if isinstance(value, np.ndarray) else float(value)
        targets.append(_Target(obj, attr, f"{label}.{attr}", nominal))
    return targets


def describe_targets(scene: Scene) -> dict[str, Any]:
    """What a GUI can offer: each entity's type and numeric attributes, its sensors (type,
    numeric attributes), and the MuJoCo world's, so dialogs list real choices."""
    out: dict[str, Any] = {"entities": []}
    for e in scene.entities.values():
        out["entities"].append(
            {
                "name": e.name,
                "type": type(e).__name__,
                "attributes": _numeric_attrs(e),
                "sensors": [
                    {"name": s.name, "type": type(s).__name__, "attributes": _numeric_attrs(s)}
                    for s in e.sensors.values()
                ],
            }
        )
    if scene.world is not None:
        out["world"] = [a for a in ("friction", "damping") if _numeric(getattr(scene.world, a))]
    out["fault_kinds"] = {"sensor": list(SENSOR_FAULTS), "entity": list(ENTITY_FAULTS)}
    out["fault_options"] = {k: dict(v) for k, v in FAULT_OPTIONS.items()}
    return out


# -- faults --------------------------------------------------------------------------------------
@dataclass
class Fault:
    """One declared fault (SR-02). `start` and `duration` are seconds or distributions;
    `duration=None` lasts to the end of the run. `options` per kind: see `FAULT_OPTIONS`."""

    kind: str
    target: str
    start: float | Distribution = 0.0
    duration: float | Distribution | None = None
    probability: float = 1.0
    name: str = ""
    options: dict[str, Any] = field(default_factory=dict)

    def to_data(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "target": self.target,
            "name": self.name,
            "start": to_data(self.start),
        }
        if self.duration is not None:
            out["duration"] = to_data(self.duration)
        if self.probability != 1.0:
            out["probability"] = self.probability
        out.update(self.options)
        return out


_NAME_OK = re.compile(r"[^A-Za-z0-9_]+")


def default_fault_name(kind: str, target: str) -> str:
    return _NAME_OK.sub("_", f"{kind}_{target}").strip("_")


def fault_from_data(data: Mapping[str, Any], where: str = "fault") -> Fault:
    """A fault from a table: `kind`, `target`, `start`, `duration`, `probability`, `name`, and
    the kind's options (e.g. `rotor`, `fraction` for `rotor_loss`)."""
    data = dict(data)
    for key in ("kind", "target"):
        if key not in data:
            raise VariationError(f"{where}: missing {key!r}")
    kind = str(data.pop("kind"))
    target = str(data.pop("target"))
    if kind not in FAULT_KINDS:
        raise VariationError(
            f"{where}: unknown fault kind {kind!r} (kinds: {', '.join(FAULT_KINDS)})"
        )
    try:
        start = from_data(data.pop("start", 0.0), f"{where}: start")
        dur_raw = data.pop("duration", None)
        duration = None if dur_raw is None else from_data(dur_raw, f"{where}: duration")
    except DistributionError as exc:
        raise VariationError(str(exc)) from None
    probability = float(data.pop("probability", 1.0))
    name = str(data.pop("name", "") or "")
    return make_fault(kind, target, start, duration, probability, name, data, where)


def make_fault(
    kind: str,
    target: str,
    start: Any,  # noqa: ANN401
    duration: Any,  # noqa: ANN401
    probability: float,
    name: str,
    options: Mapping[str, Any],
    where: str = "fault",
) -> Fault:
    if kind not in FAULT_KINDS:
        raise VariationError(
            f"{where}: unknown fault kind {kind!r} (kinds: {', '.join(FAULT_KINDS)})"
        )
    try:
        start = from_data(start, f"{where}: start")
        duration = None if duration is None else from_data(duration, f"{where}: duration")
    except DistributionError as exc:
        raise VariationError(str(exc)) from None
    if not 0.0 <= probability <= 1.0:
        raise VariationError(f"{where}: probability must be in [0, 1], got {probability}")
    allowed = FAULT_OPTIONS[kind]
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        known = ", ".join(allowed) or "none"
        raise VariationError(
            f"{where}: {kind} takes no option {', '.join(unknown)} (options: {known})"
        )
    opts: dict[str, Any] = {}
    for k, default in allowed.items():
        if k in options:
            v = options[k]
            opts[k] = [float(x) for x in v] if isinstance(v, list | tuple) else float(v)
        elif default is None:
            raise VariationError(f"{where}: {kind} needs option {k!r}")
        else:
            opts[k] = default
    if kind == "rotor_loss" and (
        int(opts["rotor"]) != opts["rotor"] or not 0 <= opts["rotor"] <= 3
    ):
        raise VariationError(f"{where}: rotor must be 0, 1, 2 or 3")
    if kind == "rotor_loss" and not 0.0 <= opts["fraction"] <= 1.0:
        raise VariationError(f"{where}: fraction must be in [0, 1]")
    for k in ("std", "delay"):
        if k in opts and opts[k] < 0:
            raise VariationError(f"{where}: {k} must be >= 0")
    name = name or default_fault_name(kind, target)
    if not name.isidentifier():
        raise VariationError(f"{where}: fault name {name!r} must be an identifier")
    return Fault(kind, target, start, duration, float(probability), name, opts)


# -- the scene's declarations ------------------------------------------------------------------
class Variations:
    """Everything a scene declares for SR-01 / SR-02; `scene.variations`."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.randomizations: list[Randomization] = []
        self.faults: list[Fault] = []
        self._targets: list[list[_Target]] = []

    def __bool__(self) -> bool:
        return bool(self.randomizations or self.faults)

    def randomize(self, spec: Mapping[str, Any]) -> None:
        for path, value in spec.items():
            r = randomization_from_data(str(path), value)
            targets = _resolve(self.scene, r.path)
            if r.mode == "scale" and any(np.any(np.asarray(t.nominal) == 0) for t in targets):
                zero = next(t.label for t in targets if np.any(np.asarray(t.nominal) == 0))
                raise VariationError(
                    f"randomize {r.path!r}: {zero} is 0, so scaling does nothing; use offset"
                )
            self.randomizations.append(r)
            self._targets.append(targets)

    def add_fault(self, fault: Fault) -> Fault:
        if any(f.name == fault.name for f in self.faults):
            raise VariationError(f"a fault named {fault.name!r} already exists; pass name=")
        self._check_target(fault)
        self.faults.append(fault)
        channel = FAULT_PREFIX + fault.name
        self.scene.channels[channel] = lambda sim, n=fault.name: sim.fault_state(n)
        self.scene.channel_units[channel] = ""
        return fault

    def _check_target(self, f: Fault) -> None:
        where = f"fault {f.name!r}"
        parts = f.target.split(".")
        scene = self.scene
        if f.kind in SENSOR_FAULTS:
            if len(parts) != 2 or parts[0] not in scene.entities:
                raise VariationError(f"{where}: target must be <entity>.<sensor>, got {f.target!r}")
            sensor = scene.entities[parts[0]].sensors.get(parts[1])
            if sensor is None:
                known = ", ".join(scene.entities[parts[0]].sensors) or "none"
                raise VariationError(
                    f"{where}: {parts[0]} has no sensor {parts[1]!r} (sensors: {known})"
                )
            if f.kind == "gps_outage" and type(sensor).__name__ != "GPS":
                raise VariationError(
                    f"{where}: gps_outage needs a GPS sensor, "
                    f"{f.target} is a {type(sensor).__name__}"
                )
            if f.kind == "bias":
                n = len(sensor.fields)
                v = f.options["value"]
                if isinstance(v, list) and len(v) != n:
                    raise VariationError(f"{where}: bias value needs 1 or {n} numbers")
        else:
            if len(parts) != 1 or f.target not in scene.entities:
                known = ", ".join(scene.entities) or "none"
                raise VariationError(f"{where}: target must be an entity (entities: {known})")
            e = scene.entities[f.target]
            if f.kind == "rotor_loss" and type(e).__name__ != "Quadrotor":
                raise VariationError(
                    f"{where}: rotor_loss needs a Quadrotor, {f.target} is a {type(e).__name__}"
                )

    def restore(self, randomizations: list[Randomization], faults: list[Fault]) -> None:
        """Go back to an earlier list (drop what a failed `add_variations` added)."""
        n = len(randomizations)
        self.randomizations, self._targets = list(randomizations), self._targets[:n]
        keep = {f.name for f in faults}
        for f in self.faults:
            if f.name not in keep:
                self.scene.channels.pop(FAULT_PREFIX + f.name, None)
                self.scene.channel_units.pop(FAULT_PREFIX + f.name, None)
        self.faults = list(faults)

    def to_data(self) -> dict[str, Any]:
        return {
            "randomize": [r.to_data() for r in self.randomizations],
            "faults": [f.to_data() for f in self.faults],
        }

    # -- run start ---------------------------------------------------------------------------
    def apply(self, sim: Sim) -> RunVariations:
        """Restore nominal values, then draw this run's values and fault windows."""
        rng = np.random.Generator(np.random.PCG64([sim.scene.seed & 0xFFFFFFFFFFFFFFFF, _SALT]))
        for targets in self._targets:
            for t in targets:
                _set(t, t.nominal.copy() if isinstance(t.nominal, np.ndarray) else t.nominal)
        sampled: dict[str, Any] = {}
        for r, targets in zip(self.randomizations, self._targets, strict=True):
            for t in targets:
                value = _draw(r, t, rng)
                _set(t, value)
                sampled[t.label] = value.tolist() if isinstance(value, np.ndarray) else value
        windows = []
        for f in self.faults:
            occurs = f.probability >= 1.0 or float(rng.random()) < f.probability
            start = max(0.0, sample(f.start, rng))
            dur = None if f.duration is None else max(0.0, sample(f.duration, rng))
            windows.append(_Window(f, occurs, start, dur, sim))
        return RunVariations(sampled, windows)


def _draw(r: Randomization, t: _Target, rng: np.random.Generator) -> Any:  # noqa: ANN401
    nominal = t.nominal
    if isinstance(nominal, np.ndarray):
        n = nominal.size
        draws = (
            np.array([sample(r.dist, rng) for _ in range(n)])
            if r.each
            else np.full(n, sample(r.dist, rng))
        )
        draws = draws.reshape(nominal.shape)
        if r.mode == "scale":
            return nominal * draws
        if r.mode == "offset":
            return nominal + draws
        return draws
    v = sample(r.dist, rng)
    if r.mode == "scale":
        return nominal * v
    if r.mode == "offset":
        return nominal + v
    return v


def _set(t: _Target, value: Any) -> None:  # noqa: ANN401
    if isinstance(t.nominal, np.ndarray):
        setattr(t.obj, t.attr, np.array(value, dtype=np.float64))
    else:
        setattr(t.obj, t.attr, float(value))


# -- one run's faults ----------------------------------------------------------------------------
class _Window:
    def __init__(
        self, fault: Fault, occurs: bool, start: float, duration: float | None, sim: Sim
    ) -> None:
        self.fault = fault
        self.occurs = occurs
        self.start = start
        self.end = None if duration is None else start + duration
        dt = sim.dt
        self.k0 = round(start / dt)
        self.k1 = None if self.end is None else round(self.end / dt)
        self.rng = np.random.Generator(
            np.random.PCG64([sim.scene.seed & 0xFFFFFFFFFFFFFFFF, zlib.crc32(fault.name.encode())])
        )
        self.held: Any = None  # freeze / stuck: the value at onset

    def active(self, tick: int) -> bool:
        return self.occurs and tick >= self.k0 and (self.k1 is None or tick < self.k1)

    def record(self) -> dict[str, Any]:
        return {
            "name": self.fault.name,
            "kind": self.fault.kind,
            "target": self.fault.target,
            "occurs": self.occurs,
            "start": self.start,
            "end": self.end,
        }


class RunVariations:
    """A run's sampled values and fault windows, applied by the scheduler each tick."""

    def __init__(self, sampled: dict[str, Any], windows: list[_Window]) -> None:
        self.sampled = sampled
        self.windows = windows
        self.by_name = {w.fault.name: w for w in windows}
        self.sensor_faults: dict[int, list[_Window]] = {}
        self.entity_faults: dict[str, list[_Window]] = {}
        self.inputs: dict[str, _InputFilter] = {}

    @classmethod
    def empty(cls, sim: Sim) -> RunVariations:
        out = cls({}, [])
        out.bind(sim)
        return out

    def bind(self, sim: Sim) -> None:
        """Index the faults by sensor and entity once everything has reset."""
        scene = sim.scene
        windows = self.windows
        self.sensor_faults = {}
        self.entity_faults = {}
        for w in windows:
            if w.fault.kind in SENSOR_FAULTS:
                ename, sname = w.fault.target.split(".")
                s = scene.entities[ename].sensors[sname]
                self.sensor_faults.setdefault(id(s), []).append(w)
            else:
                self.entity_faults.setdefault(w.fault.target, []).append(w)
        # Entities whose input the scheduler must filter: input delay or an entity fault.
        self.inputs = {}
        for e in scene.entities.values():
            delay = float(getattr(e, "input_delay", 0.0) or 0.0)
            if delay < 0:
                raise ValueError(f"{e.name}: input_delay must be >= 0, got {delay}")
            faults = self.entity_faults.get(e.name, [])
            if delay > 0 or faults:
                self.inputs[e.name] = _InputFilter(e, delay, faults, sim.dt)

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.sampled:
            out["randomized"] = self.sampled
        if self.windows:
            out["faults"] = [w.record() for w in self.windows]
        return out

    def state(self, name: str, tick: int) -> float:
        return 1.0 if self.by_name[name].active(tick) else 0.0

    # -- sensors -----------------------------------------------------------------------------
    def after_sample(self, sensor: Any, before: tuple[np.ndarray, float, int], tick: int) -> None:  # noqa: ANN401
        """Apply the sensor's active faults to the measurement it just took."""
        for w in self.sensor_faults.get(id(sensor), ()):
            if sensor.tick != tick:
                return  # no fresh measurement this tick (e.g. a delayed sensor still filling)
            if not w.active(tick):
                w.held = None
                continue
            kind, opts = w.fault.kind, w.fault.options
            if kind in ("dropout", "gps_outage"):
                sensor.value, sensor.t, sensor.tick = before
                return  # no measurement at all: later faults have nothing to act on
            if kind == "freeze":
                if w.held is None:
                    w.held = before[0].copy()
                sensor.value = w.held.copy()
            elif kind == "bias":
                sensor.value = sensor.value + np.asarray(opts["value"], dtype=np.float64)
            elif kind == "noise":
                sensor.value = sensor.value + opts["std"] * w.rng.standard_normal(len(sensor.value))

    # -- inputs ------------------------------------------------------------------------------
    def before_advance(self, tick: int) -> None:
        for f in self.inputs.values():
            f.apply(tick)

    def after_advance(self) -> None:
        for f in self.inputs.values():
            f.restore()


class _InputFilter:
    """Delays an entity's input and applies its actuator faults for one tick of `advance`."""

    def __init__(self, entity: Entity, delay: float, faults: list[_Window], dt: float) -> None:
        self.e = entity
        self.dt = dt
        self.base_k = round(delay / dt)
        self.faults = faults
        extra = max(
            [
                round(w.fault.options.get("delay", 0.0) / dt)
                for w in faults
                if w.fault.kind == "command_delay"
            ]
            or [0]
        )
        self.history: deque[np.ndarray] = deque(maxlen=self.base_k + extra + 1)
        self.initial = np.asarray(entity.u, dtype=np.float64).copy()
        self.commanded = self.initial

    def apply(self, tick: int) -> None:
        cmd = np.asarray(self.e.u, dtype=np.float64)
        self.commanded = cmd
        self.history.append(cmd.copy())
        k = self.base_k
        for w in self.faults:
            if w.fault.kind == "command_delay" and w.active(tick):
                k += round(w.fault.options["delay"] / self.dt)
        u = self.history[-1 - k] if len(self.history) > k else self.initial
        for w in self.faults:
            kind = w.fault.kind
            if kind == "command_delay":
                continue
            if not w.active(tick):
                w.held = None
                continue
            if kind == "stuck":
                if w.held is None:
                    w.held = u.copy()
                u = w.held
            elif kind == "rotor_loss":
                self.e.disturbance = _rotor_loss(self.e, u, w.fault.options)
        self.e.u = u

    def restore(self) -> None:
        self.e.u = self.commanded
        if getattr(self.e, "disturbance", None) is not None:
            self.e.disturbance = None


def _rotor_loss(
    e: Any,  # noqa: ANN401
    u: np.ndarray,
    opts: Mapping[str, float],
) -> tuple[float, float, float, float] | None:
    """One rotor of an X quadrotor gives `fraction` less thrust (D-150). The model takes
    collective thrust and body torques, so the lost rotor thrust comes off the collective and
    its moment arm and drag torque act as a disturbance torque, applied after the input
    limits (the airframe feels it whatever the controller asks for)."""
    if len(u) == 0:
        return None
    thrust, _ = e.inputs(u)
    lost = opts["fraction"] * thrust / 4.0
    i = int(opts["rotor"])
    # X layout: rotor 0 front-right, 1 back-left, 2 front-left, 3 back-right (PX4 order);
    # 0 and 1 spin counter-clockwise.
    sx, sy = ((1, -1), (-1, 1), (1, 1), (-1, -1))[i]
    spin = (1.0, 1.0, -1.0, -1.0)[i]
    a = opts["arm"] / np.sqrt(2.0)
    # Losing upward force at (x, y) adds torque -(r x F): tau_x = -y*lost, tau_y = x*lost.
    return (-lost, -(sy * a) * lost, (sx * a) * lost, -spin * opts["yaw_coeff"] * lost)


__all__ = [
    "FAULT_KINDS",
    "Choice",
    "Fault",
    "Normal",
    "Randomization",
    "Uniform",
    "VariationError",
    "Variations",
    "fault_from_data",
    "randomization_from_data",
]
