"""The scene: what gets simulated (SC-04). Built the same way from a script or the GUI."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from simview.core.entity import Entity
from simview.core.params import PREFIX, Params, Value
from simview.core.variation import Fault, Variations, fault_from_data, make_fault

if TYPE_CHECKING:
    import numpy as np

    from simview.core.draw import DrawList
    from simview.core.scheduler import Sim
    from simview.physics.mujoco_world import Robot, ServoKind
    from simview.physics.world import Body, World

DT_MIN = 1e-4  # 0.1 ms (SE-01)
DT_MAX = 1e-1  # 100 ms
DT_DEFAULT = 1e-3

E = TypeVar("E", bound=Entity)
LogFn = Callable[["Sim"], float]
# fn(t, state, ctx): `state` is the scene (entities by name), `ctx` the controller context.
# It may return {entity_name: u} to set those entities' inputs (RB-06, PRD §8.3).
ControllerFn = Callable[[float, "Scene", "Context"], "Mapping[str, Any] | None"]


@dataclass
class Context:
    """What a controller gets besides time and state."""

    sim: Sim
    dt: float  # the controller's own period

    @property
    def draw(self) -> DrawList:
        """Debug draws shown in the viewport (VP-07); they last one tick unless persist=True."""
        return self.sim.draw

    @property
    def rng(self) -> np.random.Generator:
        return self.sim.rng

    @property
    def tick(self) -> int:
        return self.sim.tick

    @property
    def params(self) -> Params:
        """Live parameters (SC-05): read them here every call, the console can change them."""
        return self.sim.params

    @property
    def streams(self) -> dict[str, Any]:
        """Perception streams by name (VW-02): rig cameras and pipeline outputs."""
        return self.sim.streams

    @property
    def action(self) -> Any:
        """The RL policy's latest action (ML-01), or None when the scene isn't run as an env."""
        return self.sim.action

    @property
    def models(self) -> dict[str, Any]:
        """Attached models' newest outputs by name (ML-05), see `Scene.attach_model`."""
        return self.sim.models


@dataclass
class Target:
    """A pose the viewport's gizmo can drag (VP-10), e.g. an IK goal. Read `target.pose` (4x4)
    from a controller; a drag in the UI replaces it. Not physical and not logged."""

    name: str
    pose: np.ndarray


@dataclass
class Visual:
    """A mesh file (STL, OBJ, or GLB/glTF) shown in the viewport but not simulated (VP-01)."""

    name: str
    path: Path
    pose: np.ndarray
    scale: float
    color: str | None


@dataclass
class TrailStyle:
    """VP-04: how long (seconds of sim time) and in what color an entity's trail is drawn."""

    seconds: float
    color: str | None


@dataclass
class Controller:
    fn: ControllerFn
    rate: float | None  # Hz; None runs every tick


class Scene:
    def __init__(self, dt: float = DT_DEFAULT, seed: int = 0) -> None:
        if not DT_MIN <= dt <= DT_MAX:
            raise ValueError(f"dt must be between {DT_MIN} and {DT_MAX} s, got {dt}")
        self.dt = float(dt)
        self.seed = int(seed)
        self.entities: dict[str, Entity] = {}
        self.channels: dict[str, LogFn] = {}
        self.channel_units: dict[str, str] = {}
        self.controllers: list[Controller] = []
        self.world: World | None = None  # the shared MuJoCo world, made on first use (RB-01)
        self.targets: dict[str, Target] = {}
        self.visuals: dict[str, Visual] = {}  # VP-01: mesh files drawn but not simulated
        self.trails: dict[str, TrailStyle] = {}  # VP-04: per-entity trail settings
        self.file: Path | None = None  # the scene file it was loaded from (RI-01), if any
        # SC-05: live parameters; scalars are logged as `params.<name>` channels.
        self.params = Params(on_declare=self._param_declared)
        self.diagrams: dict[str, Any] = {}  # BD-04/05: name -> blocks.runtime.DiagramRun
        self.metrics: dict[str, Callable[[Any], float]] = {}  # SE-08: name -> fn(run)
        self.task: dict[str, Any] | None = None  # ML-01: the scene's RL task, see rl_task()
        self.pipelines: list[Any] = []  # VW-04: perception pipelines, see add_pipeline()
        self.variations = Variations(self)  # SR-01 / SR-02: see randomize() and fault()
        self.models: dict[str, Any] = {}  # ML-05: name -> core.models.ModelRun

    def _param_declared(self, name: str, value: Value) -> None:
        if isinstance(value, float):
            channel = PREFIX + name
            self.channels[channel] = lambda sim, n=name: float(sim.params[n])
            self.channel_units[channel] = ""

    def metric(self, name: str, fn: Callable[[Any], float]) -> None:
        """Declare a per-run result (SE-08): `fn(run)` gets the finished `Run` and returns a
        number, e.g. `scene.metric("delivery_time", lambda run: run["d0_delivered"][-1])`.
        Monte Carlo sweeps collect every declared metric into their results table."""
        if not name.isidentifier():
            raise ValueError(f"metric name {name!r} must be an identifier")
        if name in self.metrics:
            raise ValueError(f"metric {name!r} is already declared")
        self.metrics[name] = fn

    def rl_task(self, **spec: Any) -> None:
        """Declare how this scene runs as a Gymnasium env (ML-01), so `sv.make_env(path)` needs
        nothing else. Takes the keyword arguments of `simview.rl.make_env`: `obs_fn`,
        `reward_fn`, `done_fn`, `action_space`, and optionally `observation_space`, `act_fn`,
        `rate`, `max_time`, `reset_fn`, `success_fn`."""
        from simview.rl.spec import TASK_KEYS

        unknown = sorted(set(spec) - TASK_KEYS)
        if unknown:
            raise TypeError(f"rl_task() got unknown arguments: {', '.join(unknown)}")
        self.task = spec

    def randomize(self, spec: Mapping[str, Any]) -> None:
        """Domain randomization (SR-01): each run draws these values from its seed.

            scene.randomize({
                "d*.mass": {"scale": "uniform(0.9, 1.1)"},  # each drone, +-10 %
                "d0.gps.noise_std": "uniform(0.5, 2.0)",     # absolute
                "d0.imu.delay": "choice(0, 0.005, 0.01)",    # sensor delay (s)
                "d0.input_delay": "uniform(0, 0.02)",        # actuator delay (s)
            })

        Paths are `<entity>.<attribute>` or `<entity>.<sensor>.<attribute>` (the entity part
        may be a glob), or `world.friction` / `world.damping`. A value is a number or a
        distribution (`sv.Uniform(...)`, `{"uniform": [a, b]}`, `"uniform(a, b)"`), or a table
        with `set`, `scale` (times nominal) or `offset` (plus nominal), and `each = True` for a
        separate draw per array element. Call it after the targets exist."""
        self.variations.randomize(spec)

    def fault(
        self,
        kind: str,
        target: str,
        *,
        start: Any = 0.0,  # noqa: ANN401 - seconds or a distribution
        duration: Any = None,  # noqa: ANN401
        probability: float = 1.0,
        name: str = "",
        **options: Any,
    ) -> Fault:
        """Fault injection (SR-02). Sensor faults (target `<entity>.<sensor>`): `dropout`,
        `gps_outage` (no measurements), `freeze` (stuck reading), `bias` (`value=`), `noise`
        (`std=`). Entity faults (target `<entity>`): `stuck` (input held), `rotor_loss`
        (Quadrotor; `rotor=0..3`, `fraction=1.0`), `command_delay` (`delay=` s).

        `start` / `duration` are seconds or distributions (`duration=None`: to the end), and
        `probability` is the chance the fault happens in a run. The run logs `fault.<name>`
        (1 while active); `name` defaults to `<kind>_<target>`."""
        f = make_fault(kind, target, start, duration, probability, name, options, f"fault {kind!r}")
        return self.variations.add_fault(f)

    def add_variations(
        self,
        randomize: Mapping[str, Any] | None = None,
        faults: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Randomizations and faults as plain data (from TOML, JSON, the CLI or the GUI)."""
        if randomize:
            self.randomize(randomize)
        for i, f in enumerate(faults):
            self.variations.add_fault(fault_from_data(f, f"fault {i + 1}"))

    def physics(self) -> World:
        """The scene's MuJoCo world (created on first use, so ODE-only scenes never load it)."""
        if self.world is None:
            from simview.physics.world import World

            self.world = World()
        return self.world

    def add_entity(self, entity: E) -> E:
        if entity.name in self.entities:
            raise ValueError(f"an entity named {entity.name!r} already exists; pass name=")
        world = getattr(entity, "world", None)
        if world is not None and world is not self.world:
            # A MuJoCo entity made on its own moves into the scene's shared world.
            world.members.remove(entity)
            self.physics().adopt(entity)
        self.entities[entity.name] = entity
        entity.scene = self
        for sensor in entity.sensors.values():
            self._add_sensor(sensor)
        return entity

    def _add_sensor(self, sensor: Any) -> None:
        """Check a sensor's rate and log its fields as `<entity>.<sensor>.<field>` (SN-01)."""
        ticks = 1.0 / (sensor.rate * self.dt)
        if abs(ticks - round(ticks)) > 1e-9 or round(ticks) < 1:
            raise ValueError(
                f"{sensor.entity.name}.{sensor.name}: rate {sensor.rate} Hz must divide "
                f"1/dt = {1 / self.dt:g} Hz"
            )
        for i, f in enumerate(sensor.fields):
            channel = f"{sensor.entity.name}.{sensor.name}.{f}"
            self.channels[channel] = lambda sim, s=sensor, i=i: float(s.value[i])
            self.channel_units[channel] = sensor.units.get(f, "")

    def sensors(self) -> list[Any]:
        """Every attached sensor, in entity order."""
        return [s for e in self.entities.values() for s in e.sensors.values()]

    def attach_shape(
        self,
        entity: str | Entity,
        shape: str,
        size: Sequence[float],
        *,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        rgba: Sequence[float] | None = None,
    ) -> None:
        """Give a custom-model entity a solid that follows its `pose()` in the MuJoCo world
        (D-090), so lidar and cameras see it and the viewport draws it. `shape` and `size` are
        as in `add_box` etc. (full sizes in metres); `pos`/`quat` place it in the entity's
        frame. It's kinematic: it pushes free objects but nothing pushes it."""
        from simview.physics.world import Shape, _half_size

        e = self.entities[entity] if isinstance(entity, str) else entity
        if self.entities.get(e.name) is not e:
            raise ValueError(f"add {e.name!r} to the scene before giving it a shape")
        if getattr(e, "world", None) is not None:
            raise ValueError(f"{e.name} is already in the MuJoCo world")
        item = Shape(
            name=e.name,
            shape=shape,
            size=_half_size(shape, size),
            pos=[float(v) for v in pos],
            quat=[float(v) for v in quat],
            friction=[1.0, 0.005, 0.0001],
            rgba=None if rgba is None else [float(v) for v in rgba],
        )
        self.physics().add_proxy(e, item)

    # -- MuJoCo world (RB-01..RB-05) ---------------------------------------------------------
    def add_robot(
        self,
        path: str | Path | None = None,
        *,
        name: str | None = None,
        mjcf: str | None = None,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mount: tuple[str, str] | None = None,
        servos: ServoKind | None = None,
        kp: float | Mapping[str, float] = 1000.0,
        kv: float | Mapping[str, float] = 100.0,
        gravity_compensation: bool = False,
        frame: str | None = None,
    ) -> Robot:
        """Add a robot: a URDF/MJCF file, a bundled or library name ("ur5", "panda"), or `mjcf=`.

        `pos`/`quat` (w, x, y, z) place the base; `mount=(robot, body_or_site)` attaches it to
        another robot instead. `servos="position"` (or "velocity") adds a servo to every joint
        without an actuator, with gains `kp`/`kv` (one value, or a dict by joint name).
        `gravity_compensation=True` cancels gravity on the robot's links, as an arm's own
        controller would. `frame` is the default frame for FK/IK (e.g. "tool0").
        """
        from simview.physics.mujoco_world import Robot  # MuJoCo loads only when a robot is used

        robot = Robot(
            path,
            name=name,
            mjcf=mjcf,
            pos=pos,
            quat=quat,
            mount=mount,
            servos=servos,
            kp=kp,
            kv=kv,
            gravity_compensation=gravity_compensation,
            frame=frame,
            world=None if mount is None else self.physics(),
        )
        return self.add_entity(robot)

    def add_ground(self, friction: float | Sequence[float] | None = None) -> None:
        """An infinite ground plane at z = 0."""
        self.physics().add_ground(friction)

    def _add_shape(
        self,
        shape: str,
        name: str,
        size: Sequence[float],
        pos: Sequence[float],
        quat: Sequence[float],
        mass: float | None,
        static: bool,
        friction: float | Sequence[float] | None,
        rgba: Sequence[float] | None,
    ) -> Body | None:
        from simview.physics.world import Shape, _friction, _half_size

        if static == (mass is not None):
            raise ValueError(f"{name}: give mass= for a free object, or static=True, not both")
        if mass is not None and mass <= 0:
            raise ValueError(f"{name}: mass must be positive")
        if name in self.entities:
            raise ValueError(f"an entity named {name!r} already exists")
        item = Shape(
            name=name,
            shape=shape,
            size=_half_size(shape, size),
            pos=[float(v) for v in pos],
            quat=[float(v) for v in quat],
            friction=_friction(friction),
            rgba=None if rgba is None else [float(v) for v in rgba],
            mass=None if static else float(mass),  # type: ignore[arg-type]
        )
        body = self.physics().add_shape(item)
        if body is not None:
            self.entities[name] = body
        return body

    def add_box(
        self,
        name: str,
        size: Sequence[float],
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mass: float | None = None,
        static: bool = False,
        friction: float | Sequence[float] | None = None,
        rgba: Sequence[float] | None = None,
    ) -> Body | None:
        """A box with full edge lengths `size` (x, y, z) in metres (RB-02).

        Free with `mass=` (kg): an entity whose pose and velocity are logged. `static=True`
        makes it fixed geometry (returns None). `friction` is MuJoCo's sliding coefficient (or
        all three of sliding, torsional, rolling).
        """
        return self._add_shape("box", name, size, pos, quat, mass, static, friction, rgba)

    def add_sphere(
        self,
        name: str,
        diameter: float,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        mass: float | None = None,
        static: bool = False,
        friction: float | Sequence[float] | None = None,
        rgba: Sequence[float] | None = None,
    ) -> Body | None:
        return self._add_shape(
            "sphere", name, [diameter], pos, (1, 0, 0, 0), mass, static, friction, rgba
        )

    def add_cylinder(
        self,
        name: str,
        diameter: float,
        length: float,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mass: float | None = None,
        static: bool = False,
        friction: float | Sequence[float] | None = None,
        rgba: Sequence[float] | None = None,
    ) -> Body | None:
        """Axis along the body's z; `length` is the full height."""
        return self._add_shape(
            "cylinder", name, [diameter, length], pos, quat, mass, static, friction, rgba
        )

    def add_capsule(
        self,
        name: str,
        diameter: float,
        length: float,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mass: float | None = None,
        static: bool = False,
        friction: float | Sequence[float] | None = None,
        rgba: Sequence[float] | None = None,
    ) -> Body | None:
        """Axis along the body's z; `length` is between the centers of the end caps."""
        return self._add_shape(
            "capsule", name, [diameter, length], pos, quat, mass, static, friction, rgba
        )

    def add_visual(
        self,
        name: str,
        path: str | Path,
        pose: Sequence[Sequence[float]] | None = None,
        *,
        scale: float = 1.0,
        color: str | None = None,
    ) -> Visual:
        """Show a mesh file (STL, OBJ, GLB/glTF) at a 4x4 `pose`; it has no physics (VP-01).

        For a simulated mesh, put it in a robot's URDF/MJCF instead. `color` is a theme token
        or color name; without one, GLB files keep their own colors."""
        import numpy as np

        file = Path(path).resolve()
        if not file.is_file():
            raise FileNotFoundError(f"no mesh file at {path}")
        if file.suffix.lower() not in (".stl", ".obj", ".glb", ".gltf", ".ply"):
            raise ValueError(f"{file.name}: visuals can be STL, OBJ, GLB/glTF, or PLY")
        if name in self.visuals:
            raise ValueError(f"a visual named {name!r} already exists")
        matrix = np.eye(4) if pose is None else np.array(pose, dtype=np.float64)
        visual = Visual(name, file, matrix, float(scale), color)
        self.visuals[name] = visual
        return visual

    def trail(self, entity: str, seconds: float = 5.0, color: str | None = None) -> None:
        """VP-04: set an entity's trail length (seconds of sim time; 0 hides it) and color."""
        if seconds < 0:
            raise ValueError("trail length must be >= 0 seconds")
        self.trails[entity] = TrailStyle(float(seconds), color)

    def add_target(self, name: str, pose: Sequence[Sequence[float]] | None = None) -> Target:
        """A draggable pose (VP-10): `pose` is a 4x4 transform (default: identity at the origin)."""
        import numpy as np

        if name in self.targets or not name or "/" in name or "." in name:
            raise ValueError(f"target name {name!r} is taken or has '/' or '.'")
        matrix = np.eye(4) if pose is None else np.array(pose, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"a target pose is a 4x4 transform, got shape {matrix.shape}")
        target = Target(name, matrix)
        self.targets[name] = target
        return target

    # -- controllers (RB-06) -------------------------------------------------------------------
    def controller(self, rate: float | None = None) -> Callable[[ControllerFn], ControllerFn]:
        """Decorator: run `fn(t, state, ctx)` at `rate` Hz during a run (every tick if None).

        The rate must divide the physics rate (1/dt) exactly. A returned dict `{entity: u}`
        sets those entities' inputs.
        """
        if rate is not None:
            ticks = 1.0 / (rate * self.dt)
            if rate <= 0 or abs(ticks - round(ticks)) > 1e-9 or round(ticks) < 1:
                raise ValueError(f"controller rate {rate} Hz must divide 1/dt = {1 / self.dt} Hz")

        def register(fn: ControllerFn) -> ControllerFn:
            self.controllers.append(Controller(fn, rate))
            return fn

        return register

    def add_diagram(
        self,
        diagram: Any,
        *,
        name: str | None = None,
        rate: float | None = None,
        integrator: str = "rk4",
    ) -> Any:
        """Run a block diagram (a `.svd` file or a `simview.blocks.Diagram`) in this scene, at
        `rate` Hz (every tick if None). Add the entities it reads or drives first. A relative
        path is relative to the scene file."""
        import sys

        from simview.blocks.graph import Diagram
        from simview.blocks.runtime import DiagramRun

        if not isinstance(diagram, Diagram):
            path = Path(diagram)
            if not path.is_absolute():
                caller = sys._getframe(1).f_globals.get("__file__")
                if caller:
                    path = Path(caller).resolve().parent / path
            diagram = Diagram.load(path)
        name = name or diagram.name
        if name in self.diagrams or name in self.entities or "." in name:
            raise ValueError(f"diagram name {name!r} is taken (or contains '.'); pass name=")
        if rate is not None:
            self.controller(rate)  # validates the rate
        base = diagram.path.parent if diagram.path is not None else None
        run = DiagramRun(self, diagram, name, rate, integrator, base)  # type: ignore[arg-type]
        self.diagrams[name] = run
        return run

    def add_pipeline(self, pipeline: Any) -> Any:  # noqa: ANN401 - a perception.Pipeline
        """Run a perception pipeline (VW-04) in this scene: it steps inside the tick, right
        after sensors sample, at its own rate. Its outputs read as `ctx.streams[...]`."""
        if pipeline.rate is not None:
            self.controller(pipeline.rate)  # validates the rate
        if any(p is pipeline or p.name == pipeline.name for p in self.pipelines):
            raise ValueError(f"a pipeline named {pipeline.name!r} is already added")
        log = getattr(pipeline, "log", None)
        if log is not None and hasattr(log, "attach"):
            log.attach(self)  # VW-09: `<entity>.perception.*` signals in the run log
        self.pipelines.append(pipeline)
        return pipeline

    def attach_model(
        self,
        model: Any,  # noqa: ANN401 - a callable or a torch.nn.Module
        input: str | Callable[[float, Scene, Context], Any],  # noqa: A002 - PRD's name
        *,
        name: str = "model",
        labels: Sequence[str] | int | None = None,
        kind: str = "values",
        rate: float | None = None,
        logits: bool = False,
        batch: bool = True,
    ) -> Any:
        """Run a learned model every tick (ML-05); see `simview.core.models`.

        `input` is a stream name (a camera feeds its image), an entity name (its state
        vector), or `fn(t, scene, ctx)`. The model runs before the controllers, which read its
        newest output as `ctx.models[name]`. `labels` names the logged outputs (or counts
        them): `<name>.<label>` for `kind="values"`, `<name>.p_<label>` for "discrete" action
        probabilities, `<name>.mu_<label>` / `<name>.sigma_<label>` for a "gaussian" policy.
        """
        from simview.core.models import KINDS, ModelRun, make_labels

        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if not name.isidentifier() or name in self.models or name in self.entities:
            raise ValueError(f"model name {name!r} is taken or not an identifier")
        if not (callable(input) or isinstance(input, str)):
            raise TypeError("input must be a stream or entity name, or fn(t, scene, ctx)")
        if not callable(model):
            raise TypeError("model must be callable (a function or a torch.nn.Module)")
        if rate is not None:
            self.controller(rate)  # validates the rate
        run = ModelRun(name, model, input, kind, make_labels(labels, kind), logits, batch)
        for i, ch in enumerate(run.channels()):
            if ch in self.channels:
                raise ValueError(f"signal {ch!r} already exists")
            self.channels[ch] = lambda sim, n=name, i=i: _model_value(sim, n, i)
            self.channel_units[ch] = ""
        # Models run before every controller (in the order attached), so a controller reads
        # this tick's output. Sim fixes the controller order when a run starts.
        self.controllers.insert(len(self.models), Controller(run, rate))
        self.models[name] = run
        return run

    def log(self, name: str, fn: LogFn, unit: str = "") -> None:
        """Log a user-tagged channel each tick. `fn(sim)` returns a float (SE-06).
        `unit` (e.g. "m") labels its plot axis (DS-09)."""
        if name in self.channels or "." in name:
            raise ValueError(f"channel name {name!r} is taken or contains '.'")
        self.channels[name] = fn
        self.channel_units[name] = unit

    def __getitem__(self, name: str) -> Entity:
        return self.entities[name]


def _model_value(sim: Any, name: str, i: int) -> float:  # noqa: ANN401
    """Logged value i of a model (ML-05): NaN until the model has run."""
    values = sim.model_values.get(name)
    return float("nan") if values is None else float(values[i])
