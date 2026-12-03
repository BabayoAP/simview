# SimView

Build, run, and visualize simulations of robots, vehicles, drones, and dynamic systems, in Python.

![Drone Delivery template: three quadrotors fly their routes while the plot tracks one drone's EKF position error against its 3-sigma bound](docs/media/hero_drone_delivery.gif)

*Drone Delivery: three quadrotors with GPS + IMU EKFs fly depot → drop-off → depot in gusty
wind; the plot shows one drone's estimation error against its 3σ bound. The full hero demo
(78 s: the fleet, one drone's loop as a block diagram, its error against ±3σ, and a 50-trial
Monte Carlo of the delivery time) is [docs/media/hero_demo.mp4](docs/media/hero_demo.mp4),
recorded by `tools/record_hero_demo.py`.*

![Autonomous Vehicle template: a car with lidar follows a curved road past traffic](docs/media/av_scenario.gif)

*Autonomous Vehicle: a bicycle-model car with lidar and a camera follows the road and its NPC
traffic.*

> Status: M1–M11 are on `main` (physics and robots, viewport, plots and timeline, run
> investigation, console, block editor, sensors and the aero/vehicle toolboxes, Monte Carlo and
> RL, polish and the hero demo, the camera-only vision world model, scenario tests and
> reproducibility). M13 (domain randomization and fault injection) is built and awaiting
> review. See [docs/PRD.md](docs/PRD.md) for the
> milestone plan, [docs/PROGRESS.md](docs/PROGRESS.md) for where things stand, and
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how the code fits together.

## Install and run

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
.venv/bin/simview            # or: simview --theme light
```

## Headless runs

```bash
.venv/bin/simview run examples/bouncing_ball.py --headless --duration 5
```

Or from Python:

```python
import simview as sv
from simview.runner.headless import load_scene

run = sv.run(load_scene("examples/bouncing_ball.py"), duration=5.0)
run["ball.h"]  # NumPy array, one value per tick
```

## Develop

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check .
QT_QPA_PLATFORM=offscreen .venv/bin/pytest
```

## Open a scene in the app

```bash
.venv/bin/simview examples/ur5_ik_drag.py   # press Space to run, drag the blue target
```

The simulation runs in its own process, so a crash in scene code shows a traceback in the
console instead of taking the window down. Viewport: right-drag orbits around the point under
the cursor, Ctrl+right-drag pans, the wheel zooms toward the cursor, click selects, `F`/`A` frame
the selection or everything, `1` `3` `7` `0` pick front/right/top/iso, and `Tab` toggles 2D.

Every tick is recorded. The timeline scrubs it: `,` and `.` step back and forward one tick, and
Play from an earlier point replays the run, then carries on live. Drag signals from the Signals
panel onto the Plots panel (time, XY, scatter, histogram); hovering a time plot shows that moment
in the 3D view. Export Data writes every signal to CSV, Parquet, or MATLAB `.mat`; each plot
exports to PNG or SVG in the light theme.

## Investigate runs

Every run is a Parquet log in a run folder (`runs/`; the app saves a run when you press Stop).
Define a pattern once and scan every run for it; each match names its run, signals, and time
window, and clicking it in the app's Runs panel jumps the timeline there.

```bash
.venv/bin/simview runs scan -s "lifted: cube.z > 0.08 for 0.5 s" --save   # every run
.venv/bin/simview runs report <run> -o report.html                         # HTML debrief
.venv/bin/simview runs compare <run> <baseline> --atol 1e-6                # first divergence
.venv/bin/simview runs import robot.csv --time t --map ur5.shoulder_pan_joint.q=j1
.venv/bin/simview reproduce <run>                                          # identical, or where not
```

## Scenario tests

A suite (TOML or Python) runs scenes over parameter samples and checks pass/fail criteria, for
CI: exit code 1 on a failure, JUnit XML, an HTML report, and an optional baseline that flags
new failures and metric drifts.

```bash
.venv/bin/simview test src/simview/templates/drone_delivery/checks.toml          # hero demo checks
.venv/bin/simview test suite.toml --save-baseline base.json                      # record
.venv/bin/simview test suite.toml --baseline base.json                           # regression gate
```

## Faults and randomization

Check that a design survives the real world: vary masses, sensor noise and delays, friction or
camera intrinsics from run to run, and inject faults (GPS outage, sensor dropout, frozen
reading, bias step, noise burst, stuck actuator, rotor loss, command delay). Each run draws its
own values and fault times from its seed, so it repeats exactly, and every fault is logged as a
`fault.<name>` signal you can plot or test against.

- **In the app:** the *Faults & Variations* panel (or *Add Fault…* in the command palette)
  offers only targets the scene has; *Apply* reloads the scene, *New seed* draws another world.
- **From the command line:**

  ```bash
  .venv/bin/simview run src/simview/templates/drone_delivery/scene.py --headless --duration 30 \
      --fault 'gps_outage d0.gps start=8 duration=10' \
      --randomize 'd*.mass=scale uniform(0.9, 1.1)'
  .venv/bin/simview test src/simview/templates/drone_delivery/faults.toml   # outage, weak rotor, spread
  ```

- **In a scene file:** `scene.fault("rotor_loss", "d1", start="uniform(5, 20)", fraction=0.6)`
  and `scene.randomize({"d*.imu.delay": "choice(0, 0.005, 0.01)"})`.

## Background jobs, measurements and help

- **Jobs panel:** *Sweep…* runs the open scene many times in the background (set a value or a
  distribution per parameter, no code), *Suite…* runs a test suite; progress, time left,
  cancel, re-run. If SimView closes unexpectedly, a sweep resumes from the trials it finished.
  The same from a terminal:

  ```bash
  .venv/bin/simview sweep src/simview/templates/drone_delivery/scene.py --duration 30 \
      --trials 200 --param 'gust=uniform(0.5, 3)' --out runs/gusts   # add --resume to continue
  ```

- **Plots:** the ruler button (or **M**) adds two cursors with Δt, Δy, min, max, mean and RMS;
  pin data tips and notes, saved with the run; in *Runs*, select earlier runs and press *Plot*
  to draw them dashed on the same plots.
- **Never lose work:** scripts and diagrams are autosaved; after a crash SimView offers them
  back, with what changed.
- **Help:** **F1** opens the page for the panel or selected block; *Help → Guided Tour* walks
  through open → run → plot → add a fault → compare.

## Build a scene without code, and configurations

- **Scene Builder** (*File → Scene Builder…*, or *Build a Scene* on the start screen): add
  drones, vehicles, wind, boxes and sensors from a list, set their options, add faults and a
  block diagram, and **Save…**. It writes a readable `scene.py`; the code between its two marker
  comments is the builder's, everything else in the file stays yours, and it reopens in the
  builder with the same content.
- **Configurations** (*Project → Configurations…*): named sets of parameter values such as
  "heavy payload" or "winter", chosen from the toolbar, compared side by side, saved in the
  project, and recorded in each run's manifest. From a terminal:

  ```bash
  .venv/bin/simview run scene.py --headless --config winter
  .venv/bin/simview sweep scene.py --duration 30 --trials 50 --config winter
  ```

  A suite scenario takes `config = "winter"`, or `configs = ["winter", "summer"]` to run once per
  configuration and report each separately.

## Robots

```bash
.venv/bin/simview run examples/ur5_pick.py --headless --duration 5.5   # UR5 picks up a cube
```

```python
import simview as sv
from simview.toolboxes import robotics as rb

scene = sv.Scene(dt=2e-3)
scene.add_ground()
arm = scene.add_robot("ur5", servos="position", gravity_compensation=True)
panda = scene.add_robot("panda", pos=(1.0, 0, 0))  # MuJoCo Menagerie, downloaded on first use
scene.add_box("cube", (0.04, 0.04, 0.04), (0.45, 0.15, 0.02), mass=0.1)
```

Library robots (Franka Panda, UR10e, Robotiq 2F-85) are downloaded once from MuJoCo Menagerie
into `~/.cache/simview` (or `$SIMVIEW_CACHE`), each with its license. Set `SIMVIEW_OFFLINE=1` to
skip the tests that download them.

## Third-party assets

- Library robots (downloaded, not bundled): Panda Apache-2.0, UR10e BSD-3-Clause, Robotiq
  2F-85 BSD-2-Clause, from MuJoCo Menagerie at a pinned commit.
- UR5 robot description and meshes: BSD-3-Clause, from Universal Robots'
  `Universal_Robots_ROS2_Description` (`src/simview/toolboxes/robotics/assets/ur5/`).
- Inter and JetBrains Mono fonts: SIL Open Font License (`src/simview/ui/assets/fonts/`).
- Lucide icons v0.460.0: ISC license (`src/simview/ui/assets/icons/lucide/LICENSE`).

## License

MIT, see `LICENSE`.
