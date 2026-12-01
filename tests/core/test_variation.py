"""SR-01 domain randomization and SR-02 fault injection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import simview as sv
from simview.core.scheduler import Sim
from simview.core.variation import VariationError
from simview.sensors import GPS, IMU

DT = 1e-3


class Mass(sv.Entity):
    """A point mass pushed by u = (fx, fy, fz); no gravity."""

    state_names = ("x", "y", "z", "vx", "vy", "vz")

    def __init__(self, name: str = "m", mass: float = 2.0) -> None:
        super().__init__(np.zeros(6), name=name)
        self.mass = mass
        self.gain = np.array([1.0, 1.0, 1.0])

    def derivative(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        f = np.zeros(3) if len(u) == 0 else u[:3]
        return np.concatenate([x[3:], f / self.mass])


def scene_with(n: int = 1, seed: int = 0, force: float = 1.0) -> sv.Scene:
    scene = sv.Scene(dt=DT, seed=seed)
    for i in range(n):
        e = scene.add_entity(Mass(f"m{i}"))
        e.attach(GPS(100.0, noise_std=0.0))
    scene.controller()(lambda t, s, ctx: {f"m{i}": [force, 0.0, 0.0] for i in range(n)})
    return scene


def log_meta(path: Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[b"simview"])


# -- SR-01 ------------------------------------------------------------------------------------
def test_same_seed_gives_byte_identical_logs_and_new_seed_new_values(tmp_path):
    def go(seed: int, name: str) -> Path:
        s = scene_with(2, seed)
        s.randomize(
            {"m*.mass": {"scale": sv.Uniform(0.5, 1.5)}, "m0.gps.noise_std": "uniform(0, 1)"}
        )
        return sv.run(s, 0.2, out=tmp_path / name).path

    a, b, c = go(1, "a.parquet"), go(1, "b.parquet"), go(2, "c.parquet")
    assert a.read_bytes() == b.read_bytes()  # NF-06
    ra, rc = log_meta(a)["variations"]["randomized"], log_meta(c)["variations"]["randomized"]
    assert set(ra) == {"m0.mass", "m1.mass", "m0.gps.noise_std"}
    assert ra["m0.mass"] != ra["m1.mass"]  # each glob match draws its own value
    assert ra != rc


def test_no_variations_leave_the_log_metadata_unchanged(tmp_path):
    r = sv.run(scene_with(), 0.1, out=tmp_path / "plain.parquet")
    assert "variations" not in log_meta(r.path)


def test_1000_resets_match_the_declared_distributions():
    scene = scene_with()
    e = scene["m0"]
    scene.randomize(
        {
            "m0.mass": "uniform(1, 3)",
            "m0.gps.noise_std": {"normal": [0.5, 0.1]},
            "m0.input_delay": "choice(0, 0.002, 0.004)",
            "m0.gain": {"offset": "normal(0, 0.2)", "each": True},
        }
    )
    mass, noise, delay, gain = [], [], [], []
    for seed in range(1000):
        scene.seed = seed
        Sim(scene)
        mass.append(e.mass)
        noise.append(e.sensors.gps.noise_std.copy())
        delay.append(e.input_delay)
        gain.append(e.gain.copy())
    mass, noise, gain = np.array(mass), np.array(noise), np.array(gain)
    # Uniform(1, 3): mean 2, sd 2/sqrt(12) = 0.577; 1000 draws -> sd of the mean ~0.018
    assert abs(mass.mean() - 2.0) < 0.06 and abs(mass.std() - 0.577) < 0.04
    assert mass.min() >= 1.0 and mass.max() < 3.0
    assert np.all(noise[:, 0] == noise[:, 2])  # one draw for the whole vector by default
    assert abs(noise[:, 0].mean() - 0.5) < 0.01 and abs(noise[:, 0].std() - 0.1) < 0.01
    counts = np.unique(np.round(delay, 6), return_counts=True)[1]
    assert len(counts) == 3 and counts.min() > 280  # ~333 each
    assert abs(gain.mean() - 1.0) < 0.02 and abs(gain.std() - 0.2) < 0.015
    assert abs(np.corrcoef(gain[:, 0], gain[:, 1])[0, 1]) < 0.1  # `each`: independent axes


def test_scale_restores_the_nominal_value_every_run():
    scene = scene_with()
    scene.randomize({"m0.mass": {"scale": "uniform(0.5, 0.6)"}})
    for seed in range(20):  # scaling must not compound run after run
        scene.seed = seed
        Sim(scene)
        assert 1.0 <= scene["m0"].mass < 1.2


def test_randomize_errors_name_what_exists():
    scene = scene_with()
    with pytest.raises(VariationError, match=r"numeric attributes: .*mass"):
        scene.randomize({"m0.masss": "uniform(1, 2)"})
    with pytest.raises(VariationError, match="no entity matches 'q\\*'"):
        scene.randomize({"q*.mass": 1.0})
    with pytest.raises(VariationError, match="sensors: gps"):
        scene.randomize({"m0.imu.delay": 0.01})
    with pytest.raises(VariationError, match="sweep them"):
        scene.randomize({"params.gust": 1.0})
    with pytest.raises(VariationError, match="is 0, so scaling does nothing"):
        scene.randomize({"m0.input_delay": {"scale": "uniform(1, 2)"}})
    with pytest.raises(VariationError, match="is not a number or uniform"):
        scene.randomize({"m0.mass": "gauss(1, 2)"})


def test_sensor_delay_releases_old_measurements_stamped_when_taken():
    scene = sv.Scene(dt=DT)
    e = scene.add_entity(Mass())
    gps = e.attach(GPS(100.0))  # a sample every 10 ticks
    scene.controller()(lambda t, s, ctx: {"m": [2.0, 0.0, 0.0]})  # x = t^2 / 2
    scene.randomize({"m.gps.delay": 0.03})  # 3 samples
    sim = Sim(scene)
    seen = {}
    for _ in range(200):
        sim.step()
        if gps.updated(sim):
            seen[sim.tick] = (gps.t, gps.x)
    tick = 150
    t_taken, x = seen[tick]
    assert t_taken == pytest.approx(tick * DT - 0.03)
    assert x == pytest.approx(0.5 * t_taken**2, abs=1e-9)
    assert seen[10][1] == 0.0  # the queue starts full of the first (rest) measurement


def test_input_delay_shifts_the_response_by_whole_ticks(tmp_path):
    def x_after(delay: float) -> np.ndarray:
        scene = sv.Scene(dt=DT)
        scene.add_entity(Mass())
        scene.controller()(lambda t, s, ctx: {"m": [2.0 if t >= 0.01 else 0.0, 0.0, 0.0]})
        if delay:
            scene.randomize({"m.input_delay": delay})
        r = sv.run(scene, 0.05, out=tmp_path / f"d{delay}.parquet")
        return r["m.x"]

    base, late = x_after(0.0), x_after(0.005)
    assert np.allclose(late[5:], base[:-5])
    assert np.all(late[:15] == 0.0)


def test_world_friction_and_camera_focal_are_randomizable():
    from simview.sensors import Camera

    scene = sv.Scene(dt=DT)
    scene.add_ground(friction=1.0)
    scene.add_box("b", (0.2, 0.2, 0.2), (0.0, 0.0, 0.1), mass=1.0)
    cam_host = scene.add_entity(Mass("host"))
    cam = cam_host.attach(Camera(10.0, width=8, height=6))
    nominal = scene.physics().friction.copy()
    focal = cam.focal
    scene.randomize(
        {"world.friction": {"scale": "uniform(0.5, 0.6)"}, "host.camera.focal": {"scale": 1.5}}
    )
    Sim(scene)
    f = scene.world.friction
    assert np.allclose(f / nominal, f[0] / nominal[0]) and 0.5 <= f[0] / nominal[0] < 0.6
    assert cam.focal == pytest.approx(1.5 * focal)
    assert cam.intrinsics[0, 0] == pytest.approx(1.5 * focal)
    # rays rebuilt for the new focal length: the centre ray is still straight ahead
    assert cam.directions[:, 0].max() == pytest.approx(1.0, abs=1e-2)


def test_randomization_through_sweep(tmp_path):
    scene_file = tmp_path / "scene.py"
    scene_file.write_text(
        "import simview as sv\n"
        "scene = sv.Scene(dt=0.01)\n"
        "class P(sv.Entity):\n"
        "    state_names = ('x',)\n"
        "    def __init__(self):\n"
        "        super().__init__([0.0], name='p'); self.k = 1.0\n"
        "    def derivative(self, t, x, u): return x * 0 + self.k\n"
        "scene.add_entity(P())\n"
    )
    res = sv.sweep(
        scene_file,
        1.0,
        trials=4,
        metrics=["p.x"],
        workers=0,
        out=tmp_path / "sw",
        variations={"randomize": {"p.k": "uniform(1, 2)"}},
    )
    xs = res["p.x"]
    assert len(set(np.round(xs, 9))) == 4 and np.all((xs >= 1.0) & (xs < 2.0))


def test_randomization_through_make_env():
    pytest.importorskip("gymnasium")
    from gymnasium import spaces

    scene = scene_with()
    scene.randomize({"m0.mass": "uniform(1, 5)"})
    env = sv.make_env(
        scene,
        obs_fn=lambda sim: np.array([sim.scene["m0"].mass], dtype=np.float32),
        reward_fn=lambda sim, a: 0.0,
        done_fn=lambda sim: False,
        action_space=spaces.Box(-1, 1, (3,)),
        act_fn=lambda sim, a: {"m0": a},
    )
    a, _ = env.reset(seed=3)
    b, _ = env.reset()
    c, _ = env.reset(seed=3)
    assert a[0] != b[0] and a[0] == c[0]  # new draw per episode, repeatable by seed
    assert 1.0 <= a[0] < 5.0


# -- SR-02 ------------------------------------------------------------------------------------
def gps_run(kind: str, tmp_path: Path, seed: int = 0, tag: str = "", **opts) -> sv.Run:
    scene = sv.Scene(dt=DT, seed=seed)
    e = scene.add_entity(Mass())
    e.attach(GPS(100.0, noise_std=0.01))
    scene.controller()(lambda t, s, ctx: {"m": [2.0, 0.0, 0.0]})
    scene.fault(kind, "m.gps", start=0.1, duration=0.1, **opts)
    return sv.run(scene, 0.3, out=tmp_path / f"{kind}-{seed}{tag}.parquet")


def window(r: sv.Run, name: str) -> np.ndarray:
    return r[f"fault.{name}"] > 0.5


@pytest.mark.parametrize("kind", ["dropout", "gps_outage"])
def test_dropout_and_gps_outage_stop_measurements_in_the_window(tmp_path, kind):
    r = gps_run(kind, tmp_path)
    on = window(r, f"{kind}_m_gps")
    t = r["t"]
    assert t[on].min() == pytest.approx(0.1) and t[on].max() == pytest.approx(0.199)
    x = r["m.gps.x"]
    assert np.ptp(x[on]) == 0.0  # no new measurement: the last one holds
    assert np.ptp(x[(t > 0.2) & (t < 0.25)]) > 0  # back after the window


def test_freeze_repeats_the_last_good_value(tmp_path):
    r = gps_run("freeze", tmp_path)
    on, x = window(r, "freeze_m_gps"), r["m.gps.x"]
    assert np.ptp(x[on]) == 0.0
    assert x[on][0] == x[r["t"] < 0.1][-1]


def test_bias_steps_the_reading(tmp_path):
    clean = gps_run("noise", tmp_path, tag="clean", std=0.0)  # same noise stream, no change
    r = gps_run("bias", tmp_path, value=[5.0, 0.0, -1.0])
    on = window(r, "bias_m_gps")
    assert np.allclose(r["m.gps.x"][on] - clean["m.gps.x"][on], 5.0)
    assert np.allclose(r["m.gps.z"][on] - clean["m.gps.z"][on], -1.0)
    assert np.array_equal(r["m.gps.x"][~on], clean["m.gps.x"][~on])


def test_noise_burst_is_reproducible_by_seed(tmp_path):
    clean = gps_run("noise", tmp_path, tag="clean", std=0.0)
    a = gps_run("noise", tmp_path, tag="a", std=2.0)
    on = window(a, "noise_m_gps")
    extra = (a["m.gps.x"] - clean["m.gps.x"])[on]
    assert 1.0 < np.unique(extra).std() < 3.5  # ~2 m bursts, 10 distinct samples
    b = gps_run("noise", tmp_path, tag="b", std=2.0)
    assert np.array_equal(a["m.gps.x"], b["m.gps.x"])


def entity_run(tmp_path: Path, kind: str, **opts) -> sv.Run:
    scene = sv.Scene(dt=DT)
    scene.add_entity(Mass())
    scene.controller()(lambda t, s, ctx: {"m": [1.0 + t, 0.0, 0.0]})  # a ramp command
    scene.fault(kind, "m", start=0.1, duration=0.1, **opts)
    return sv.run(scene, 0.3, out=tmp_path / f"{kind}.parquet")


def test_stuck_actuator_holds_the_input(tmp_path):
    r = entity_run(tmp_path, "stuck")
    on, vx = window(r, "stuck_m"), r["m.vx"]
    acc = np.diff(vx) / DT * 2.0  # force = mass * dv/dt
    assert np.allclose(acc[on[:-1]], acc[on[:-1]][0])  # constant force while stuck
    assert acc[on[:-1]][0] == pytest.approx(1.1, abs=1e-9)  # the command at onset (t = 0.1)
    assert acc[-1] == pytest.approx(1.0 + 0.299, abs=1e-9)  # the ramp is back


def test_command_delay_lags_the_input_in_the_window(tmp_path):
    r = entity_run(tmp_path, "command_delay", delay=0.02)
    acc = np.diff(r["m.vx"]) / DT * 2.0
    t = r["t"][:-1]
    k = np.searchsorted(t, 0.15)
    assert acc[k] == pytest.approx(1.0 + t[k] - 0.02, abs=1e-9)
    assert acc[-1] == pytest.approx(1.0 + t[-1], abs=1e-9)


def test_rotor_loss_drops_thrust_and_twists_the_quadrotor(tmp_path):
    def go(fault: bool) -> sv.Run:
        scene = sv.Scene(dt=DT)
        q = scene.add_entity(sv.aero.Quadrotor((0.0, 0.0, 10.0), name="q", mass=1.0))
        scene.controller()(lambda t, s, ctx: {"q": [q.hover_thrust, 0.0, 0.0, 0.0]})
        if fault:
            scene.fault("rotor_loss", "q", start=0.1, duration=0.2, rotor=2, fraction=1.0)
        return sv.run(scene, 0.3, out=tmp_path / f"rotor-{fault}.parquet")

    clean, hit = go(False), go(True)
    assert clean["q.z"][-1] == pytest.approx(10.0, abs=1e-6)  # hover holds
    assert hit["q.z"][-1] < clean["q.z"][-1] - 0.01  # a quarter of the thrust is gone
    # rotor 2 (front-left) lost: the drone rolls left (+x roll rate is right-wing down, so
    # negative) and pitches nose down (positive y rate)
    assert hit["q.p"][-1] < -0.1 and hit["q.q"][-1] > 0.1
    before = hit["t"] < 0.1
    assert np.array_equal(hit["q.z"][before], clean["q.z"][before])


def test_random_start_probability_and_metadata(tmp_path):
    def go(seed: int) -> dict:
        scene = scene_with(seed=seed)
        scene.fault(
            "dropout", "m0.gps", start="uniform(0.05, 0.15)", duration=0.05, probability=0.5
        )
        r = sv.run(scene, 0.25, out=tmp_path / f"p{seed}.parquet")
        (f,) = log_meta(r.path)["variations"]["faults"]
        on = window(r, "dropout_m0_gps")
        assert on.any() == f["occurs"]
        if f["occurs"]:
            assert r["t"][on].min() == pytest.approx(f["start"], abs=DT)
        return f

    faults = [go(s) for s in range(12)]
    occurs = [f["occurs"] for f in faults]
    assert 2 <= sum(occurs) <= 10
    starts = {round(f["start"], 6) for f in faults}
    assert len(starts) == 12 and all(0.05 <= s < 0.15 for s in starts)
    assert go(3) == faults[3]  # reproducible by seed


def test_fault_errors_are_specific():
    scene = scene_with()
    with pytest.raises(VariationError, match="unknown fault kind 'explode'"):
        scene.fault("explode", "m0")
    with pytest.raises(VariationError, match="gps_outage needs a GPS sensor"):
        scene["m0"].attach(IMU(100.0))
        scene.fault("gps_outage", "m0.imu")
    with pytest.raises(VariationError, match="rotor_loss needs a Quadrotor"):
        scene.fault("rotor_loss", "m0")
    with pytest.raises(VariationError, match="bias needs option 'value'"):
        scene.fault("bias", "m0.gps")
    with pytest.raises(VariationError, match="takes no option fraction"):
        scene.fault("dropout", "m0.gps", fraction=1.0)
    scene.fault("dropout", "m0.gps")
    with pytest.raises(VariationError, match="already exists"):
        scene.fault("dropout", "m0.gps")


# -- data forms: suites and the CLI --------------------------------------------------------------
def test_cli_text_becomes_variation_data():
    from simview.runner.headless import parse_cli_variations

    v = parse_cli_variations(
        ["d*.mass=scale uniform(0.9, 1.1)", "d0.gps.mount_pos=offset each normal(0, 0.05)"],
        ["rotor_loss d1 start=uniform(5, 20) duration=5 rotor=2 fraction=0.6"],
    )
    assert v["randomize"]["d*.mass"] == {"scale": "uniform(0.9, 1.1)", "each": False}
    assert v["randomize"]["d0.gps.mount_pos"] == {"offset": "normal(0, 0.05)", "each": True}
    (f,) = v["faults"]
    assert f == {
        "kind": "rotor_loss",
        "target": "d1",
        "start": "uniform(5, 20)",
        "duration": "5",
        "rotor": 2.0,
        "fraction": 0.6,
    }
    with pytest.raises(ValueError, match="KIND TARGET"):
        parse_cli_variations([], ["start=1"])


def test_suite_toml_takes_randomize_and_faults_and_checks_syntax(tmp_path):
    from simview.testing import load_suite
    from simview.testing.scenario import SuiteError

    good = """
[[scenario]]
name = "s"
scene = "scene.py"
duration = 1
criteria = ["must: m0.x > 0"]
[scenario.randomize]
"m*.mass" = { scale = "uniform(0.9, 1.1)" }
[[scenario.fault]]
kind = "dropout"
target = "m0.gps"
start = { uniform = [0.1, 0.5] }
"""
    (tmp_path / "scene.py").write_text("")
    (tmp_path / "ok.toml").write_text(good)
    sc = load_suite(tmp_path / "ok.toml").scenarios[0]
    assert sc.variations() == {
        "randomize": {"m*.mass": {"scale": "uniform(0.9, 1.1)"}},
        "faults": [{"kind": "dropout", "target": "m0.gps", "start": {"uniform": [0.1, 0.5]}}],
    }
    (tmp_path / "bad.toml").write_text(good.replace('kind = "dropout"', 'kind = "dropoutt"'))
    with pytest.raises(SuiteError, match="unknown fault kind 'dropoutt'"):
        load_suite(tmp_path / "bad.toml")


def test_uc2_gps_outage_example(tmp_path):
    from simview.runner.headless import load_scene
    from simview.templates import scene_path

    path = scene_path("drone_delivery")
    off = load_scene(path)
    assert "fault.gps_outage" not in off.channels
    on = load_scene(path, params={"gps_outage_at": 2.0})
    r = sv.run(on, 4.0, out=tmp_path / "uc2.parquet")
    active = r["t"][r["fault.gps_outage"] > 0.5]
    assert active.min() == pytest.approx(2.0)
    gps = r["d0.gps.x"][(r["t"] >= 2.0) & (r["t"] < 4.0)]
    assert np.ptp(gps) == 0.0
    from simview.testing import load_suite

    suite = load_suite(Path(path).parent / "faults.toml")
    assert {s.name for s in suite.scenarios} >= {"GPS outage 10 s", "weak rotor"}
