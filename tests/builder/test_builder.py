"""IR-04: build a scene without typing code; the file runs headless, re-opens in the builder
with the same content, and a hand-written function outside the block survives."""

from __future__ import annotations

import pytest

from simview.builder import (
    BEGIN,
    END,
    BuilderError,
    EntitySpec,
    SceneSpec,
    SensorSpec,
    entity_catalog,
    read_scene,
    render,
    sensor_catalog,
    write_scene,
)
from simview.runner.headless import load_scene


def two_drones() -> SceneSpec:
    spec = SceneSpec(dt=1e-3, seed=3, params={"gps_noise": 0.8})
    spec.entities = [
        EntitySpec(
            "shape",
            "box",
            "pad",
            {"size": [2.0, 2.0, 0.1], "pos": [0.0, 0.0, 0.05], "static": True},
        ),
        EntitySpec("entity", "Wind", "wind", {"mean": [3.0, 1.5, 0.0], "gust_std": 0.5}),
    ]
    for i, x in enumerate((-3.0, 3.0)):
        spec.entities.append(
            EntitySpec(
                "entity", "Quadrotor", f"d{i}",
                {"pos": [x, 0.0, 1.0], "mass": 1.2, "wind": {"ref": "wind"}},
                [SensorSpec("GPS", "gps", {"rate": 10.0, "noise_std": 0.8}),
                 SensorSpec("IMU", "imu", {"rate": 200.0, "accel_noise": 0.05})],
            )
        )  # fmt: skip
    spec.faults = [{"kind": "gps_outage", "target": "d0.gps", "start": 2.0, "duration": 1.0}]
    return spec


def test_catalog_lists_the_toolbox_types_with_their_options():
    ents = {t.name: t for t in entity_catalog()}
    assert {"box", "sphere", "cylinder", "Quadrotor", "Wind", "KinematicBicycle"} <= set(ents)
    quad = {f.name: f for f in ents["Quadrotor"].fields}
    assert quad["mass"].kind == "float" and quad["pos"].kind == "vec" and quad["wind"].kind == "ref"
    assert {"GPS", "IMU", "Lidar"} <= {t.name for t in sensor_catalog()}


def test_a_two_drone_scene_with_gps_and_imu_runs_headless(tmp_path):
    path = write_scene(tmp_path / "scene.py", two_drones(), title="Two drones")
    scene = load_scene(path)
    assert {"d0", "d1", "wind"} <= set(scene.entities)
    for d in ("d0", "d1"):
        assert set(scene.entities[d].sensors) == {"gps", "imu"}
    assert scene.dt == 1e-3 and scene.params.gps_noise == 0.8
    assert [f.name for f in scene.variations.faults] == ["gps_outage_d0_gps"]


def test_the_file_reopens_with_the_same_content(tmp_path):
    spec = two_drones()
    path = write_scene(tmp_path / "scene.py", spec)
    assert read_scene(path) == spec
    assert render(read_scene(path)) == render(spec)


def test_hand_written_code_outside_the_block_survives_a_save(tmp_path):
    path = write_scene(tmp_path / "scene.py", two_drones())
    mine = "\n\ndef my_metric(x):\n    return x * 2  # hand-written\n"
    path.write_text(path.read_text() + mine, encoding="utf-8")
    top = path.read_text().split(BEGIN)[0]
    spec = read_scene(path)
    spec.entities = [e for e in spec.entities if e.name != "d1"]
    write_scene(path, spec)
    text = path.read_text()
    assert mine in text and text.startswith(top)
    assert "d1" not in text.split(END)[0].split("# spec:")[0]
    assert "d1 = " not in text
    assert load_scene(path).entities.keys() >= {"d0"}


def test_a_file_the_builder_didnt_make_is_left_alone(tmp_path):
    path = tmp_path / "mine.py"
    path.write_text("import simview as sv\nscene = sv.Scene()\n")
    with pytest.raises(BuilderError, match="left alone"):
        write_scene(path, SceneSpec())
    assert path.read_text() == "import simview as sv\nscene = sv.Scene()\n"
    assert read_scene(path) is None


def _quad_with_bad_ref():
    return EntitySpec("entity", "Quadrotor", "q", {"wind": {"ref": "nope"}})


def _bad_rate(s):
    s.dt = 3e-3
    s.entities[0].sensors.append(SensorSpec("GPS", "g", {"rate": 100.0}))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s: s.entities.append(EntitySpec("entity", "Wind", "wind")), "two entities"),
        (lambda s: s.entities.append(EntitySpec("entity", "Wind", "my wind")), "valid name"),
        (lambda s: s.entities.append(EntitySpec("entity", "Wind", "scene")), "reserved"),
        (lambda s: s.entities.append(_quad_with_bad_ref()), "isn't in the scene"),
        (lambda s: s.entities.append(EntitySpec("entity", "Nope", "n")), "unknown entity"),
        (lambda s: s.entities.append(EntitySpec("shape", "box", "b")), "set size"),
        (lambda s: _bad_rate(s), "must divide"),
    ],
)  # fmt: skip
def test_a_spec_that_wouldnt_run_is_refused_with_the_reason(mutate, message):
    spec = SceneSpec(entities=[EntitySpec("entity", "Wind", "wind")])
    mutate(spec)
    with pytest.raises(BuilderError, match=message):
        render(spec)


def test_references_are_written_after_what_they_point_to():
    spec = SceneSpec(
        entities=[
            EntitySpec("entity", "Quadrotor", "q", {"wind": {"ref": "w"}}),
            EntitySpec("entity", "Wind", "w"),
        ]
    )
    text = render(spec)
    assert text.index("w = scene.add_entity") < text.index("q = scene.add_entity")


def test_unique_names_and_variations_round_trip(tmp_path):
    spec = SceneSpec(entities=[EntitySpec("entity", "Quadrotor", "d0")])
    assert spec.unique_name("d0") == "d02" and spec.unique_name("wind") == "wind"
    spec.randomize = {"d*.mass": {"scale": "uniform(0.9, 1.1)"}}
    path = write_scene(tmp_path / "s.py", spec)
    assert read_scene(path).randomize == spec.randomize
    load_scene(path)
