"""IR-06 named configurations: stored in the project, chosen for runs, sweeps and suites,
recorded in the manifest, and compared side by side."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from simview.cli import main as cli
from simview.io import configs, project
from simview.runner.headless import load_scene
from simview.runner.manifest import read_manifest
from simview.testing import SuiteError, load_suite, run_suite

SCENE = Path(__file__).resolve().parents[1] / "testing" / "fixtures" / "pid_cart.py"
CONFIGS = {"overshoot": {"kd": 2.0}, "tight": {"kd": 6.0, "kp": 20.0}}


@pytest.fixture
def proj(tmp_path):
    p = project.create(tmp_path / "cart")
    shutil.copy(SCENE, p.folder("scenes") / "scene.py")
    p.scene = "scenes/scene.py"
    configs.store(p, CONFIGS)
    p.save()
    return p


def test_configurations_are_stored_in_the_project_and_survive_a_reload(proj):
    again = project.load(proj.path)
    assert configs.of(again) == CONFIGS
    configs.set_active(again, "tight")
    again.save()
    assert configs.active(project.load(proj.path)) == "tight"
    configs.store(again, {"tight": {"kd": 1.0}})  # "overshoot" removed
    assert configs.of(again) == {"tight": {"kd": 1.0}} and configs.active(again) == "tight"
    configs.store(again, {})
    assert configs.active(again) is None and configs.KEY not in again.extra


def test_names_and_values_are_checked():
    with pytest.raises(configs.ConfigError, match="name"):
        configs.check_name("a/b")
    with pytest.raises(configs.ConfigError, match="number"):
        configs.check_values("x", {"kd": "heavy"})
    assert configs.check_values("x", {"v": (1, 2.5), "on": True}) == {"v": [1, 2.5], "on": True}


def test_resolve_finds_the_project_from_a_scene_and_names_the_choices_when_wrong(proj):
    scene = proj.scene_path
    assert configs.resolve("overshoot", scene) == {"kd": 2.0}
    with pytest.raises(
        configs.ConfigError, match=r"no configuration named 'summer'.*overshoot, tight"
    ):
        configs.resolve("summer", scene)
    with pytest.raises(configs.ConfigError, match="no project"):
        configs.resolve("x", SCENE)
    assert configs.resolve("x", SCENE, {"x": {"kp": 1.0}}) == {"kp": 1.0}  # a suite's own table


def test_a_run_with_a_configuration_changes_the_parameters_and_records_it(proj, tmp_path):
    out = tmp_path / "run.parquet"
    code = cli(
        [
            "run",
            str(proj.scene_path),
            "--headless",
            "--duration",
            "0.2",
            "--config",
            "tight",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    manifest = read_manifest(out)
    assert manifest["config"] == "tight"
    assert manifest["params"]["kp"] == 20.0 and manifest["params"]["kd"] == 6.0
    plain = tmp_path / "plain.parquet"
    cli(["run", str(proj.scene_path), "--headless", "--duration", "0.2", "--out", str(plain)])
    assert "config" not in read_manifest(plain) and read_manifest(plain)["params"]["kp"] == 14.0


def test_a_run_with_an_unknown_configuration_fails_with_the_reason(proj, capsys):
    code = cli(["run", str(proj.scene_path), "--headless", "--config", "nope"])
    assert code == 2 and "no configuration named 'nope'" in capsys.readouterr().err


def test_the_configuration_applies_while_the_scene_builds(proj):
    scene = load_scene(
        proj.scene_path, params=configs.resolve("tight", proj.scene_path), config="tight"
    )
    assert scene.config == "tight" and scene.params.kp == 20.0
    assert load_scene(proj.scene_path).config is None


def test_a_sweep_uses_the_configuration_and_a_grid_axis_wins(proj, tmp_path):
    from simview.runner.montecarlo import sweep

    res = sweep(
        proj.scene_path, 0.1, config="overshoot", grid={"kp": [10.0, 12.0]}, workers=0,
        out=tmp_path / "sw", keep_logs=True,
    )  # fmt: skip
    assert [float(v) for v in res["kp"]] == [10.0, 12.0]
    assert [float(v) for v in res["kd"]] == [2.0, 2.0]
    assert read_manifest(Path(res["log"][0]))["config"] == "overshoot"
    with pytest.raises(configs.ConfigError, match="no configuration"):
        sweep(proj.scene_path, 0.1, config="nope", workers=0, out=tmp_path / "x")


def test_a_suite_runs_a_scenario_once_per_configuration_and_reports_each(proj, tmp_path):
    suite_file = proj.path / "scenes" / "suite.toml"
    suite_file.write_text(
        'name = "per config"\n'
        "[configs.stiff]\nkp = 30.0\n"
        "[[scenario]]\nname = 'step'\nscene = 'scene.py'\nduration = 0.3\n"
        "configs = ['overshoot', 'tight', 'stiff']\n"
        "criteria = [{ name = 'finite', must_not = 'cart.x > 1000' }]\n",
        encoding="utf-8",
    )
    suite = load_suite(suite_file)
    assert [s.name for s in suite.scenarios] == ["step [overshoot]", "step [tight]", "step [stiff]"]
    assert [s.config for s in suite.scenarios] == ["overshoot", "tight", "stiff"]
    assert suite.scenarios[2].params == {"kp": 30.0}  # from the suite's own table
    result = run_suite(suite, tmp_path / "out", workers=0)
    assert [c.scenario.name for c in result.cases] == [s.name for s in suite.scenarios]
    assert all(c.status == "passed" for c in result.cases)
    kd = [read_manifest(c.log)["params"]["kd"] for c in result.cases]
    assert kd == [2.0, 6.0, 6.0]  # each ran with its own values
    assert [read_manifest(c.log)["config"] for c in result.cases] == ["overshoot", "tight", "stiff"]


def test_a_suite_naming_a_missing_configuration_is_rejected_when_it_loads(proj):
    suite_file = proj.path / "scenes" / "bad.toml"
    suite_file.write_text(
        "[[scenario]]\nname = 's'\nscene = 'scene.py'\nduration = 1\nconfig = 'summer'\n"
        "criteria = ['must_not: cart.x > 9']\n",
        encoding="utf-8",
    )
    with pytest.raises(SuiteError, match="no configuration named 'summer'"):
        load_suite(suite_file)


def test_compare_lines_up_the_values_and_marks_the_differences():
    rows = configs.compare(CONFIGS, {"kp": 14.0, "kd": 6.0})
    by = {r["param"]: r for r in rows}
    assert by["kd"] == {
        "param": "kd",
        "scene": 6.0,
        "overshoot": 2.0,
        "tight": 6.0,
        "differs": True,
    }
    assert by["kp"]["overshoot"] is None and by["kp"]["tight"] == 20.0 and by["kp"]["differs"]
    same = configs.compare({"a": {"kd": 6.0}, "b": {"kd": 6.0}}, {"kd": 6.0})
    assert not same[0]["differs"]
