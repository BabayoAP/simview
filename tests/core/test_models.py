"""ML-05: models in the loop (`scene.attach_model`), logged outputs, order and determinism."""

import numpy as np
import pytest

import simview as sv
from simview import Entity, Scene
from simview.core.models import softmax


class Cart(Entity):
    state_names = ("x", "v")

    def derivative(self, t, x, u):
        return np.array([x[1], float(u[0]) if len(u) else 0.0])


def _scene():
    scene = Scene(dt=0.01, seed=3)
    scene.add_entity(Cart([0.0, 0.0], name="cart"))
    return scene


def test_values_model_on_entity_state_is_logged(tmp_path):
    scene = _scene()
    scene.attach_model(lambda x: 2.0 * x, input="cart", name="double", labels=["x", "v"])

    @scene.controller()
    def push(t, state, ctx):
        return {"cart": [1.0]}

    run = sv.run(scene, 0.5, out=tmp_path / "r.parquet")
    x, out = run["cart.x"], run["double.x"]
    assert np.isnan(out[0])  # logged before the first tick: the model hasn't run yet
    # the model sees the state at the start of each tick; the log row is the end of it
    assert np.allclose(out[1:], 2.0 * x[:-1])


def test_models_run_before_controllers_and_feed_ctx():
    scene = _scene()
    seen = []

    @scene.controller()
    def policy(t, state, ctx):  # registered first, still runs after the model
        seen.append(ctx.models["gain"].copy())
        return {"cart": ctx.models["gain"][:1]}

    scene.attach_model(lambda x: x + 1.0, input="cart", name="gain", labels=2)

    from simview.core.scheduler import Sim

    sim = Sim(scene)
    sim.step()
    sim.step()
    assert np.allclose(seen[0], [1.0, 1.0])  # this tick's output, not a stale one
    assert len(seen) == 2


def test_discrete_policy_logs_probabilities_from_logits(tmp_path):
    scene = _scene()
    logits = np.array([2.0, 0.0, -1.0])
    scene.attach_model(
        lambda x: logits, input="cart", name="pi", kind="discrete",
        labels=["left", "stay", "right"], logits=True,
    )  # fmt: skip
    run = sv.run(scene, 0.05, out=tmp_path / "r.parquet")
    p = np.array([run[f"pi.p_{a}"][-1] for a in ("left", "stay", "right")])
    assert np.allclose(p, softmax(logits)) and np.isclose(p.sum(), 1.0)


def test_gaussian_policy_logs_mean_and_std(tmp_path):
    scene = _scene()
    scene.attach_model(
        lambda x: {"mean": [0.5, -0.5], "std": [0.1, 0.2]},
        input=lambda t, state, ctx: state["cart"].x,
        name="act", kind="gaussian", labels=["thrust", "steer"],
    )  # fmt: skip
    run = sv.run(scene, 0.05, out=tmp_path / "r.parquet")
    assert run["act.mu_thrust"][-1] == 0.5 and run["act.sigma_steer"][-1] == 0.2
    # tuples work too
    scene2 = _scene()
    scene2.attach_model(lambda x: ([1.0], [2.0]), input="cart", name="g", kind="gaussian",
                        labels=1)  # fmt: skip
    run2 = sv.run(scene2, 0.02, out=tmp_path / "r2.parquet")
    assert run2["g.mu_0"][-1] == 1.0 and run2["g.sigma_0"][-1] == 2.0


def test_rate_and_determinism(tmp_path):
    def build():
        scene = _scene()
        calls = []

        def noisy(x):
            calls.append(1)
            return np.array([x[0] + 0.0])

        @scene.controller()
        def push(t, state, ctx):
            return {"cart": [ctx.rng.normal()]}

        scene.attach_model(noisy, input="cart", name="m", labels=1, rate=10.0)
        return scene, calls

    scene, calls = build()
    a = sv.run(scene, 1.0, out=tmp_path / "a.parquet")
    assert len(calls) == 10  # 10 Hz over 1 s at dt = 0.01
    scene, _ = build()
    b = sv.run(scene, 1.0, out=tmp_path / "b.parquet")
    assert a.path.read_bytes() == b.path.read_bytes()


def test_validation():
    scene = _scene()
    with pytest.raises(ValueError, match="labels"):
        scene.attach_model(lambda x: x, input="cart")
    with pytest.raises(ValueError, match="kind"):
        scene.attach_model(lambda x: x, input="cart", labels=1, kind="boxes")
    with pytest.raises(ValueError, match="taken"):
        scene.attach_model(lambda x: x, input="cart", name="cart", labels=1)
    with pytest.raises(TypeError, match="callable"):
        scene.attach_model(3, input="cart", labels=1)
    with pytest.raises(ValueError, match="at most"):
        scene.attach_model(lambda x: x, input="cart", labels=40)
    with pytest.raises(ValueError, match="labels must be unique"):
        scene.attach_model(lambda x: x, input="cart", labels=["a", "a"])
    scene.attach_model(lambda x: x, input="missing", name="m", labels=1)
    from simview.core.scheduler import Sim

    with pytest.raises(KeyError, match="missing"):
        Sim(scene).step()


def test_dict_outputs_are_kept_not_logged():
    scene = _scene()
    boxes = {"boxes": np.zeros((2, 4)), "scores": np.ones(2)}
    scene.attach_model(lambda x: boxes, input="cart", name="det", labels=1)
    from simview.core.scheduler import Sim

    sim = Sim(scene)
    sim.step()
    assert sim.models["det"]["boxes"].shape == (2, 4)
    assert np.isnan(sim.model_values["det"][0])


def test_torch_module_runs_without_grad_and_batched(tmp_path):
    torch = pytest.importorskip("torch")
    net = torch.nn.Linear(2, 3)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        net.bias.zero_()
    scene = _scene()

    @scene.controller()
    def push(t, state, ctx):
        assert isinstance(ctx.models.get("net", np.zeros(3)), np.ndarray)
        return {"cart": [1.0]}

    scene.attach_model(net, input="cart", name="net", kind="discrete", labels=3, logits=True)
    run = sv.run(scene, 0.1, out=tmp_path / "r.parquet")
    p = np.array([run[f"net.p_{i}"][-1] for i in range(3)])
    assert np.isclose(p.sum(), 1.0)
    x, v = run["cart.x"][-2], run["cart.v"][-2]
    assert np.allclose(p, softmax(np.array([x, v, x + v])), atol=1e-6)
