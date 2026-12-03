"""A learned policy in the loop (ML-05, ML-07): a rover steered toward a goal by two models.

    simview run examples/policy_in_the_loop.py --headless --duration 20

Open it in the app (File > Open Scene), run it, then add a *Policy distribution* plot (Plots
toolbar) and drag the `steer` group onto it: the bars show the steering policy's action
probabilities at the timeline cursor, so scrubbing replays what the policy "thought". Drag
`speed` onto another one for the Gaussian speed policy.

The models here are small NumPy functions so the example runs anywhere. A PyTorch module works
the same way: `scene.attach_model(net, input="rover", name="steer", kind="discrete", ...)`.
"""

import numpy as np

import simview as sv
from simview.core.scene import Context

GOAL = np.array([6.0, 4.0])
ACTIONS = ("left", "straight", "right")
TURN = {"left": 1.2, "straight": 0.0, "right": -1.2}  # yaw rate per action [rad/s]


class Rover(sv.Entity):
    """Unicycle: x, y [m], heading [rad]; inputs are speed [m/s] and yaw rate [rad/s]."""

    state_names = ("x", "y", "heading")
    state_units = {"x": "m", "y": "m", "heading": "rad"}

    def derivative(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        speed, yaw_rate = u if len(u) == 2 else (0.0, 0.0)
        return np.array([speed * np.cos(x[2]), speed * np.sin(x[2]), yaw_rate])


def steering_policy(obs: np.ndarray) -> np.ndarray:
    """Logits over (left, straight, right) from the heading error, like a trained classifier."""
    x, y, heading = obs
    bearing = np.arctan2(GOAL[1] - y, GOAL[0] - x)
    err = (bearing - heading + np.pi) % (2 * np.pi) - np.pi
    return np.array([4.0 * err, 1.5 - 4.0 * abs(err), -4.0 * err])


def speed_policy(obs: np.ndarray) -> dict[str, np.ndarray]:
    """A Gaussian over speed: slow down near the goal, less sure when far away."""
    dist = float(np.hypot(*(GOAL - obs[:2])))
    return {"mean": np.array([min(1.5, 0.6 * dist)]), "std": np.array([0.1 + 0.03 * dist])}


scene = sv.Scene(dt=0.01, seed=7)
scene.add_entity(Rover([0.0, 0.0, 0.0], name="rover"))
scene.attach_model(
    steering_policy, input="rover", name="steer", kind="discrete", labels=ACTIONS,
    logits=True, rate=20.0,
)  # fmt: skip
scene.attach_model(
    speed_policy, input="rover", name="speed", kind="gaussian", labels=["v"], rate=20.0
)


@scene.controller(rate=20.0)
def drive(t: float, state: sv.Scene, ctx: Context) -> dict[str, list[float]]:
    probs = ctx.models["steer"]
    probs = np.exp(probs - probs.max())
    probs /= probs.sum()
    action = ACTIONS[int(ctx.rng.choice(3, p=probs))]  # sample, like a stochastic policy
    v = ctx.models["speed"]
    speed = max(0.0, float(ctx.rng.normal(v["mean"][0], v["std"][0])))
    rover = state["rover"]
    pos = np.array([rover["x"], rover["y"], 0.0])
    heading = rover["heading"] + TURN[action] * 0.5
    ctx.draw.arrow(pos, pos + [np.cos(heading), np.sin(heading), 0.0], color="accent")
    ctx.draw.point([*GOAL, 0.0], color="state.success", size=12)
    return {"rover": [speed, TURN[action]]}
