"""Models in the loop (ML-05): run a learned model every tick and log what it outputs.

`scene.attach_model(model, input=...)` runs `model` at its own rate before the scene's
controllers, so they (and their debug draws) read its newest output as `ctx.models[name]`.
Its outputs are logged like any signal, grouped under the model's name in the Signals panel:

- `kind="values"` (default): up to MAX_LOGGED numbers, `<name>.<label>`.
- `kind="discrete"`: action probabilities, `<name>.p_<label>` (`logits=True` applies softmax).
- `kind="gaussian"`: a continuous policy returning `(mean, std)` or `{"mean", "std"}`,
  `<name>.mu_<label>` and `<name>.sigma_<label>`.

The Plots panel's Distribution plot (ML-07) draws `discrete` and `gaussian` models at the
timeline cursor. `model` is any callable taking a NumPy array, or a PyTorch module (detected
without importing torch; run under `torch.no_grad()`, with a batch dimension added and removed
when `batch=True`). Nothing here imports torch unless the model is a torch module."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from simview.core.scene import Context, Scene

KINDS = ("values", "discrete", "gaussian")
MAX_LOGGED = 32  # outputs logged per model; bigger outputs (images, detections) are kept only
#                  in ctx.models
_LABEL = re.compile(r"^[A-Za-z0-9_]+$")

InputFn = Callable[[float, "Scene", "Context"], Any]


def is_torch_module(model: Any) -> bool:  # noqa: ANN401
    """True for a torch.nn.Module, without importing torch."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(model, torch.nn.Module)


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) - np.max(x)
    e = np.exp(z)
    return e / e.sum()


@dataclass
class ModelRun:
    """One attached model: how to feed it and how its output is logged."""

    name: str
    model: Any
    input: str | InputFn
    kind: str
    labels: tuple[str, ...]
    logits: bool
    batch: bool

    def channels(self) -> list[str]:
        if self.kind == "discrete":
            return [f"{self.name}.p_{lab}" for lab in self.labels]
        if self.kind == "gaussian":
            mu = [f"{self.name}.mu_{lab}" for lab in self.labels]
            return mu + [f"{self.name}.sigma_{lab}" for lab in self.labels]
        return [f"{self.name}.{lab}" for lab in self.labels]

    # ---- one tick ----------------------------------------------------------------------
    def feed(self, t: float, scene: Scene, ctx: Context) -> Any:  # noqa: ANN401
        src = self.input
        if callable(src):
            return src(t, scene, ctx)
        streams = ctx.streams
        if src in streams:
            value = streams[src].latest()
            return getattr(value, "rgb", value)  # a camera Frame feeds its image
        if src in scene.entities:
            return scene.entities[src].x.copy()
        raise KeyError(f"model {self.name!r}: input {src!r} is not a stream or an entity")

    def infer(self, x: Any) -> Any:  # noqa: ANN401
        if not is_torch_module(self.model):
            return _numpy(self.model(x))
        import torch

        with torch.no_grad():
            tx = torch.as_tensor(np.asarray(x), dtype=torch.float32)
            out = self.model(tx.unsqueeze(0) if self.batch else tx)
        out = _numpy(out)
        if self.batch:
            out = _unbatch(out)
        return out

    def values(self, out: Any) -> np.ndarray:  # noqa: ANN401
        """The logged numbers, in channels() order (NaN where missing)."""
        n = len(self.labels)
        if self.kind == "gaussian":
            if isinstance(out, Mapping):
                mean, std = out["mean"], out["std"]
            else:
                mean, std = out
            flat = np.concatenate([_flat(mean, n), _flat(std, n)])
            return flat
        if isinstance(out, Mapping):
            return np.full(n, np.nan)  # dict outputs (e.g. detections) aren't logged
        v = _flat(out, n)
        if self.kind == "discrete" and self.logits:
            v = softmax(v)
        return v

    def __call__(self, t: float, scene: Scene, ctx: Context) -> None:
        x = self.feed(t, scene, ctx)
        if x is None:  # e.g. a camera stream before its first frame: keep the last output
            return
        out = self.infer(x)
        ctx.sim.models[self.name] = out
        ctx.sim.model_values[self.name] = self.values(out)


def _numpy(out: Any) -> Any:  # noqa: ANN401
    """Tensors (and tuples / dicts of them) to NumPy."""
    if isinstance(out, Mapping):
        return {k: _numpy(v) for k, v in out.items()}
    if isinstance(out, tuple | list):
        return type(out)(_numpy(v) for v in out)
    if hasattr(out, "detach"):
        return out.detach().cpu().numpy()
    return out


def _unbatch(out: Any) -> Any:  # noqa: ANN401
    if isinstance(out, Mapping):
        return {k: _unbatch(v) for k, v in out.items()}
    if isinstance(out, tuple | list):
        return type(out)(_unbatch(v) for v in out)
    a = np.asarray(out)
    return a[0] if a.ndim and a.shape[0] == 1 else a


def _flat(x: Any, n: int) -> np.ndarray:  # noqa: ANN401
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(v) >= n:
        return v[:n].copy()
    return np.concatenate([v, np.full(n - len(v), np.nan)])


def make_labels(labels: Sequence[str] | int | None, kind: str) -> tuple[str, ...]:
    if labels is None:
        raise ValueError(
            "pass labels= (names, or the number of outputs) so the outputs can be logged"
        )
    if isinstance(labels, int):
        if labels < 1:
            raise ValueError("labels must be a positive count or a list of names")
        labels = [str(i) for i in range(labels)]
    out = tuple(str(lab) for lab in labels)
    width = 2 * len(out) if kind == "gaussian" else len(out)
    if width > MAX_LOGGED:
        raise ValueError(f"at most {MAX_LOGGED} logged outputs per model, got {width}")
    if len(set(out)) != len(out) or not all(_LABEL.match(lab) for lab in out):
        raise ValueError(f"labels must be unique letters, digits and _: {out}")
    return out


def nan_values(n: int) -> np.ndarray:
    return np.full(n, math.nan)
