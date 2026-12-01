"""Parameter distributions (SE-08, ST-01, SR-01) and their plain-data forms.

The same distribution can be written three ways, so a sweep, a test suite, a scene file, the
command line and the GUI all share one vocabulary (D-149):

    sv.Uniform(0.9, 1.1)          {"uniform": [0.9, 1.1]}          "uniform(0.9, 1.1)"
    sv.Normal(0.8, 0.2, lo=0)     {"normal": [0.8, 0.2], "lo": 0}  "normal(0.8, 0.2, lo=0)"
    sv.Choice([1, 2, 3])          {"choice": [1, 2, 3]}            "choice(1, 2, 3)"
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Uniform:
    """Uniform on [lo, hi)."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not self.hi > self.lo:
            raise ValueError(f"Uniform needs hi > lo, got {self.lo}, {self.hi}")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.lo, self.hi))


@dataclass(frozen=True)
class Normal:
    """Gaussian with this mean and standard deviation, optionally clipped to [lo, hi] (for
    quantities that can't go negative, like a noise level)."""

    mean: float
    std: float
    lo: float | None = None
    hi: float | None = None

    def __post_init__(self) -> None:
        if self.std < 0:
            raise ValueError(f"Normal needs std >= 0, got {self.std}")

    def sample(self, rng: np.random.Generator) -> float:
        v = float(rng.normal(self.mean, self.std))
        lo = -np.inf if self.lo is None else self.lo
        hi = np.inf if self.hi is None else self.hi
        return float(np.clip(v, lo, hi))


@dataclass(frozen=True)
class Choice:
    """One of these values, equally likely."""

    values: tuple[float, ...]

    def __init__(self, values: Sequence[float]) -> None:
        if not len(values):
            raise ValueError("Choice needs at least one value")
        object.__setattr__(self, "values", tuple(float(v) for v in values))

    def sample(self, rng: np.random.Generator) -> float:
        return self.values[int(rng.integers(len(self.values)))]


Distribution = Uniform | Normal | Choice


class DistributionError(ValueError):
    """A distribution written as data (TOML, JSON, CLI text) that can't be read."""


def from_data(value: Any, where: str = "value") -> float | Distribution:  # noqa: ANN401
    """A number or a distribution from its data form: a number, a `{uniform|normal|choice}`
    table, its text form (`"uniform(0.9, 1.1)"`), or a distribution object (returned as is)."""
    if isinstance(value, Uniform | Normal | Choice):
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        return from_text(value, where)
    if isinstance(value, Mapping):
        kinds = [k for k in ("uniform", "normal", "choice") if k in value]
        if len(kinds) != 1:
            raise DistributionError(
                f"{where}: give one of uniform / normal / choice, got {dict(value)}"
            )
        args = value[kinds[0]]
        try:
            if kinds[0] == "uniform":
                lo, hi = args
                return Uniform(float(lo), float(hi))
            if kinds[0] == "normal":
                mean, std = args
                lo_, hi_ = value.get("lo"), value.get("hi")
                return Normal(
                    float(mean),
                    float(std),
                    None if lo_ is None else float(lo_),
                    None if hi_ is None else float(hi_),
                )
            return Choice([float(v) for v in args])
        except (TypeError, ValueError) as exc:
            raise DistributionError(f"{where}: {exc}") from None
    raise DistributionError(
        f"{where}: a number, a uniform/normal/choice table, or text like 'uniform(0.9, 1.1)'"
    )


_CALL = re.compile(r"^\s*(uniform|normal|choice)\s*\((.*)\)\s*$", re.I | re.S)


def from_text(text: str, where: str = "value") -> float | Distribution:
    """`"1.5"`, `"uniform(0.9, 1.1)"`, `"normal(0.8, 0.2, lo=0)"` or `"choice(1, 2, 3)"`."""
    try:
        return float(text)
    except ValueError:
        pass
    m = _CALL.match(text)
    if not m:
        raise DistributionError(
            f"{where}: {text!r} is not a number or uniform(a, b) / normal(mean, std) / "
            "choice(a, b, ...)"
        )
    kind = m.group(1).lower()
    args: list[float] = []
    kw: dict[str, float] = {}
    try:
        for part in filter(None, (p.strip() for p in m.group(2).split(","))):
            if "=" in part:
                k, v = (x.strip() for x in part.split("=", 1))
                if kind != "normal" or k not in ("lo", "hi"):
                    raise DistributionError(f"{where}: unknown option {k!r} in {text!r}")
                kw[k] = float(v)
            else:
                args.append(float(part))
    except ValueError as exc:
        raise DistributionError(f"{where}: {exc} in {text!r}") from None
    data: dict[str, Any] = {kind: args, **kw}
    return from_data(data, where)


def to_data(value: float | Distribution) -> Any:  # noqa: ANN401
    """The JSON form of a number or distribution (for run metadata and the GUI)."""
    if isinstance(value, Uniform):
        return {"uniform": [value.lo, value.hi]}
    if isinstance(value, Normal):
        out: dict[str, Any] = {"normal": [value.mean, value.std]}
        if value.lo is not None:
            out["lo"] = value.lo
        if value.hi is not None:
            out["hi"] = value.hi
        return out
    if isinstance(value, Choice):
        return {"choice": list(value.values)}
    return float(value)


def sample(value: float | Distribution, rng: np.random.Generator) -> float:
    """A number as is, or one draw from a distribution."""
    return float(value) if isinstance(value, int | float) else value.sample(rng)


__all__ = [
    "Choice",
    "Distribution",
    "DistributionError",
    "Normal",
    "Uniform",
    "from_data",
    "from_text",
    "sample",
    "to_data",
]
