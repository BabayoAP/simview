"""Monte Carlo and parameter sweeps (SE-08): run a scene file N times in parallel processes
with sampled or gridded parameters, and collect each trial's metrics into one table.

    import simview as sv

    if __name__ == "__main__":  # trials run in spawned processes
        res = sv.sweep(
            "scene.py",
            duration=60,
            params={"gust": sv.Uniform(0.5, 3.0), "gps_noise": sv.Normal(0.8, 0.2)},
            trials=50,
        )
        print(res["delivery_time"].mean())

Metrics come from the scene file (`scene.metric(name, fn)`) or are column names, whose last
logged value is taken. Each trial gets its own seed (`seed + trial`), and the parameter
samples are drawn up front from `seed`, so a sweep repeats exactly whatever the worker count.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

META_KEY = b"simview.sweep"
RESULTS_NAME = "results.parquet"
MANIFEST_NAME = "manifest.json"
JOURNAL_NAME = "trials.jsonl"  # one finished trial per line, so a sweep can resume (IR-07)
PLAN_NAME = "plan.json"


# Distributions live in core (SR-01 samples them at run start); re-exported here.
from simview.core.distributions import Choice, Distribution, Normal, Uniform  # noqa: E402, F401


# -- trial plan ------------------------------------------------------------------------------
def plan_trials(
    params: Mapping[str, Any] | None,
    grid: Mapping[str, Sequence[float]] | None,
    trials: int,
    seed: int,
) -> list[dict[str, float]]:
    """Every trial's parameter values: each grid point (the product of `grid`'s lists) is run
    `trials` times; `params` values are constants or distributions sampled per trial."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    params, grid = dict(params or {}), dict(grid or {})
    both = sorted(set(params) & set(grid))
    if both:
        raise ValueError(f"{', '.join(both)} given in both params and grid")
    for name, values in grid.items():
        if isinstance(values, str) or not len(values):
            raise ValueError(f"grid {name!r} needs a non-empty list of values")
    rng = np.random.Generator(np.random.PCG64(seed))
    points = list(itertools.product(*grid.values())) or [()]
    plan = []
    for point in points:
        for _ in range(trials):
            row = {k: float(v) for k, v in zip(grid, point, strict=True)}
            for name, spec in params.items():
                row[name] = spec.sample(rng) if hasattr(spec, "sample") else float(spec)
            plan.append(row)
    return plan


# -- one trial (runs in a worker process) ----------------------------------------------------
@dataclass
class TrialSpec:
    index: int
    scene: str
    duration: float
    params: dict[str, float]
    seed: int
    log: str
    keep_log: bool
    metrics: list[str] | None  # None: all the scene declares
    extra: dict[str, Callable[[Any], float]]  # picklable callables from the caller
    variations: dict[str, Any] | None = None  # SR-01/02 as data, added after the scene loads
    config: str | None = None  # IR-06: the named configuration, recorded in the manifest


def _remove(path: Path) -> None:
    """Delete a trial file, best effort: on Windows a scanner or indexer can hold a new file
    for a moment, and a leftover log must not fail the trial."""
    for attempt in range(5):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))


def run_trial(spec: TrialSpec) -> dict[str, Any]:
    """Load, run, and measure one trial. Errors are reported in the row, not raised."""
    from simview.runner.headless import load_scene
    from simview.runner.run import context_path, run

    row: dict[str, Any] = {"trial": spec.index, "seed": spec.seed, **spec.params}
    start = time.perf_counter()
    log = Path(spec.log)
    try:
        scene = load_scene(
            spec.scene,
            params=spec.params,
            seed=spec.seed,
            variations=spec.variations,
            config=spec.config,
        )
        result = run(scene, spec.duration, out=log)
        names = list(scene.metrics) if spec.metrics is None else spec.metrics
        values: dict[str, float] = {}
        for name in names:
            if name in scene.metrics:
                values[name] = float(scene.metrics[name](result))
            elif name in result.columns:
                values[name] = float(result[name][-1])
            else:
                raise KeyError(f"no metric or logged column {name!r}")
        for name, fn in spec.extra.items():
            values[name] = float(fn(result))
        row.update(values, status="ok", error="")
    except Exception as exc:  # noqa: BLE001 - one bad trial must not stop the sweep
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        row.update(status="error", error=tb)
    finally:
        if not spec.keep_log:
            _remove(log)
            _remove(context_path(log))
            shutil.rmtree(log.with_suffix(".perception"), ignore_errors=True)  # VW-09 side files
    row["wall_s"] = time.perf_counter() - start
    row["log"] = spec.log if spec.keep_log and row["status"] == "ok" else ""
    return row


# -- results ---------------------------------------------------------------------------------
class SweepResults:
    """A sweep's table: one row per trial with `trial`, `seed`, the parameters, the metrics,
    `status` ("ok" / "error"), `error`, `wall_s`, and `log` (the trial's Parquet log if kept)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.table = pq.read_table(self.path)
        meta = json.loads((self.table.schema.metadata or {}).get(META_KEY, b"{}"))
        self.params: list[str] = meta.get("params", [])
        self.metrics: list[str] = meta.get("metrics", [])
        self.scene: str = meta.get("scene", "")
        self.duration: float = meta.get("duration", 0.0)
        self.wall_s: float = meta.get("wall_s", 0.0)

    @classmethod
    def load(cls, path: str | Path) -> SweepResults:
        """Open a sweep's `results.parquet` (or the folder that holds it)."""
        p = Path(path)
        return cls(p / RESULTS_NAME if p.is_dir() else p)

    def __len__(self) -> int:
        return self.table.num_rows

    def __getitem__(self, column: str) -> np.ndarray:
        return self.table.column(column).to_numpy(zero_copy_only=False)

    @property
    def columns(self) -> list[str]:
        return list(self.table.column_names)

    @property
    def ok(self) -> np.ndarray:
        """Mask of the trials that finished without an error."""
        return self["status"] == "ok"

    def to_pandas(self) -> Any:  # noqa: ANN401 - pandas is optional, not a dependency
        return self.table.to_pandas()

    def __repr__(self) -> str:
        failed = int((~self.ok).sum())
        return (
            f"SweepResults({len(self)} trials, {failed} failed, params={self.params}, "
            f"metrics={self.metrics}, path={str(self.path)!r})"
        )


def _jsonable(v: Any) -> Any:  # noqa: ANN401
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _default_out() -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path("runs") / f"sweep-{stamp}"
    i = 1
    while path.exists():
        path = Path("runs") / f"sweep-{stamp}-{i}"
        i += 1
    return path


def _write(
    rows: list[dict[str, Any]], path: Path, params: list[str], metrics: list[str], meta: dict
) -> None:
    cols: dict[str, Any] = {
        "trial": pa.array([r["trial"] for r in rows], pa.int64()),
        "seed": pa.array([r["seed"] for r in rows], pa.int64()),
    }
    for name in [*params, *metrics]:
        cols[name] = pa.array([r.get(name, np.nan) for r in rows], pa.float64())
    for name in ("status", "error", "log"):
        cols[name] = pa.array([r[name] for r in rows], pa.string())
    cols["wall_s"] = pa.array([r["wall_s"] for r in rows], pa.float64())
    table = pa.table(cols)
    meta = {**meta, "params": params, "metrics": metrics}
    table = table.replace_schema_metadata({META_KEY: json.dumps(meta).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def sweep(
    scene: str | Path,
    duration: float,
    *,
    params: Mapping[str, Any] | None = None,
    grid: Mapping[str, Sequence[float]] | None = None,
    trials: int = 1,
    seed: int = 0,
    metrics: Sequence[str] | Mapping[str, Callable[[Any], float]] | None = None,
    workers: int | None = None,
    keep_logs: bool = False,
    out: str | Path | None = None,
    on_trial: Callable[[int, int, dict[str, Any]], None] | None = None,
    variations: Mapping[str, Any] | None = None,
    resume: bool = False,
    config: str | None = None,
    config_values: Mapping[str, Any] | None = None,
) -> SweepResults:
    """Run `scene` (a scene file) once per trial and return the results table (SE-08).

    `params`: name -> constant or distribution (`Uniform`, `Normal`, `Choice`), sampled per
    trial. `grid`: name -> list of values; every combination is run `trials` times. `metrics`:
    names of the scene's `scene.metric(...)`s or logged columns (last value), or a dict of
    name -> picklable `fn(run)`; by default every metric the scene declares. `workers`:
    processes (default: CPU count, at most the number of trials); 0 runs in this process.
    `keep_logs` keeps each trial's full Parquet log next to the results. `on_trial(done,
    total, row)` is called as each trial finishes. Results go to `out` (default
    `runs/sweep-<time>/`) as `results.parquet`. `variations`: randomizations and faults as
    data, `{"randomize": {...}, "faults": [...]}`, added to every trial's scene (SR-01/02);
    each trial draws its own from its seed. `resume=True` continues an interrupted sweep in
    `out`: trials already in its journal are kept, not run again (the plan must match).
    `config` names a configuration of the scene's project (IR-06): its values are constants
    under `params` and `grid`, and the name goes into every trial's manifest;
    `config_values` gives them directly when they don't live in a project (a suite's table)."""
    path = Path(scene).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no scene file {path}")
    if config:
        from simview.io.configs import resolve

        values = dict(config_values) if config_values is not None else resolve(config, path)
        cfg = {k: v for k, v in values.items() if k not in (grid or {})}
        lists = sorted(k for k, v in cfg.items() if isinstance(v, list) and k not in (params or {}))
        if lists:
            raise ValueError(
                f"configuration {config!r}: {', '.join(lists)} hold lists, but a sweep's "
                "parameters are single numbers; override them with --param"
            )
        params = {**cfg, **(params or {})}  # explicit params and grid axes win over the config
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    plan = plan_trials(params, grid, trials, seed)
    names: list[str] | None
    extra: dict[str, Callable[[Any], float]] = {}
    if metrics is None:
        names = None
    elif isinstance(metrics, Mapping):
        names, extra = [], dict(metrics)
    else:
        names = list(metrics)
    if resume and out is None:
        raise ValueError("resume needs the interrupted sweep's `out` folder")
    out_dir = Path(out) if out is not None else _default_out()
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_key = {
        "scene": str(path),
        "duration": float(duration),
        "seed": seed,
        "plan": plan,
        "variations": variations,
        "config": config,
    }
    plan_text = json.dumps(plan_key, sort_keys=True, default=str)
    journal = out_dir / JOURNAL_NAME
    finished: dict[int, dict[str, Any]] = {}
    if resume and journal.exists():
        saved = (
            (out_dir / PLAN_NAME).read_text(encoding="utf-8")
            if (out_dir / PLAN_NAME).exists()
            else ""
        )
        if saved != plan_text:
            raise ValueError(
                f"{out_dir} holds a different sweep; can't resume it with these settings"
            )
        for line in journal.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut short by the interruption
            finished[int(row["trial"])] = row
        # rewrite it clean, so a line cut short by the kill can't swallow the next one
        journal.write_text(
            "".join(json.dumps(r, default=_jsonable) + "\n" for r in finished.values()),
            encoding="utf-8",
        )
    else:
        journal.unlink(missing_ok=True)
    (out_dir / PLAN_NAME).write_text(plan_text, encoding="utf-8")
    specs = [
        TrialSpec(
            index=i,
            scene=str(path),
            duration=float(duration),
            params=values,
            seed=seed + i,
            log=str((out_dir / f"trial-{i:04d}.parquet").resolve()),
            keep_log=keep_logs,
            metrics=names,
            extra=extra,
            variations=dict(variations) if variations else None,
            config=config,
        )
        for i, values in enumerate(plan)
    ]
    n_workers = min(os.cpu_count() or 1, len(specs)) if workers is None else int(workers)
    start = time.perf_counter()
    rows: list[dict[str, Any]] = list(finished.values())
    todo = [s for s in specs if s.index not in finished]
    from simview.runner.progress import report

    report(len(rows), len(specs), "trials")

    def done(row: dict[str, Any]) -> None:
        rows.append(row)
        with journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=_jsonable) + "\n")
        report(len(rows), len(specs), "trials")
        if on_trial is not None:
            on_trial(len(rows), len(specs), row)

    if n_workers <= 0 or not todo:
        for spec in todo:
            done(run_trial(spec))
    else:
        n_workers = min(n_workers, len(todo))
        with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(run_trial, spec) for spec in todo]
            for fut in as_completed(futures):
                done(fut.result())
    rows.sort(key=lambda r: r["trial"])
    param_names = list(dict.fromkeys(k for r in plan for k in r))
    skip = {"trial", "seed", "status", "error", "wall_s", "log", *param_names}
    metric_names = list(dict.fromkeys(k for r in rows for k in r if k not in skip))
    if names:  # keep the caller's order, even for metrics every trial failed to produce
        metric_names = list(dict.fromkeys([*names, *metric_names]))
    meta = {
        "scene": str(path),
        "duration": float(duration),
        "seed": seed,
        "trials": len(specs),
        "workers": n_workers,
        "wall_s": time.perf_counter() - start,
    }
    results_path = out_dir / RESULTS_NAME
    _write(rows, results_path, param_names, metric_names, meta)
    from simview.runner.manifest import build_manifest

    manifest = build_manifest(scene_file=path)  # RP-01: the sweep's environment and sources
    manifest.update(seed=seed, duration=float(duration), plan=plan)
    text = json.dumps(manifest, indent=2) + "\n"
    (out_dir / MANIFEST_NAME).write_text(text, encoding="utf-8")
    return SweepResults(results_path)
