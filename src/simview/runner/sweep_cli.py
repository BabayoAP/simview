"""`simview sweep scene.py --duration 30 --trials 200 ...`: a Monte Carlo sweep (SE-08) from
the command line, so the app's job manager (IR-07) and scripts can run one without Python.
`--resume` continues an interrupted sweep in its `--out` folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from simview.core.distributions import from_text
from simview.runner.headless import parse_cli_variations
from simview.runner.montecarlo import sweep


def _value(text: str) -> Any:  # noqa: ANN401
    return from_text(text, "--param")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="simview sweep", description="Run a Monte Carlo sweep.")
    p.add_argument("scene", type=Path, help="path to a scene.py file")
    p.add_argument("--duration", type=float, required=True, help="seconds per trial")
    p.add_argument("--trials", type=int, default=1, help="trials (per grid point), default 1")
    p.add_argument("--seed", type=int, default=0, help="base seed (trial i uses seed + i)")
    p.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="repeatable: a number or a distribution, e.g. 'gust=uniform(0.5, 3)'",
    )
    p.add_argument(
        "--grid", action="append", default=[], metavar="NAME=V1,V2,...", help="repeatable"
    )
    p.add_argument(
        "--config",
        metavar="NAME",
        help="a named configuration of the scene's project (IR-06); --param and --grid win",
    )
    p.add_argument("--metric", action="append", default=[], help="repeatable (default: all)")
    p.add_argument("--workers", type=int, help="processes (default: CPU count; 0 = in process)")
    p.add_argument("--out", type=Path, help="results folder (default runs/sweep-<time>)")
    p.add_argument("--keep-logs", action="store_true", help="keep every trial's Parquet log")
    p.add_argument("--resume", action="store_true", help="continue an interrupted sweep in --out")
    p.add_argument("--randomize", action="append", default=[], metavar="PATH=VALUE")
    p.add_argument("--fault", action="append", default=[], metavar="'KIND TARGET ...'")
    p.add_argument(
        "--variations",
        type=Path,
        help="a JSON file with randomizations and faults as data (the app's panel writes one)",
    )
    args = p.parse_args(argv)
    try:
        params = {}
        for item in args.param:
            name, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"--param {item!r}: use NAME=VALUE")
            params[name.strip()] = _value(value.strip())
        grid = {}
        for item in args.grid:
            name, sep, values = item.partition("=")
            if not sep:
                raise ValueError(f"--grid {item!r}: use NAME=V1,V2,...")
            grid[name.strip()] = [float(v) for v in values.split(",") if v.strip()]
        variations = parse_cli_variations(args.randomize, args.fault)
        if args.variations is not None:
            data = json.loads(args.variations.read_text(encoding="utf-8"))
            variations = variations or {"randomize": {}, "faults": []}
            variations["randomize"].update(data.get("randomize") or {})
            variations["faults"] += list(data.get("faults") or [])
    except (ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 2

    def show(done: int, total: int, row: dict[str, Any]) -> None:
        mark = "ok " if row.get("status") == "ok" else "ERR"
        print(f"[{done}/{total}] {mark} trial {row['trial']}", flush=True)

    try:
        res = sweep(
            args.scene,
            args.duration,
            params=params or None,
            grid=grid or None,
            trials=args.trials,
            seed=args.seed,
            metrics=args.metric or None,
            workers=args.workers,
            keep_logs=args.keep_logs,
            out=args.out,
            on_trial=show,
            variations=variations,
            resume=args.resume,
            config=args.config,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:  # ConfigError is a ValueError
        print(f"error: {exc}")
        return 2
    failed = int((~res.ok).sum())
    print(f"{len(res)} trials, {failed} failed: {res.path}")
    return 1 if failed else 0
