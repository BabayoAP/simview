"""`simview run scene.py --headless` (SE-05 CLI) and loading `scene.py` files (SC-04)."""

from __future__ import annotations

import argparse
import runpy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simview.core.params import overrides
from simview.core.scene import Scene
from simview.runner.run import run


def load_scene(
    path: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    variations: Mapping[str, Any] | None = None,
    config: str | None = None,
) -> Scene:
    """Execute a scene file and return its module-level `scene` (a `simview.Scene`).

    `params` replaces the values the file declares (`scene.params.gust = 1.5`) while the file
    runs, so code that reads them during setup sees the new values (D-106). Naming a parameter
    the file doesn't declare is an error. `seed` replaces the scene's seed. `variations` adds
    randomizations and faults as data, `{"randomize": {...}, "faults": [...]}` (SR-01/02).
    `config` is the name of the named configuration (IR-06) whose values were passed as
    `params`; it's recorded in the run's manifest."""
    with overrides(params or {}) as used:
        namespace = runpy.run_path(str(path), run_name="__simview_scene__")
    scene = namespace.get("scene")
    if not isinstance(scene, Scene):
        raise TypeError(f"{path} must define a module-level `scene = simview.Scene(...)`")
    unknown = sorted(set(params or {}) - used)
    if unknown:
        known = ", ".join(scene.params) or "none"
        raise KeyError(f"{path} declares no parameter {', '.join(unknown)} (declared: {known})")
    if seed is not None:
        scene.seed = int(seed)
    scene.file = Path(path).resolve()
    scene.config = config
    if variations:
        scene.add_variations(variations.get("randomize"), variations.get("faults", ()))
    return scene


def parse_cli_variations(randomize: list[str], faults: list[str]) -> dict[str, Any] | None:
    """`--randomize` / `--fault` text to the data form `scene.add_variations` takes.

    `PATH=[scale|offset] [each] VALUE` and `KIND TARGET key=value ...`; values are numbers or
    distribution text (`uniform(a, b)`), so nothing is evaluated as code."""
    if not randomize and not faults:
        return None
    rand: dict[str, Any] = {}
    for item in randomize:
        path, sep, rest = item.partition("=")
        if not sep or not path.strip() or not rest.strip():
            raise ValueError(f"--randomize {item!r}: use PATH=VALUE")
        words = rest.split(None, 2)
        mode, each = "set", False
        while words and words[0] in ("scale", "offset", "set", "each"):
            w = words.pop(0)
            if w == "each":
                each = True
            else:
                mode = w
            if len(words) == 1 and " " in words[0]:
                words = words[0].split(None, 1)
        value = " ".join(words)
        rand[path.strip()] = {mode: value, "each": each}
    out_faults: list[dict[str, Any]] = []
    for item in faults:
        # Split on spaces outside parentheses, so `uniform(5, 20)` stays one token.
        tokens, depth, cur = [], 0, ""
        for ch in item:
            depth += ch == "("
            depth -= ch == ")"
            if ch.isspace() and depth == 0:
                if cur:
                    tokens.append(cur)
                cur = ""
            else:
                cur += ch
        if cur:
            tokens.append(cur)
        if len(tokens) < 2 or "=" in tokens[0] or "=" in tokens[1]:
            raise ValueError(f"--fault {item!r}: use 'KIND TARGET key=value ...'")
        table: dict[str, Any] = {"kind": tokens[0], "target": tokens[1]}
        for tok in tokens[2:]:
            k, sep, v = tok.partition("=")
            if not sep:
                raise ValueError(f"--fault {item!r}: {tok!r} is not key=value")
            if k == "name":
                table[k] = v
            elif k in ("start", "duration"):
                table[k] = v  # number or distribution text
            else:
                try:
                    table[k] = float(v)
                except ValueError:
                    raise ValueError(f"--fault {item!r}: {k} must be a number") from None
        out_faults.append(table)
    return {"randomize": rand, "faults": out_faults}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simview run", description="Run a scene file.")
    parser.add_argument("scene", type=Path, help="path to a scene.py file")
    parser.add_argument("--headless", action="store_true", help="no rendering (required for now)")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds (default 10)")
    parser.add_argument("--seed", type=int, help="override the scene's seed")
    parser.add_argument(
        "--config",
        metavar="NAME",
        help="a named configuration of the project the scene is in (IR-06)",
    )
    parser.add_argument("--out", type=Path, help="Parquet log path (default runs/<time>.parquet)")
    parser.add_argument(
        "--no-machine-info",
        action="store_true",
        help="leave OS, CPU and hostname out of the run manifest (RP-01)",
    )
    parser.add_argument(
        "--randomize",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="SR-01, repeatable: e.g. 'd*.mass=scale uniform(0.9, 1.1)' or "
        "'d0.gps.noise_std=normal(1, 0.2, lo=0)' (scale / offset / each prefixes)",
    )
    parser.add_argument(
        "--fault",
        action="append",
        default=[],
        metavar="'KIND TARGET [key=value ...]'",
        help="SR-02, repeatable: e.g. 'gps_outage d0.gps start=10 duration=10' or "
        "'rotor_loss d1 start=uniform(5,20) duration=5 rotor=2 fraction=0.6'",
    )
    args = parser.parse_args(argv)
    if args.no_machine_info:
        import os

        from simview.runner.manifest import NO_MACHINE_ENV

        os.environ[NO_MACHINE_ENV] = "1"
    if not args.headless:
        parser.error("live runs arrive with the viewport (M4); pass --headless")
    try:
        variations = parse_cli_variations(args.randomize, args.fault)
    except ValueError as exc:
        parser.error(str(exc))
    from simview.core.variation import VariationError
    from simview.io.configs import ConfigError, resolve

    try:
        params = resolve(args.config, args.scene) if args.config else None
        scene = load_scene(args.scene, variations=variations, params=params, config=args.config)
    except (VariationError, ConfigError, KeyError) as exc:
        print(f"simview run: error: {exc}", file=sys.stderr)
        return 2
    if args.seed is not None:
        scene.seed = args.seed
    result = run(scene, args.duration, out=args.out)
    print(f"{result.ticks} ticks in {result.wall_s:.2f} s (RTF {result.rtf:.1f}x) -> {result.path}")
    return 0
