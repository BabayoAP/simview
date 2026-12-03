"""Scene spec <-> `scene.py`.

The builder owns one block between two marker comments; everything outside it is the user's
and is never touched. The block carries the spec as one JSON comment line, so the builder can
open the file again and show exactly what it wrote (hand edits *inside* the block are replaced
on the next save)."""

from __future__ import annotations

import json
import pprint
from pathlib import Path
from typing import Any

from simview.builder.catalog import SHAPES, entity_catalog, sensor_catalog
from simview.builder.spec import EntitySpec, SceneSpec

BEGIN = (
    "# >>> simview scene builder (edit in the Scene Builder; code outside this block is yours) >>>"
)
END = "# <<< simview scene builder <<<"
SPEC_PREFIX = "# spec: "
RESERVED = {"scene", "sv", "p"}


class BuilderError(ValueError):
    pass


def _py(v: Any, refs: dict[str, str]) -> str:  # noqa: ANN401
    if isinstance(v, dict) and set(v) == {"ref"}:
        return refs[v["ref"]]
    if isinstance(v, list | tuple):
        inner = ", ".join(_py(x, refs) for x in v)
        return f"({inner},)" if len(v) == 1 else f"({inner})"
    return repr(v)


def _call_args(args: dict[str, Any], refs: dict[str, str], order: list[str]) -> list[str]:
    keys = [k for k in order if k in args] + [k for k in args if k not in order]
    return [f"{k}={_py(args[k], refs)}" for k in keys]


def _ordered(entities: list[EntitySpec]) -> list[EntitySpec]:
    """Entities that others refer to come first (a Quadrotor's `wind=`)."""
    done: list[EntitySpec] = []
    names: set[str] = set()
    pending = list(entities)
    while pending:
        progressed = False
        for e in list(pending):
            deps = {v["ref"] for v in e.args.values() if isinstance(v, dict) and "ref" in v}
            if deps <= names | {e.name}:
                done.append(e)
                names.add(e.name)
                pending.remove(e)
                progressed = True
        if not progressed:
            raise BuilderError(
                "entities refer to each other in a circle: " + ", ".join(p.name for p in pending)
            )
    return done


def render(spec: SceneSpec) -> str:
    """The marker block for `spec` (raises BuilderError if the spec can't be written)."""
    problems = spec.problems() + [
        f"{e.name!r} is reserved" for e in spec.entities if e.name in RESERVED
    ]
    if problems:
        raise BuilderError("; ".join(problems))
    entity_types = {t.name: t for t in entity_catalog()}
    sensor_types = {t.name: t for t in sensor_catalog()}
    imports = {"import simview as sv"}
    body: list[str] = [f"scene = sv.Scene(dt={spec.dt!r}, seed={spec.seed!r})"]
    if spec.ground:
        body.append("scene.add_ground()")
    for name, value in spec.params.items():
        body.append(f"scene.params.{name} = {value!r}")
    refs = {e.name: e.name for e in spec.entities}
    for e in _ordered(spec.entities):
        if e.kind == "shape":
            shape = next((s for s in SHAPES if s.name == e.type), None)
            if shape is None:
                raise BuilderError(f"{e.name}: unknown shape {e.type!r}")
            required = [f.name for f in shape.fields if f.required]
            missing = [r for r in required if r not in e.args]
            if missing:
                raise BuilderError(f"{e.name}: set {', '.join(missing)}")
            head = [repr(e.name)] + [_py(e.args[r], refs) for r in required]
            rest = _call_args({k: v for k, v in e.args.items() if k not in required}, refs, [])
            body.append(f"scene.add_{e.type}({', '.join(head + rest)})")
            continue
        info = entity_types.get(e.type)
        if info is None:
            raise BuilderError(f"{e.name}: unknown entity type {e.type!r}")
        mod, _, cls = info.module.partition(":")
        imports.add(f"from {mod} import {cls}")
        order = [f.name for f in info.fields]
        args = _call_args(e.args, refs, order) + [f"name={e.name!r}"]
        body.append(f"{e.name} = scene.add_entity({cls}({', '.join(args)}))")
        for s in e.sensors:
            sinfo = sensor_types.get(s.type)
            if sinfo is None:
                raise BuilderError(f"{e.name}.{s.name}: unknown sensor {s.type!r}")
            rate = s.args.get(
                "rate", next((f.default for f in sinfo.fields if f.name == "rate"), None)
            )
            if rate:
                ticks = 1.0 / (float(rate) * spec.dt)
                if abs(ticks - round(ticks)) > 1e-9 or round(ticks) < 1:
                    raise BuilderError(
                        f"{e.name}.{s.name}: rate {rate:g} Hz must divide 1/dt = {1 / spec.dt:g} Hz"
                    )
            smod, _, scls = sinfo.module.partition(":")
            imports.add(f"from {smod} import {scls}")
            sargs = _call_args(s.args, refs, [f.name for f in sinfo.fields]) + [f"name={s.name!r}"]
            body.append(f"{e.name}_{s.name} = {e.name}.attach({scls}({', '.join(sargs)}))")
    if spec.randomize or spec.faults:
        parts = []
        if spec.randomize:
            parts.append("randomize=" + pprint.pformat(spec.randomize, width=84, sort_dicts=False))
        if spec.faults:
            parts.append("faults=" + pprint.pformat(spec.faults, width=84, sort_dicts=False))
        body.append("scene.add_variations(\n    " + ",\n    ".join(parts) + ",\n)")
    if spec.diagram:
        rate = f", rate={spec.diagram_rate!r}" if spec.diagram_rate else ""
        body.append(f"scene.add_diagram({spec.diagram!r}{rate})")
    spec_line = SPEC_PREFIX + json.dumps(spec.to_json(), separators=(",", ":"))
    return "\n".join(
        [
            BEGIN,
            spec_line,
            *sorted(imports, key=lambda s: (s.startswith("from"), s)),
            "",
            *body,
            END,
        ]
    )


def _split(text: str) -> tuple[str, str, str] | None:
    """(before, block, after) around the marker block, or None if the file has none."""
    a, b = text.find(BEGIN), text.find(END)
    if a < 0 or b < a:
        return None
    return text[:a], text[a : b + len(END)], text[b + len(END) :]


def read_scene(path: str | Path) -> SceneSpec | None:
    """The spec a builder block in `path` holds; None if the file has no block."""
    parts = _split(Path(path).read_text(encoding="utf-8"))
    if parts is None:
        return None
    for line in parts[1].splitlines():
        if line.startswith(SPEC_PREFIX):
            try:
                return SceneSpec.from_json(json.loads(line[len(SPEC_PREFIX) :]))
            except (ValueError, KeyError, TypeError) as exc:
                raise BuilderError(f"the builder block's spec line is damaged ({exc})") from None
    raise BuilderError("the builder block has no spec line")


NEW_FILE = '''"""{title}

Built with the Scene Builder. The block below is rewritten when you save in the builder;
everything outside it is yours: add controllers, functions and plots here.
"""

{block}

# -- your code below ------------------------------------------------------------------------
'''


def write_scene(path: str | Path, spec: SceneSpec, *, title: str = "A SimView scene") -> Path:
    """Write `spec` into `path`: a new file, or the existing builder block replaced with the
    code outside it kept byte for byte. A file with no builder block is never overwritten."""
    path = Path(path)
    block = render(spec)
    if path.exists():
        parts = _split(path.read_text(encoding="utf-8"))
        if parts is None:
            raise BuilderError(
                f"{path.name} was not made by the Scene Builder (it has no builder block), "
                "so it's left alone; save to a new file instead"
            )
        text = parts[0] + block + parts[2]
    else:
        text = NEW_FILE.format(title=title, block=block)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
