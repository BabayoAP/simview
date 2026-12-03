"""Named configurations (IR-06): sets of scene parameter values such as "heavy payload" or
"winter", stored in the project (`project.json`, key `configs`) and used by the app, `simview
run --config`, sweeps and suites (`config = "winter"`). Nothing here imports Qt.

A configuration is a plain `{parameter: value}` dict, applied as parameter overrides when the
scene loads, so code that reads `scene.params.x` during setup sees the configured value."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simview.io import project as proj

KEY = "configs"
ACTIVE_KEY = "active_config"
_NAME = re.compile(r"^[^\s/\\\[\]][^/\\\[\]]*$")


class ConfigError(ValueError):
    pass


def check_name(name: str) -> str:
    name = name.strip()
    if not name or not _NAME.match(name):
        raise ConfigError(f"configuration name {name!r}: use a short name without slashes or []")
    return name


def check_values(name: str, values: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, v in values.items():
        ok = isinstance(v, bool | int | float) or (
            isinstance(v, list | tuple) and v and all(isinstance(x, int | float) for x in v)
        )
        if not ok:
            raise ConfigError(
                f"configuration {name!r}: {key} must be a number or a list of numbers"
            )
        out[str(key)] = list(v) if isinstance(v, tuple) else v
    return out


def project_folder(path: str | Path) -> Path | None:
    """The `.svproj` folder that holds `path` (a scene, suite or the folder itself)."""
    p = Path(path).resolve()
    for folder in (p, *p.parents):
        if folder.suffix == proj.SUFFIX and proj.is_project(folder):
            return folder
    return None


def read(folder: str | Path) -> dict[str, dict[str, Any]]:
    """The configurations stored in a project folder."""
    manifest = Path(folder) / proj.MANIFEST
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    raw = data.get(KEY) or {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


def of(project: proj.Project) -> dict[str, dict[str, Any]]:
    raw = project.extra.get(KEY) or {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


def store(project: proj.Project, configs: Mapping[str, Mapping[str, Any]]) -> None:
    """Put `configs` into the project (saved with the next `project.save()`)."""
    clean = {check_name(n): check_values(n, v) for n, v in configs.items()}
    if clean:
        project.extra[KEY] = clean
    else:
        project.extra.pop(KEY, None)
    if project.extra.get(ACTIVE_KEY) not in clean:
        project.extra.pop(ACTIVE_KEY, None)


def active(project: proj.Project) -> str | None:
    name = project.extra.get(ACTIVE_KEY)
    return name if name in of(project) else None


def set_active(project: proj.Project, name: str | None) -> None:
    if name is None:
        project.extra.pop(ACTIVE_KEY, None)
    elif name not in of(project):
        raise ConfigError(f"no configuration named {name!r}")
    else:
        project.extra[ACTIVE_KEY] = name


def resolve(
    name: str,
    near: str | Path,
    tables: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The parameter values of configuration `name`: from `tables` (a suite's own `[configs]`)
    first, else from the project that holds `near` (a scene or suite file)."""
    if tables and name in tables:
        return check_values(name, tables[name])
    folder = project_folder(near)
    found = read(folder) if folder is not None else {}
    if name not in found:
        have = sorted({*(tables or {}), *found})
        where = f"the project {folder.name}" if folder is not None else "no project around it"
        raise ConfigError(
            f"no configuration named {name!r} ({where}; "
            f"configurations: {', '.join(have) if have else 'none'})"
        )
    return check_values(name, found[name])


def compare(
    configs: Mapping[str, Mapping[str, Any]], base: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Rows for a side-by-side table: one per parameter any configuration sets, with the
    scene's own value (`base`) and each configuration's value (None where it keeps the
    scene's), and `differs` when the configurations don't all agree."""
    base = base or {}
    names = sorted({k for c in configs.values() for k in c})
    rows = []
    for key in names:
        vals = {n: c.get(key) for n, c in configs.items()}
        effective = [v if v is not None else base.get(key) for v in vals.values()]
        rows.append(
            {
                "param": key,
                "scene": base.get(key),
                **vals,
                "differs": any(e != effective[0] for e in effective[1:]),
            }
        )
    return rows
