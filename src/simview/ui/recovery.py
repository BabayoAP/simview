"""Autosave and crash recovery (IR-02), without Qt so it can be tested on its own.

Each app window writes its unsaved work to its own session folder under the recovery root:
`state.json` (who wrote it, when, which files) plus one copy of each unsaved script or diagram.
A clean close removes the folder. A folder whose process is gone was left by a crash or a kill;
the next start offers it back, with what changed against the saved file."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV = "SIMVIEW_RECOVERY"  # override the folder (tests, portable installs)
INTERVAL_S = 60  # IR-02: at least every 60 s ...
DEBOUNCE_S = 2  # ... and 2 s after the last edit, so a kill loses at most a moment of typing


def default_root() -> Path:
    override = os.environ.get(ENV)
    if override:
        return Path(override)
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "SimView" / "recovery"


@dataclass
class Item:
    """One unsaved document: `kind` "script" or "diagram", its file (None if never saved),
    and the recovered text."""

    kind: str
    path: str | None
    text: str

    @property
    def title(self) -> str:
        if self.path:
            return Path(self.path).name
        return "untitled.py" if self.kind == "script" else "untitled diagram"

    def changes(self) -> tuple[int, int]:
        """(lines added, lines removed) against the saved file (all added if none)."""
        old = _read(self.path).splitlines() if self.path else []
        added = removed = 0
        for line in difflib.unified_diff(old, self.text.splitlines(), lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        return added, removed

    def diff(self) -> str:
        old = _read(self.path).splitlines() if self.path else []
        label = self.path or self.title
        return "\n".join(
            difflib.unified_diff(
                old, self.text.splitlines(), f"{label} (saved)", f"{label} (recovered)", lineterm=""
            )
        )

    def summary(self) -> str:
        a, r = self.changes()
        if not self.path:
            return f"{self.title}: new, never saved ({a} lines)"
        return f"{self.title}: +{a} −{r} lines"


@dataclass
class Session:
    folder: Path
    pid: int
    project_key: str
    title: str
    saved_at: float
    items: list[Item] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # scene file, panel entries

    def describe(self) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.saved_at))
        return f"{self.title} (autosaved {when})"


def _read(path: str | None) -> str:
    try:
        return Path(path).read_text(encoding="utf-8") if path else ""
    except OSError:
        return ""


def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    from simview.runner.jobs import _alive as alive

    return alive(pid)


class Autosave:
    """The session folder of one window. `write(items, extra)` replaces what it holds."""

    def __init__(self, project_key: str, title: str, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()
        self.project_key, self.title = project_key, title
        self.folder = self.root / f"session-{os.getpid()}-{int(time.time() * 1000)}"
        self.last_write = 0.0

    def write(self, items: list[Item], extra: dict[str, Any] | None = None) -> None:
        if not items and not extra:
            self.clear()
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        files = []
        for k, it in enumerate(items):
            name = f"{k}-{it.kind}.txt"
            (self.folder / name).write_text(it.text, encoding="utf-8")
            files.append({"kind": it.kind, "path": it.path, "file": name})
        for old in self.folder.glob("*.txt"):
            if old.name not in {f["file"] for f in files}:
                old.unlink()
        state = {
            "pid": os.getpid(),
            "project_key": self.project_key,
            "title": self.title,
            "saved_at": time.time(),
            "items": files,
            "extra": extra or {},
        }
        tmp = self.folder / "state.tmp"
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, self.folder / "state.json")  # never a half-written state
        self.last_write = time.monotonic()

    def clear(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def load_session(folder: Path) -> Session | None:
    try:
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        items = [
            Item(f["kind"], f.get("path"), (folder / f["file"]).read_text(encoding="utf-8"))
            for f in state.get("items", [])
        ]
        return Session(
            folder,
            int(state["pid"]),
            str(state.get("project_key", "")),
            str(state.get("title", "")),
            float(state.get("saved_at", 0)),
            items,
            dict(state.get("extra") or {}),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def orphaned_sessions(root: str | Path | None = None) -> list[Session]:
    """Sessions left by a SimView that is no longer running (crashed or killed), newest first.
    Empty or unreadable leftovers are removed."""
    root = Path(root) if root is not None else default_root()
    found: list[Session] = []
    for folder in sorted(root.glob("session-*")) if root.is_dir() else []:
        s = load_session(folder)
        if s is None or (not s.items and not s.extra):
            if s is None or not _alive(s.pid):
                shutil.rmtree(folder, ignore_errors=True)
            continue
        if not _alive(s.pid):
            found.append(s)
    return sorted(found, key=lambda s: -s.saved_at)


def discard(session: Session) -> None:
    shutil.rmtree(session.folder, ignore_errors=True)
