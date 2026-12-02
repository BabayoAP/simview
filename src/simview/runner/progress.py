"""Progress for background jobs (IR-07). A job started by the app's job manager gets the
environment variable `SIMVIEW_PROGRESS` naming a file; long commands (sweeps, suites) write
`{"done": k, "total": n, "label": "..."}` there as they go. Outside a job this does nothing."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

ENV = "SIMVIEW_PROGRESS"


def report(done: int, total: int, label: str = "") -> None:
    target = os.environ.get(ENV)
    if not target:
        return
    path = Path(target)
    tmp = path.with_name(path.name + ".tmp")
    data = {"done": int(done), "total": int(total), "label": label, "time": time.time()}
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # progress is a nicety; never fail the job over it


def read(path: str | Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
