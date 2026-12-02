"""Notes saved with a run (IR-05): text annotations and pinned data tips.

They live beside the log as `<run>.notes.json`, so the Parquet file itself is never rewritten:
`{"annotations": [{"t": 1.2, "y": 0.5, "text": "...", "signal": "d0.z"}],
"tips": [{"t": 1.2, "signal": "d0.z"}]}`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SUFFIX = ".notes.json"


@dataclass
class Annotation:
    t: float
    text: str
    y: float | None = None
    signal: str | None = None


@dataclass
class DataTip:
    t: float
    signal: str


@dataclass
class RunNotes:
    annotations: list[Annotation] = field(default_factory=list)
    tips: list[DataTip] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.annotations or self.tips)

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotations": [asdict(a) for a in self.annotations],
            "tips": [asdict(d) for d in self.tips],
        }


def notes_path(run: str | Path) -> Path:
    p = Path(run)
    return p.with_name(p.stem + SUFFIX)


def load_notes(run: str | Path) -> RunNotes:
    """The run's notes; empty when it has none or the file can't be read."""
    path = notes_path(run)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return RunNotes()
    notes = RunNotes()
    for a in raw.get("annotations", []):
        try:
            notes.annotations.append(
                Annotation(float(a["t"]), str(a["text"]), a.get("y"), a.get("signal"))
            )
        except (KeyError, TypeError, ValueError):
            continue
    for d in raw.get("tips", []):
        try:
            notes.tips.append(DataTip(float(d["t"]), str(d["signal"])))
        except (KeyError, TypeError, ValueError):
            continue
    return notes


def save_notes(run: str | Path, notes: RunNotes) -> Path | None:
    """Write the notes beside the run (or remove the file when there are none)."""
    path = notes_path(run)
    if not notes:
        path.unlink(missing_ok=True)
        return None
    path.write_text(json.dumps(notes.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path
