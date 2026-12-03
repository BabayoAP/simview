"""The Jobs panel (IR-07): sweeps, suites and long headless runs in the background, with
progress, ETA, cancel, re-run and resume; plus the no-code dialogs that start them."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QSpinBox,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simview.runner import jobs as jb
from simview.ui.panels import EmptyState
from simview.ui.runs_panel import _button
from simview.ui.theme import tokens

ENV = "SIMVIEW_JOBS"  # override the jobs folder (tests)
POLL_MS = 500
COLUMNS = ("Job", "Status", "Progress", "ETA")
STATUS_TEXT = {
    jb.QUEUED: "Queued",
    jb.RUNNING: "Running",
    jb.DONE: "Done",
    jb.FAILED: "Failed",
    jb.CANCELLED: "Cancelled",
    jb.INTERRUPTED: "Interrupted",
}


def default_folder() -> Path:
    override = os.environ.get(ENV)
    if override:
        return Path(override)
    from simview.ui.recovery import default_root

    return default_root().parent / "jobs"


def fmt_eta(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(round(seconds))
    return (
        f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
    )


class JobsPanel(QWidget):
    """The queue view. `finished(job)` fires as each job ends; `open_result(job)` when the user
    asks for its results."""

    finished = Signal(object)  # Job
    open_result = Signal(object)  # Job
    new_sweep = Signal()
    new_suite = Signal()

    def __init__(self, manager: jb.JobManager | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.manager = manager or jb.JobManager(default_folder())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        s = tokens.SPACING
        bar.setContentsMargins(s[1], s[0], s[1], s[0])
        bar.setSpacing(s[0])
        self.buttons = {
            "sweep": _button(
                self, "dices", "Start a Monte Carlo sweep of the open scene", "Sweep…"
            ),
            "suite": _button(self, "list-checks", "Run a scenario test suite (.toml)", "Suite…"),
            "cancel": _button(self, "circle-stop", "Cancel the selected job"),
            "rerun": _button(self, "rotate-ccw", "Run the selected job again"),
            "resume": _button(self, "list-restart", "Resume the selected interrupted job"),
            "open": _button(self, "folder-open", "Open the selected job's results"),
            "output": _button(self, "file-text", "Show what the selected job printed"),
            "clear": _button(self, "circle-x", "Remove finished jobs from the list"),
        }
        actions: dict[str, Callable[[], object]] = {
            "sweep": self.new_sweep.emit,
            "suite": self.new_suite.emit,
            "cancel": lambda: self._each(self.manager.cancel),
            "rerun": lambda: self._each(self.manager.rerun),
            "resume": lambda: self._each(self.manager.resume),
            "open": lambda: [self.open_result.emit(j) for j in self.selected()],
            "output": self.show_output,
            "clear": self.clear_finished,
        }
        for key, b in self.buttons.items():
            b.clicked.connect(lambda _c=False, f=actions[key]: (f(), self.refresh()))
            bar.addWidget(b)
            if key == "suite":
                bar.addStretch(1)
        lay.addLayout(bar)
        self.banner = QLabel(self)  # interrupted jobs, offered for resume
        self.banner.setWordWrap(True)
        self.banner.setContentsMargins(s[1], s[0], s[1], s[0])
        self.banner.setProperty("role", "secondary")
        resume_all = _button(self, "list-restart", "Resume every interrupted job", "Resume all")
        resume_all.clicked.connect(lambda _c=False: self.resume_interrupted())
        self.resume_all = resume_all
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, s[1], 0)
        row.addWidget(self.banner, 1)
        row.addWidget(resume_all)
        lay.addLayout(row)
        self.tree = QTreeWidget(self)
        self.tree.setRootIsDecorated(False)
        self.tree.setHeaderLabels(list(COLUMNS))
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.itemDoubleClicked.connect(lambda item, _c: self._double_clicked(item))
        self.tree.itemSelectionChanged.connect(self._enable)
        self.empty = EmptyState(
            "list-checks",
            "No background jobs. Sweeps and test suites run here while you keep working.",
            "New Sweep…",
            self.new_sweep.emit,
        )
        self.stack = QStackedWidget(self)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.tree)
        lay.addWidget(self.stack, 1)
        self.items: dict[str, QTreeWidgetItem] = {}
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.refresh()

    # -- queue ---------------------------------------------------------------------------------
    def submit(self, job: jb.Job) -> jb.Job:
        job = self.manager.submit(job)
        self.refresh()
        return job

    def poll(self) -> list[jb.Job]:
        done = self.manager.poll()
        for job in done:
            self.finished.emit(job)
        self.refresh()
        return done

    def resume_interrupted(self) -> None:
        for job in self.manager.interrupted():
            self.manager.resume(job.id)
        self.refresh()

    def clear_finished(self) -> None:
        self.manager.clear_finished()
        self.refresh()

    def selected(self) -> list[jb.Job]:
        ids = [i.data(0, Qt.ItemDataRole.UserRole) for i in self.tree.selectedItems()]
        return [self.manager.get(i) for i in ids if i is not None]

    def _each(self, fn: Callable[[str], object]) -> None:
        for job in self.selected():
            fn(job.id)

    def _double_clicked(self, item: QTreeWidgetItem) -> None:
        job = self.manager.get(item.data(0, Qt.ItemDataRole.UserRole))
        if job.status == jb.DONE or job.status == jb.FAILED and job.kind == "suite":
            self.open_result.emit(job)
        else:
            self.show_output(job)

    def show_output(self, job: jb.Job | None = None) -> QDialog | None:
        job = job or next(iter(self.selected()), None)
        if job is None:
            return None
        d = QDialog(self)
        d.setWindowTitle(f"Output · {job.title}")
        text = QPlainTextEdit(d)
        text.setReadOnly(True)
        text.setProperty("role", "mono")
        text.setPlainText(self.manager.output(job) or "(nothing printed yet)")
        v = QVBoxLayout(d)
        v.addWidget(text)
        d.resize(*tokens.TEXT_DIALOG_SIZE)
        d.show()
        return d

    # -- view ----------------------------------------------------------------------------------
    def refresh(self) -> None:
        now = time.time()
        live = {j.id for j in self.manager.jobs}
        for jid in list(self.items):
            if jid not in live:
                self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(self.items.pop(jid)))
        for job in self.manager.jobs:
            item = self.items.get(job.id)
            if item is None:
                item = QTreeWidgetItem(self.tree)
                item.setData(0, Qt.ItemDataRole.UserRole, job.id)
                self.items[job.id] = item
            item.setText(0, job.title)
            item.setToolTip(0, "simview " + " ".join(job.args))
            item.setText(1, STATUS_TEXT.get(job.status, job.status))
            item.setToolTip(1, job.message)
            active = job.status in (jb.RUNNING, jb.QUEUED)
            bar = self.tree.itemWidget(item, 2)
            if active and not isinstance(bar, QProgressBar):  # a bar only while it moves
                bar = QProgressBar(self.tree)
                bar.setTextVisible(True)
                self.tree.setItemWidget(item, 2, bar)
            elif not active and bar is not None:
                self.tree.removeItemWidget(item, 2)
                bar = None
            count = (
                f"{job.done}/{job.total}" if job.total else (f"{job.done} done" if job.done else "")
            )
            item.setText(2, "" if active else count)
            if isinstance(bar, QProgressBar):
                if job.total:
                    bar.setRange(0, job.total)
                    bar.setValue(min(job.done, job.total))
                    bar.setFormat(count)
                else:
                    bar.setRange(0, 0)  # busy: no total known
            item.setText(3, fmt_eta(job.eta(now)))
        waiting = self.manager.interrupted()
        self.banner.setText(
            f"{len(waiting)} job(s) stopped when SimView closed unexpectedly: "
            + ", ".join(j.title for j in waiting)
            + ". Resume continues where they stopped."
            if waiting
            else ""
        )
        self.stack.setCurrentWidget(self.tree if self.manager.jobs else self.empty)
        self.banner.setVisible(bool(waiting))
        self.resume_all.setVisible(bool(waiting))
        self._enable()

    def _enable(self) -> None:
        sel = self.selected()
        st = {j.status for j in sel}
        self.buttons["cancel"].setEnabled(bool(st & {jb.QUEUED, jb.RUNNING}))
        self.buttons["rerun"].setEnabled(bool(sel) and not st & {jb.QUEUED, jb.RUNNING})
        self.buttons["resume"].setEnabled(
            any(j.status in (jb.INTERRUPTED, jb.CANCELLED) and j.resume_args for j in sel)
        )
        self.buttons["open"].setEnabled(any(j.status == jb.DONE for j in sel))
        self.buttons["output"].setEnabled(len(sel) == 1)


class SweepDialog(QDialog):
    """No-code sweep set-up: duration, trials, seed, and per-parameter values or distributions
    (blank keeps the scene's value). The Faults & Variations entries can be included."""

    def __init__(
        self,
        scene: Path,
        params: Mapping[str, Any],
        variations: Mapping[str, Any] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"New Sweep · {scene.name}")
        self.scene = scene
        self.variations = variations
        form = QFormLayout(self)
        self.duration = QDoubleSpinBox(self)
        self.duration.setRange(0.01, 1e6)
        self.duration.setValue(30.0)
        self.duration.setSuffix(" s")
        self.trials = QSpinBox(self)
        self.trials.setRange(1, 100_000)
        self.trials.setValue(50)
        self.seed = QSpinBox(self)
        self.seed.setRange(0, 2**31 - 1)
        form.addRow("Duration per trial", self.duration)
        form.addRow("Trials", self.trials)
        form.addRow("Seed", self.seed)
        self.params: dict[str, QLineEdit] = {}
        numeric = {k: v for k, v in params.items() if isinstance(v, int | float)}
        if numeric:
            form.addRow(QLabel("Parameters: a value or e.g. uniform(0.5, 3), normal(1, 0.2)"))
        for name, value in numeric.items():
            edit = QLineEdit(self)
            edit.setPlaceholderText(f"{value:g} (scene value)")
            form.addRow(name, edit)
            self.params[name] = edit
        self.use_variations = QCheckBox("Include the Faults && Variations entries", self)
        self.use_variations.setChecked(bool(variations))
        self.use_variations.setEnabled(bool(variations))
        form.addRow(self.use_variations)
        self.error = QLabel(self)
        self.error.setProperty("role", "secondary")
        form.addRow(self.error)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        box.button(QDialogButtonBox.StandardButton.Ok).setText("Start in Background")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)

    def param_args(self) -> list[str]:
        from simview.core.distributions import from_text

        out = []
        for name, edit in self.params.items():
            text = edit.text().strip()
            if text:
                from_text(text, name)  # checked here, so a typo is caught before the job starts
                out += ["--param", f"{name}={text}"]
        return out

    def accept(self) -> None:
        try:
            self.param_args()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()

    def job(self, out: Path, folder: Path) -> jb.Job:
        extra = self.param_args()
        if self.use_variations.isChecked() and self.variations:
            folder.mkdir(parents=True, exist_ok=True)
            vfile = folder / f"variations-{int(time.time() * 1000)}.json"
            vfile.write_text(json.dumps(self.variations), encoding="utf-8")
            extra += ["--variations", str(vfile)]
        duration, trials = self.duration.value(), self.trials.value()
        return jb.sweep_job(self.scene, duration, trials, out, seed=self.seed.value(), extra=extra)
