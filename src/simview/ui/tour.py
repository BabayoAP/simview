"""The guided first run (IR-09): open a template → run → plot → add a fault → compare.

A small card in the corner of the window says what to do next and moves on by itself when the
user has done it (it watches the window; nothing is done for them unless they press *Show
me*). It can be skipped at any time, and it isn't shown again once finished or skipped."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from simview.ui.theme import tokens

if TYPE_CHECKING:
    from simview.ui.main_window import MainWindow

SETTING = "tour/done"
CHECK_MS = 300


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    text: str
    action: str  # what "Show me" triggers
    done: Callable[[MainWindow], bool]


def _scene_ready(w: MainWindow) -> bool:
    return w.client is not None and w.client.description is not None


def _ran(w: MainWindow) -> bool:
    return w.history is not None and w.history.n > 10 or w.opened_run is not None


def _plotted(w: MainWindow) -> bool:
    return w.plots is not None and any(p.names for p in w.plots.plots)


def _fault_applied(w: MainWindow) -> bool:
    data = w.robustness.user_data() or {}
    return bool(data.get("faults")) and w.variations_applied


def _compared(w: MainWindow) -> bool:
    return w.plots is not None and bool(w.plots.overlays)


STEPS: tuple[Step, ...] = (
    Step("template", "Open a template",
         "From the start screen, open a template: Drone Delivery is a good first one.",
         "file.start", _scene_ready),
    Step("run", "Run it",
         "Press Run in the toolbar (or Space). Let it fly for a few seconds, then pause.",
         "sim.run", _ran),
    Step("plot", "Plot a signal",
         "In Signals (left), double-click a signal, for example a drone's z, to plot it.",
         "view.focus.signals", _plotted),
    Step("fault", "Add a fault",
         "In Faults & Variations (right), press Add Fault…, pick GPS outage, then Apply.",
         "sim.add_fault", _fault_applied),
    Step("compare", "Compare the runs",
         "Run again with the fault. Then in Runs, select the earlier run and press Plot: "
         "it's drawn dashed next to this one.",
         "view.focus.runs", _compared),
)  # fmt: skip


class TourCard(QFrame):
    """The card. `finished(completed)` fires when the tour ends (True: all steps done)."""

    finished = Signal(bool)

    def __init__(self, window: MainWindow, parent: QWidget | None = None) -> None:
        super().__init__(parent or window)
        self.setObjectName("TourCard")
        self.window_ = window
        self.index = 0
        s = tokens.SPACING
        v = QVBoxLayout(self)
        v.setContentsMargins(s[2], s[2], s[2], s[2])
        v.setSpacing(s[1])
        self.counter = QLabel(self)
        self.counter.setProperty("role", "secondary")
        self.title = QLabel(self)
        self.title.setProperty("role", "title")
        self.text = QLabel(self)
        self.text.setWordWrap(True)
        row = QHBoxLayout()
        self.show_me = QPushButton("Show me", self)
        self.show_me.clicked.connect(lambda _c=False: self._show_me())
        self.skip = QPushButton("Skip tour", self)
        self.skip.clicked.connect(lambda _c=False: self.end(False))
        row.addWidget(self.show_me)
        row.addStretch(1)
        row.addWidget(self.skip)
        for w in (self.counter, self.title, self.text):
            v.addWidget(w)
        v.addLayout(row)
        self.setFixedWidth(tokens.TOUR_CARD_WIDTH)
        self.timer = QTimer(self)
        self.timer.setInterval(CHECK_MS)
        self.timer.timeout.connect(self.check)
        self._show_step()

    @property
    def step(self) -> Step | None:
        return STEPS[self.index] if self.index < len(STEPS) else None

    def start(self) -> None:
        self.place()
        self.show()
        self.raise_()
        self.timer.start()
        self.check()

    def check(self) -> None:
        """Move past every step the user has done (one per call keeps the order clear)."""
        step = self.step
        if step is None:
            return
        try:
            done = step.done(self.window_)
        except Exception:  # noqa: BLE001 - a half-loaded window is just "not yet"
            done = False
        if done:
            self.index += 1
            self._show_step()

    def _show_step(self) -> None:
        step = self.step
        if step is None:
            self.counter.setText("Guided tour")
            self.title.setText("You're set")
            self.text.setText(
                "That's the core loop: build, run, plot, break it, compare. Press F1 in any "
                "panel for its help page; Ctrl+K finds every command."
            )
            self.show_me.hide()
            self.skip.setText("Close")
            self.timer.stop()
            return
        self.counter.setText(f"Guided tour · {self.index + 1} of {len(STEPS)}")
        self.title.setText(step.title)
        self.text.setText(step.text)
        self.adjustSize()

    def _show_me(self) -> None:
        step = self.step
        if step is not None:
            self.window_.actions_.get(step.action).trigger()

    def end(self, completed: bool | None = None) -> None:
        self.timer.stop()
        self.hide()
        self.finished.emit(self.step is None if completed is None else completed)

    def place(self) -> None:
        """Top right of the central area, clear of the viewport's own controls."""
        central = self.window_.central_pages
        pad = tokens.SPACING[3]
        top_right = central.mapTo(self.window_, central.rect().topRight())
        self.adjustSize()
        self.move(top_right.x() - self.width() - pad, top_right.y() + pad)
