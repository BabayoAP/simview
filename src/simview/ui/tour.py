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
    """One step. `text` and `action` may depend on the open scene (a callable of the window);
    a step whose `applies` is False for the open scene is skipped, so the tour only ever asks
    for things this template can do."""

    key: str
    title: str
    text: str | Callable[[MainWindow], str]
    action: str | Callable[[MainWindow], str]  # what "Show me" triggers
    done: Callable[[MainWindow], bool]
    applies: Callable[[MainWindow], bool] = lambda _w: True

    def text_for(self, w: MainWindow) -> str:
        return self.text(w) if callable(self.text) else self.text

    def action_for(self, w: MainWindow) -> str:
        return self.action(w) if callable(self.action) else self.action


def _scene_ready(w: MainWindow) -> bool:
    return w.client is not None and w.client.description is not None


def _ran(w: MainWindow) -> bool:
    return w.history is not None and w.history.n > 10 or w.opened_run is not None


def _plotted(w: MainWindow) -> bool:
    return w.plots is not None and any(p.names for p in w.plots.plots)


def _targets(w: MainWindow) -> dict:
    return (getattr(w.robustness, "info", None) or {}).get("targets", {}) or {}


def _suggest_fault(w: MainWindow) -> tuple[str, str] | None:
    """A fault this scene really has a target for, as (kind, target); the Add Fault dialog's
    own rules: a sensor fault needs a sensor (GPS outage needs a GPS), rotor loss a quadrotor."""
    from simview.ui.robustness_panel import FAULT_ORDER

    t = _targets(w)
    kinds = t.get("fault_kinds", {})
    sensor_kinds, entity_kinds = kinds.get("sensor", []), kinds.get("entity", [])
    pool = sorted(
        {*sensor_kinds, *entity_kinds},
        key=lambda k: FAULT_ORDER.index(k) if k in FAULT_ORDER else 99,
    )
    for kind in pool:
        for e in t.get("entities", []):
            if kind in sensor_kinds:
                for s in e["sensors"]:
                    if kind != "gps_outage" or s["type"] == "GPS":
                        return kind, f"{e['name']}.{s['name']}"
            elif kind != "rotor_loss" or e["type"] == "Quadrotor":
                return kind, e["name"]
    return None


def _can_fault(w: MainWindow) -> bool:
    return _suggest_fault(w) is not None


def _can_vary(w: MainWindow) -> bool:
    return not _can_fault(w) and bool(_targets(w).get("entities") or _targets(w).get("world"))


def _perturbed(w: MainWindow) -> bool:
    data = w.robustness.user_data() or {}
    return bool(data.get("faults") or data.get("randomize")) and w.variations_applied


def _fault_text(w: MainWindow) -> str:
    from simview.ui.robustness_panel import FAULT_LABELS

    pick = _suggest_fault(w)
    if pick is None:
        return "In Faults & Variations (right), press Add Fault…, then Apply."
    kind, target = pick
    return (
        f"In Faults & Variations (right), press Add Fault…, pick {FAULT_LABELS.get(kind, kind)} "
        f"on {target}, then Apply."
    )


def _compared(w: MainWindow) -> bool:
    return w.plots is not None and bool(w.plots.overlays)


STEPS: tuple[Step, ...] = (
    Step("template", "Open a template",
         "From the start screen, open any template. Drone Delivery is a good first one.",
         "file.start", _scene_ready),
    Step("run", "Run it",
         "Press Run in the toolbar (or Space). Let it run for a few seconds, then pause.",
         "sim.run", _ran),
    Step("plot", "Plot a signal",
         "In Signals (left), double-click any signal to plot it.",
         "view.focus.signals", _plotted),
    Step("fault", "Add a fault", _fault_text, "sim.add_fault", _perturbed, _can_fault),
    Step("vary", "Add a variation",
         "In Faults & Variations (right), press Add Variation…, pick a parameter to vary "
         "(the default scales it by ±10 %), then Apply.",
         "sim.add_variation", _perturbed, _can_vary),
    Step("compare", "Compare the runs",
         lambda w: (
             "Run again"
             + (" with the change" if _perturbed(w) else "")
             + ". Then in Runs, select the earlier run and press Plot: it's drawn dashed "
             "next to this one."
         ),
         "view.focus.runs", _compared),
)  # fmt: skip


def _safe_applies(step: Step, w: MainWindow) -> bool:
    try:
        return step.applies(w)
    except Exception:  # noqa: BLE001
        return True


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
        """The current step, past any that don't apply to the open scene."""
        while self.index < len(STEPS):
            try:
                applies = STEPS[self.index].applies(self.window_)
            except Exception:  # noqa: BLE001 - a half-loaded scene: ask again next tick
                applies = True
            if applies:
                return STEPS[self.index]
            self.index += 1
        return None

    def _count(self) -> tuple[int, int]:
        """(step number, steps that apply) for the counter."""
        w = self.window_
        applicable = [i for i, s in enumerate(STEPS) if i < self.index or _safe_applies(s, w)]
        return sum(1 for i in applicable if i <= self.index), len(applicable)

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
        else:
            self._refresh_text(step)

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
        n, total = self._count()
        self.counter.setText(f"Guided tour · {n} of {total}")
        self.title.setText(step.title)
        self.text.setText(step.text_for(self.window_))
        self.adjustSize()

    def _refresh_text(self, step: Step) -> None:
        """The wording follows the scene (a template opened after the card appeared)."""
        try:
            text = step.text_for(self.window_)
        except Exception:  # noqa: BLE001
            return
        if text != self.text.text():
            self.text.setText(text)
            self.adjustSize()

    def _show_me(self) -> None:
        step = self.step
        if step is not None:
            self.window_.actions_.get(step.action_for(self.window_)).trigger()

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
