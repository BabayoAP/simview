"""The Faults & Variations panel (SR-01, SR-02): randomize the world and inject faults without
writing code.

The sim process reports what the scene offers (entities, sensors, their numeric parameters)
and what it declares itself. The panel lists both: the scene file's own entries are read-only,
the user's are added with dialogs that only offer real targets, and "Apply" reloads the scene
with them (the same data form as a suite's `[scenario.randomize]` / `[[scenario.fault]]`, so a
setup tried here can be pasted into a test suite). "New seed" draws a different world. After
each reset the "This run" column shows the drawn values and fault windows.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simview.core.variation import (
    VariationError,
    default_fault_name,
    fault_from_data,
    randomization_from_data,
)
from simview.ui import theme
from simview.ui.panels import EmptyState
from simview.ui.theme import icon, tokens

DATA = Qt.ItemDataRole.UserRole
FAULT_LABELS = {
    "gps_outage": "GPS outage",
    "dropout": "Sensor dropout",
    "freeze": "Frozen reading",
    "bias": "Bias step",
    "noise": "Noise burst",
    "stuck": "Stuck actuator",
    "rotor_loss": "Rotor loss",
    "command_delay": "Command delay",
}
FAULT_HELP = {
    "gps_outage": "No position fixes: estimators coast on the IMU until it ends.",
    "dropout": "The sensor sends nothing; readers keep its last value.",
    "freeze": "The sensor keeps sending its last good value (a stuck reading).",
    "bias": "A constant offset is added to every reading (one value or one per field).",
    "noise": "Extra white noise (std) on every reading.",
    "stuck": "The actuator holds the command it had when the fault began.",
    "rotor_loss": "One rotor loses part of its thrust; rotors 0-3 are front-right, back-left, "
    "front-left, back-right.",
    "command_delay": "Commands reach the actuator late.",
}
FAULT_ORDER = (
    "gps_outage",
    "dropout",
    "freeze",
    "bias",
    "noise",
    "rotor_loss",
    "stuck",
    "command_delay",
)
OPTION_LABELS = {
    "rotor": "Rotor (0-3)",
    "fraction": "Thrust lost (0-1)",
    "arm": "Arm length [m]",
    "yaw_coeff": "Yaw drag [N m/N]",
    "value": "Bias (1 or per field)",
    "std": "Noise std",
    "delay": "Delay [s]",
}
MODES = (("set", "Set to"), ("scale", "Scale by"), ("offset", "Add"))
DIST_HINT = "e.g. 1.5, uniform(0.9, 1.1), normal(0, 0.05), choice(0, 0.01)"


def _button(parent: QWidget, ic: str, tip: str, text: str = "") -> QToolButton:
    b = QToolButton(parent)
    b.setIcon(icon(ic))
    b.setIconSize(QSize(tokens.ICON_SIZE_TOOLBAR, tokens.ICON_SIZE_TOOLBAR))
    b.setToolTip(tip)
    b.setAutoRaise(True)
    if text:
        b.setText(text)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    return b


def _text(value: Any) -> str:  # noqa: ANN401
    """A distribution's data form as the text users type (`uniform(0.9, 1.1)`)."""
    if isinstance(value, Mapping):
        for kind in ("uniform", "normal", "choice"):
            if kind in value:
                args = ", ".join(f"{v:g}" for v in value[kind])
                extra = "".join(f", {k}={value[k]:g}" for k in ("lo", "hi") if k in value)
                return f"{kind}({args}{extra})"
        for mode, label in MODES:
            if mode in value:
                each = ", each element" if value.get("each") else ""
                return f"{label.lower()} {_text(value[mode])}{each}"
    if isinstance(value, float | int):
        return f"{value:g}"
    if isinstance(value, list):
        return "[" + ", ".join(f"{v:.4g}" for v in value) + "]"
    return str(value)


def _num(text: str) -> Any:  # noqa: ANN401
    try:
        return float(text)
    except ValueError:
        return text.strip()


def glob_groups(targets: Mapping[str, Any]) -> list[str]:
    """`d*`-style patterns for entities that share a type and a name prefix (one draw each)."""
    by_type: dict[str, list[str]] = {}
    for e in targets.get("entities", []):
        by_type.setdefault(e["type"], []).append(e["name"])
    out = []
    for names in by_type.values():
        if len(names) > 1:
            prefix = os.path.commonprefix(names)
            if prefix:
                out.append(prefix + "*")
    return out


# -- dialogs -------------------------------------------------------------------------------------
class FaultDialog(QDialog):
    """Pick a fault kind, a target the scene really has, a window, and the kind's options."""

    def __init__(self, targets: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Fault")
        self.targets = targets
        self.result_data: dict[str, Any] | None = None
        form = QFormLayout(self)
        self.kind = QComboBox(self)
        kinds = targets.get("fault_kinds", {})
        offered = {*kinds.get("sensor", []), *kinds.get("entity", [])}
        for k in sorted(offered, key=lambda k: FAULT_ORDER.index(k) if k in FAULT_ORDER else 99):
            self.kind.addItem(FAULT_LABELS.get(k, k), k)
        self.help = QLabel(self)
        self.help.setProperty("role", "secondary")
        self.help.setWordWrap(True)
        self.target = QComboBox(self)
        self.start = QLineEdit("5", self)
        self.start.setToolTip("Seconds, or a distribution: " + DIST_HINT)
        self.duration = QLineEdit("10", self)
        self.duration.setPlaceholderText("to the end of the run")
        self.duration.setToolTip("Seconds (blank: to the end), or a distribution")
        self.probability = QDoubleSpinBox(self)
        self.probability.setRange(0.0, 1.0)
        self.probability.setSingleStep(0.1)
        self.probability.setValue(1.0)
        self.probability.setToolTip("Chance the fault happens in a run")
        self.options_box = QWidget(self)
        self.options_form = QFormLayout(self.options_box)
        self.options_form.setContentsMargins(0, 0, 0, 0)
        self.options: dict[str, QLineEdit] = {}
        self.error = QLabel(self)
        self.error.setProperty("role", "error")
        self.error.setWordWrap(True)
        form.addRow("Fault", self.kind)
        form.addRow(self.help)
        form.addRow("Target", self.target)
        form.addRow("Start [s]", self.start)
        form.addRow("Duration [s]", self.duration)
        form.addRow("Probability", self.probability)
        form.addRow(self.options_box)
        form.addRow(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.kind.currentIndexChanged.connect(lambda _i: self._kind_changed())
        self._kind_changed()

    def _kind_changed(self) -> None:
        kind = self.kind.currentData()
        self.help.setText(FAULT_HELP.get(kind, ""))
        sensor_kinds = self.targets.get("fault_kinds", {}).get("sensor", [])
        self.target.clear()
        for e in self.targets.get("entities", []):
            if kind in sensor_kinds:
                for s in e["sensors"]:
                    if kind != "gps_outage" or s["type"] == "GPS":
                        self.target.addItem(
                            f"{e['name']}.{s['name']}  ({s['type']})", f"{e['name']}.{s['name']}"
                        )
            elif kind != "rotor_loss" or e["type"] == "Quadrotor":
                self.target.addItem(f"{e['name']}  ({e['type']})", e["name"])
        while self.options_form.rowCount():
            self.options_form.removeRow(0)
        self.options = {}
        for name, default in self.targets.get("fault_options", {}).get(kind, {}).items():
            edit = QLineEdit("" if default is None else f"{default:g}", self.options_box)
            if default is None:
                edit.setPlaceholderText("required")
            self.options[name] = edit
            self.options_form.addRow(OPTION_LABELS.get(name, name), edit)
        self.error.setText("" if self.target.count() else "The scene has no target for this fault.")

    def data(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind.currentData(),
            "target": self.target.currentData() or "",
            "start": _num(self.start.text()),
        }
        if self.duration.text().strip():
            out["duration"] = _num(self.duration.text())
        if self.probability.value() < 1.0:
            out["probability"] = self.probability.value()
        for name, edit in self.options.items():
            text = edit.text().strip()
            if text:
                parts = [p for p in text.replace(",", " ").split() if p]
                vals = [float(p) for p in parts]
                out[name] = vals[0] if len(vals) == 1 else vals
        return out

    def accept(self) -> None:
        try:
            data = self.data()
            if not data["target"]:
                raise VariationError("pick a target")
            fault_from_data(data)
        except (VariationError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.result_data = data
        super().accept()


class VariationDialog(QDialog):
    """Pick an entity (or a group like `d*`), optionally one of its sensors, a numeric
    parameter, and how to vary it."""

    def __init__(self, targets: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Variation")
        self.targets = targets
        self.result_path = ""
        self.result_value: dict[str, Any] | None = None
        self.entities = {e["name"]: e for e in targets.get("entities", [])}
        form = QFormLayout(self)
        self.entity = QComboBox(self)
        for g in glob_groups(targets):
            self.entity.addItem(f"{g}  (each one)", g)
        for name, e in self.entities.items():
            self.entity.addItem(f"{name}  ({e['type']})", name)
        if targets.get("world"):
            self.entity.addItem("world  (MuJoCo)", "world")
        self.sensor = QComboBox(self)
        self.attribute = QComboBox(self)
        self.attribute.setEditable(True)
        self.mode = QComboBox(self)
        for key, label in MODES:
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(1)  # scale: the common "+-10 %" case
        self.value = QLineEdit("uniform(0.9, 1.1)", self)
        self.value.setToolTip(DIST_HINT)
        self.each = QCheckBox("Separate draw for each element (vectors)", self)
        self.error = QLabel(self)
        self.error.setProperty("role", "error")
        self.error.setWordWrap(True)
        form.addRow("Applies to", self.entity)
        form.addRow("Part", self.sensor)
        form.addRow("Parameter", self.attribute)
        form.addRow("How", self.mode)
        form.addRow("Value", self.value)
        form.addRow(self.each)
        form.addRow(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.entity.currentIndexChanged.connect(lambda _i: self._entity_changed())
        self.sensor.currentIndexChanged.connect(lambda _i: self._sensor_changed())
        self._entity_changed()

    def _example(self) -> dict[str, Any] | None:
        """The entity a choice stands for (the first match of a group)."""
        key = self.entity.currentData() or ""
        if key.endswith("*"):
            return next((e for n, e in self.entities.items() if n.startswith(key[:-1])), None)
        return self.entities.get(key)

    def _entity_changed(self) -> None:
        self.sensor.clear()
        e = self._example()
        self.sensor.addItem("(the body itself)", "")
        for s in [] if e is None else e["sensors"]:
            self.sensor.addItem(f"{s['name']}  ({s['type']})", s["name"])
        self._sensor_changed()

    def _sensor_changed(self) -> None:
        self.attribute.clear()
        key = self.entity.currentData() or ""
        if key == "world":
            attrs = list(self.targets.get("world", []))
        else:
            e = self._example()
            sname = self.sensor.currentData()
            if e is None:
                attrs = []
            elif sname:
                attrs = next((s["attributes"] for s in e["sensors"] if s["name"] == sname), [])
            else:
                attrs = list(e["attributes"])
        self.attribute.addItems(attrs)
        for preferred in ("mass", "noise_std", "friction"):  # the usual first choice
            if preferred in attrs:
                self.attribute.setCurrentText(preferred)
                break
        self.sensor.setEnabled(key != "world")

    def path(self) -> str:
        parts = [self.entity.currentData() or ""]
        if self.sensor.currentData():
            parts.append(self.sensor.currentData())
        parts.append(self.attribute.currentText().strip())
        return ".".join(parts)

    def accept(self) -> None:
        value: dict[str, Any] = {self.mode.currentData(): self.value.text().strip()}
        if self.each.isChecked():
            value["each"] = True
        try:
            if not self.attribute.currentText().strip():
                raise VariationError("pick a parameter")
            randomization_from_data(self.path(), value)
        except VariationError as exc:
            self.error.setText(str(exc))
            return
        self.result_path, self.result_value = self.path(), value
        super().accept()


# -- the panel -----------------------------------------------------------------------------------
class RobustnessPanel(QWidget):
    """Faults & Variations. `apply_requested(data, seed)`: reload the scene with these."""

    apply_requested = Signal(object, object)  # {"randomize", "faults"} | None, seed | None
    changed = Signal()  # the user's list changed (the project has unsaved changes)

    def __init__(
        self, on_open: Callable[[], object] | None = None, parent: QWidget | None = None
    ) -> None:
        """`on_open`: what the empty state's button does (open a template)."""
        super().__init__(parent)
        self.info: dict[str, Any] = {}
        self.user_randomize: dict[str, Any] = {}
        self.user_faults: list[dict[str, Any]] = []
        self.seed: int | None = None
        self._dirty = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack)
        self.empty = EmptyState(
            "zap",
            "Open a scene to inject faults and vary its parameters.",
            "Open Template…",
            on_open or (lambda: None),
        )
        self.stack.addWidget(self.empty)
        page = QWidget(self.stack)
        self.stack.addWidget(page)
        lay = QVBoxLayout(page)
        s = tokens.SPACING
        lay.setContentsMargins(s[1], s[0], s[1], s[0])
        lay.setSpacing(s[0])

        bar = QHBoxLayout()
        self.buttons = {  # icons only (the dock shares the narrow right column), but Apply
            "fault": _button(self, "zap", "Add a fault: GPS outage, rotor loss, stuck sensor…"),
            "vary": _button(self, "shuffle", "Add a variation: a parameter drawn each run"),
            "remove": _button(self, "minus", "Remove the selected entry you added"),
            "seed": _button(self, "dices", "New seed: draw a different world and reload"),
            "apply": _button(self, "play", "Reload the scene with these entries", "Apply"),
        }
        self.buttons["fault"].clicked.connect(lambda _c=False: self.add_fault())
        self.buttons["vary"].clicked.connect(lambda _c=False: self.add_variation())
        self.buttons["remove"].clicked.connect(lambda _c=False: self.remove_selected())
        self.buttons["seed"].clicked.connect(lambda _c=False: self.new_seed())
        self.buttons["apply"].clicked.connect(lambda _c=False: self.apply())
        for key in ("fault", "vary", "remove", "seed"):
            bar.addWidget(self.buttons[key])
        bar.addStretch(1)
        bar.addWidget(self.buttons["apply"])
        lay.addLayout(bar)
        self.seed_label = QLabel(self)  # its own line: the bar must fit the 200 px column
        self.seed_label.setProperty("role", "secondary")
        lay.addWidget(self.seed_label)

        self.message = QLabel(self)
        self.message.setProperty("role", "secondary")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

        self.faults = QTreeWidget(self)
        self.faults.setRootIsDecorated(False)
        self.faults.setHeaderLabels(["Fault", "Target", "Start [s]", "Duration [s]", "This run"])
        self.faults.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.faults, 1)
        self.variations = QTreeWidget(self)
        self.variations.setRootIsDecorated(False)
        self.variations.setHeaderLabels(["Parameter", "Variation", "This run"])
        self.variations.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.variations, 1)
        for tree in (self.faults, self.variations):
            tree.setMinimumHeight(tokens.RUNS_LIST_MIN_HEIGHT)
        self.refresh()

    # -- state -------------------------------------------------------------------------------
    def user_data(self) -> dict[str, Any] | None:
        if not self.user_randomize and not self.user_faults:
            return None
        return {
            "randomize": dict(self.user_randomize),
            "faults": [dict(f) for f in self.user_faults],
        }

    def set_user_data(self, data: Mapping[str, Any] | None) -> None:
        """Entries saved with a project (applied with the next Apply or scene load)."""
        data = data or {}
        self.user_randomize = dict(data.get("randomize", {}))
        self.user_faults = [dict(f) for f in data.get("faults", [])]
        self.refresh()

    def set_info(self, info: Mapping[str, Any] | None) -> None:
        """What the sim reported with READY: targets, the scene's own entries, this run."""
        self.info = dict(info or {})
        self._dirty = False
        self.refresh()

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.changed.emit()
        self.refresh()

    # -- actions -----------------------------------------------------------------------------
    def add_fault(self) -> dict[str, Any] | None:
        dlg = FaultDialog(self.info.get("targets", {}), self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.result_data is None:
            return None
        data = dlg.result_data
        names = {self._fault_name(f) for f in self._all_faults()}
        base = default_fault_name(data["kind"], data["target"])
        name, i = base, 2
        while name in names:
            name, i = f"{base}_{i}", i + 1
        data["name"] = name
        self.user_faults.append(data)
        self._mark_dirty()
        return data

    def add_variation(self) -> tuple[str, Any] | None:
        dlg = VariationDialog(self.info.get("targets", {}), self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.result_value is None:
            return None
        self.user_randomize[dlg.result_path] = dlg.result_value
        self._mark_dirty()
        return dlg.result_path, dlg.result_value

    def remove_selected(self) -> None:
        for tree in (self.faults, self.variations):
            for item in tree.selectedItems():
                kind, key = item.data(0, DATA) or (None, None)
                if kind == "fault":
                    self.user_faults = [f for f in self.user_faults if self._fault_name(f) != key]
                elif kind == "vary":
                    self.user_randomize.pop(key, None)
        self._mark_dirty()

    def new_seed(self) -> None:
        import secrets

        self.seed = secrets.randbelow(2**31 - 1)
        self.apply()

    def apply(self) -> None:
        self.apply_requested.emit(self.user_data(), self.seed)

    # -- display -----------------------------------------------------------------------------
    @staticmethod
    def _fault_name(f: Mapping[str, Any]) -> str:
        return str(f.get("name") or default_fault_name(f["kind"], f["target"]))

    def _all_faults(self) -> list[dict[str, Any]]:
        return [*self.info.get("declared", {}).get("faults", []), *self.user_faults]

    def refresh(self) -> None:
        info = self.info
        drawn = info.get("drawn", {}) or {}
        windows = {w["name"]: w for w in drawn.get("faults", [])}
        values = drawn.get("randomized", {})
        muted = QBrush(QColor(tokens.color(theme.current_theme(), "text.secondary")))
        declared = info.get("declared", {}) or {}

        self.faults.clear()
        rows = [(f, False) for f in declared.get("faults", [])] + [
            (f, True) for f in self.user_faults
        ]
        for f, mine in rows:
            name = self._fault_name(f)
            w = windows.get(name)
            if self._dirty and mine:
                now = "after Apply"
            elif w is None:
                now = ""
            elif not w["occurs"]:
                now = "skipped this run"
            else:
                end = "end" if w["end"] is None else f"{w['end']:.2f} s"
                now = f"{w['start']:.2f} s to {end}"
            dur = f.get("duration")
            item = QTreeWidgetItem(
                [
                    FAULT_LABELS.get(f["kind"], f["kind"]),
                    f["target"],
                    _text(f.get("start", 0.0)),
                    "to the end" if dur is None else _text(dur),
                    now,
                ]
            )
            item.setData(0, DATA, ("fault", name) if mine else None)
            item.setToolTip(4, now)
            item.setToolTip(
                0, f"Logged as fault.{name}" + ("" if mine else " (from the scene file)")
            )
            if not mine:
                for c in range(5):
                    item.setForeground(c, muted)
            self.faults.addTopLevelItem(item)

        self.variations.clear()
        mine_r = list(self.user_randomize.items())
        theirs = [
            (r["path"], {k: v for k, v in r.items() if k != "path"})
            for r in declared.get("randomize", [])
        ]
        for (path, value), mine in [*((x, False) for x in theirs), *((x, True) for x in mine_r)]:
            matches = {k: v for k, v in values.items() if _matches(path, k)}
            if self._dirty and mine:
                now = "after Apply"
            else:
                now = "; ".join(f"{k} = {_text(v)}" for k, v in matches.items())
            item = QTreeWidgetItem([path, _text(value), now])
            item.setToolTip(1, _text(value))
            item.setToolTip(2, now.replace("; ", "\n"))
            item.setData(0, DATA, ("vary", path) if mine else None)
            if not mine:
                item.setToolTip(0, "From the scene file")
                for c in range(3):
                    item.setForeground(c, muted)
            self.variations.addTopLevelItem(item)

        seed = info.get("seed")
        self.seed_label.setText("" if seed is None else f"seed {seed}")
        has_scene = bool(info.get("targets"))
        self.stack.setCurrentIndex(1 if has_scene else 0)
        for key in ("fault", "vary", "seed", "apply"):
            self.buttons[key].setEnabled(has_scene)
        if info.get("error"):
            self.message.setProperty("role", "error")
            self.message.setText(f"Not applied: {info['error']}")
        elif not has_scene:
            self.message.setProperty("role", "secondary")
            self.message.setText("Open a scene to add faults and variations.")
        elif self._dirty:
            self.message.setProperty("role", "secondary")
            self.message.setText("Changed: Apply reloads the scene with these entries.")
        elif not self.faults.topLevelItemCount() and not self.variations.topLevelItemCount():
            self.message.setProperty("role", "secondary")
            self.message.setText(
                "Nothing varies yet. Add a fault (e.g. a GPS outage) or a variation "
                "(e.g. every drone's mass +-10 %); each run draws them from its seed."
            )
        else:
            self.message.setText("")
        self.message.setVisible(bool(self.message.text()))
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)


def _matches(pattern: str, concrete: str) -> bool:
    import fnmatch

    p, c = pattern.split("."), concrete.split(".")
    return len(p) == len(c) and fnmatch.fnmatchcase(c[0], p[0]) and p[1:] == c[1:]
