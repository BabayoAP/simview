"""Named configurations (IR-06): the editor and the side-by-side comparison.

A configuration is a set of scene parameter values ("heavy payload", "winter"). The editor
works on a copy; `result` holds the new dictionary once the dialog is accepted."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simview.io import configs as cfg
from simview.ui.theme import tokens


def format_value(v: Any) -> str:  # noqa: ANN401
    if isinstance(v, list | tuple):
        return ", ".join(format_value(x) for x in v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    return "" if v is None else str(v)


def parse_value(text: str) -> Any:  # noqa: ANN401
    """`6`, `0.5`, `true`, or `1, 2, 3` (a list of numbers)."""
    text = text.strip()
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if "," in text:
        return [float(x) for x in text.split(",") if x.strip()]
    try:
        return int(text)
    except ValueError:
        return float(text)


class ConfigDialog(QDialog):
    """Create, edit, duplicate, rename and delete configurations."""

    def __init__(
        self,
        configs: Mapping[str, Mapping[str, Any]],
        scene_params: Mapping[str, Any],
        selected: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configurations")
        self.data: dict[str, dict[str, Any]] = copy.deepcopy(
            {k: dict(v) for k, v in configs.items()}
        )
        self.scene_params = dict(scene_params)
        self.result: dict[str, dict[str, Any]] | None = None
        s = tokens.SPACING
        root = QVBoxLayout(self)
        root.setSpacing(s[2])
        hint = QLabel(
            "A configuration is a named set of parameter values, e.g. “heavy payload”. "
            "Pick one in the toolbar; the next run uses it. Parameters a configuration "
            "doesn't list keep the scene's own value.",
            self,
        )
        hint.setProperty("role", "secondary")
        hint.setWordWrap(True)
        root.addWidget(hint)
        body = QHBoxLayout()
        left = QVBoxLayout()
        self.names = QListWidget(self)
        self.names.setMinimumWidth(180)
        left.addWidget(self.names)
        row = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("new", "New", "A new configuration, starting from the scene's current values"),
            ("copy", "Duplicate", "Copy the selected configuration"),
            ("rename", "Rename", "Rename the selected configuration"),
            ("delete", "Delete", "Delete the selected configuration"),
        ):
            b = QPushButton(label, self)
            b.setToolTip(tip)
            row.addWidget(b)
            self.buttons[key] = b
        left.addLayout(row)
        body.addLayout(left)
        right = QVBoxLayout()
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Parameter", "Value", "Scene's value"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.setMinimumSize(*tokens.CONFIG_TABLE_SIZE)
        right.addWidget(self.table)
        add_row = QHBoxLayout()
        self.param_pick = QComboBox(self)
        self.add_param = QPushButton("Add parameter", self)
        self.remove_param = QPushButton("Remove", self)
        add_row.addWidget(self.param_pick, 1)
        add_row.addWidget(self.add_param)
        add_row.addWidget(self.remove_param)
        right.addLayout(add_row)
        body.addLayout(right, 1)
        root.addLayout(body)
        self.error = QLabel(self)
        self.error.setProperty("role", "error")
        self.error.setWordWrap(True)
        root.addWidget(self.error)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        root.addWidget(box)
        self.buttons["new"].clicked.connect(lambda _c=False: self.new())
        self.buttons["copy"].clicked.connect(lambda _c=False: self.duplicate())
        self.buttons["rename"].clicked.connect(lambda _c=False: self.rename())
        self.buttons["delete"].clicked.connect(lambda _c=False: self.delete())
        self.add_param.clicked.connect(lambda _c=False: self.add_selected_param())
        self.remove_param.clicked.connect(lambda _c=False: self.remove_selected_param())
        self.names.currentTextChanged.connect(lambda _t: self._show())
        self._fill_names(selected)

    # ----- list -------------------------------------------------------------------------
    def current(self) -> str | None:
        item = self.names.currentItem()
        return item.text() if item is not None else None

    def _fill_names(self, select: str | None = None) -> None:
        self.names.blockSignals(True)
        self.names.clear()
        self.names.addItems(sorted(self.data))
        self.names.blockSignals(False)
        names = sorted(self.data)
        if names:
            self.names.setCurrentRow(names.index(select) if select in names else 0)
        self._show()

    def _ask_name(self, title: str, initial: str = "") -> str | None:
        name, ok = QInputDialog.getText(self, title, "Name", text=initial)
        if not ok:
            return None
        try:
            name = cfg.check_name(name)
        except cfg.ConfigError as exc:
            self.error.setText(str(exc))
            return None
        if name in self.data and name != initial:
            self.error.setText(f"There's already a configuration named {name!r}.")
            return None
        self.error.setText("")
        return name

    def new(self, name: str | None = None) -> str | None:
        name = name or self._ask_name("New Configuration")
        if name is None:
            return None
        self._commit()
        self.data[name] = {}
        self._fill_names(name)
        return name

    def duplicate(self) -> str | None:
        src = self.current()
        if src is None:
            return None
        name = self._ask_name("Duplicate Configuration", f"{src} copy")
        if name is None:
            return None
        self._commit()
        self.data[name] = copy.deepcopy(self.data[src])
        self._fill_names(name)
        return name

    def rename(self) -> str | None:
        old = self.current()
        if old is None:
            return None
        name = self._ask_name("Rename Configuration", old)
        if name is None or name == old:
            return None
        self._commit()
        self.data[name] = self.data.pop(old)
        self._fill_names(name)
        return name

    def delete(self) -> None:
        name = self.current()
        if name is not None:
            self._commit()
            del self.data[name]
            self._fill_names()

    # ----- values -----------------------------------------------------------------------
    def _show(self) -> None:
        name = self.current()
        self._shown = name
        self.table.setRowCount(0)
        enabled = name is not None
        for w in (self.table, self.param_pick, self.add_param, self.remove_param):
            w.setEnabled(enabled)
        for key in ("copy", "rename", "delete"):
            self.buttons[key].setEnabled(enabled)
        if name is None:
            return
        for key, value in self.data[name].items():
            self._add_row(key, value)
        self._fill_picker()

    def _add_row(self, key: str, value: Any) -> None:  # noqa: ANN401
        r = self.table.rowCount()
        self.table.insertRow(r)
        k = QTableWidgetItem(key)
        k.setFlags(k.flags() & ~Qt.ItemFlag.ItemIsEditable)
        scene = QTableWidgetItem(format_value(self.scene_params.get(key)))
        scene.setFlags(scene.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(r, 0, k)
        self.table.setItem(r, 1, QTableWidgetItem(format_value(value)))
        self.table.setItem(r, 2, scene)

    def _fill_picker(self) -> None:
        name = self.current()
        have = set(self.data.get(name, {})) if name else set()
        self.param_pick.clear()
        for p in sorted(set(self.scene_params) - have):
            self.param_pick.addItem(p)

    def add_selected_param(self) -> None:
        key = self.param_pick.currentText()
        if key:
            self._add_row(key, self.scene_params.get(key))
            self.param_pick.removeItem(self.param_pick.currentIndex())

    def remove_selected_param(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._commit()
            self._fill_picker()

    def _commit(self) -> bool:
        """Read the table back into the configuration being shown."""
        name = getattr(self, "_shown", None)
        if name is None or name not in self.data:
            return True
        values: dict[str, Any] = {}
        for r in range(self.table.rowCount()):
            key = self.table.item(r, 0).text()
            try:
                values[key] = parse_value(self.table.item(r, 1).text())
            except ValueError:
                self.error.setText(
                    f"{name}: {key} must be a number, true/false, or a list of numbers"
                )
                return False
        self.data[name] = values
        self.error.setText("")
        return True

    def _accept(self) -> None:
        if not self._commit():
            return
        try:
            self.result = {n: cfg.check_values(n, v) for n, v in self.data.items()}
        except cfg.ConfigError as exc:
            self.error.setText(str(exc))
            return
        self.accept()


class CompareDialog(QDialog):
    """Configurations side by side: one row per parameter any of them sets; rows where they
    disagree are bold."""

    def __init__(
        self,
        configs: Mapping[str, Mapping[str, Any]],
        scene_params: Mapping[str, Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Configurations")
        self.rows = cfg.compare(configs, scene_params)
        names = list(configs)
        v = QVBoxLayout(self)
        self.table = QTableWidget(len(self.rows), 2 + len(names), self)
        self.table.setHorizontalHeaderLabels(["Parameter", "Scene's value", *names])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for r, row in enumerate(self.rows):
            cells = [row["param"], format_value(row["scene"])]
            cells += [format_value(row[n]) if row[n] is not None else "—" for n in names]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if row["differs"]:
                    font = QFont(item.font())
                    font.setWeight(QFont.Weight.DemiBold)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.setMinimumSize(*tokens.CONFIG_TABLE_SIZE)
        v.addWidget(self.table)
        note = QLabel("— means the configuration keeps the scene's own value.", self)
        note.setProperty("role", "secondary")
        v.addWidget(note)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        box.rejected.connect(self.reject)
        v.addWidget(box)
