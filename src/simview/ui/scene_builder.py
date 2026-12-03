"""The scene builder (IR-04): add entities and sensors from the toolbox catalog, set their
options, parameters, faults and a diagram, and save a readable `scene.py`.

The window edits a `SceneSpec`; the code preview is `render(spec)`, so what you see is exactly
what's written. Saving keeps any code you wrote outside the builder's marker block."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simview.builder import (
    BuilderError,
    EntitySpec,
    Field,
    SceneSpec,
    SensorSpec,
    TypeInfo,
    entity_catalog,
    read_scene,
    render,
    sensor_catalog,
    write_scene,
)
from simview.ui.theme import tokens

ROLE = Qt.ItemDataRole.UserRole


def _fmt(v: Any) -> str:  # noqa: ANN401
    if v is None:
        return ""
    if isinstance(v, list | tuple):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


class FieldEditor(QWidget):
    """One option of a type. `value()` is None when the option is left at its default, so the
    written code only names what the user changed. `changed` fires after each edit."""

    changed = Signal()

    def __init__(self, field: Field, refs: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.field = field
        self.error = ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit: QWidget
        if field.kind == "bool":
            self.edit = QCheckBox(self)
            self.edit.setChecked(bool(field.default))
            self.edit.toggled.connect(lambda _v: self.changed.emit())
        elif field.kind == "ref":
            self.edit = QComboBox(self)
            self.edit.addItem("(none)", None)
            for r in refs:
                self.edit.addItem(r, r)
            self.edit.currentIndexChanged.connect(lambda _i: self.changed.emit())
        else:
            self.edit = QLineEdit(self)
            self.edit.setPlaceholderText(_fmt(field.default) or "default")
            self.edit.textEdited.connect(lambda _t: self.changed.emit())
        lay.addWidget(self.edit)

    def set_value(self, value: Any) -> None:  # noqa: ANN401
        f = self.field
        if isinstance(self.edit, QCheckBox):
            self.edit.setChecked(bool(f.default if value is None else value))
        elif isinstance(self.edit, QComboBox):
            ref = value.get("ref") if isinstance(value, dict) else None
            self.edit.setCurrentIndex(max(self.edit.findData(ref), 0))
        else:
            self.edit.setText(_fmt(value))

    def value(self) -> Any:  # noqa: ANN401
        """The option's value, or None if it is at its default (or blank)."""
        f, self.error = self.field, ""
        if isinstance(self.edit, QCheckBox):
            return self.edit.isChecked() if self.edit.isChecked() != bool(f.default) else None
        if isinstance(self.edit, QComboBox):
            ref = self.edit.currentData()
            return {"ref": ref} if ref else None
        text = self.edit.text().strip()
        if not text:
            return None
        try:
            if f.kind == "vec":
                vec = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
                if f.size and len(vec) != f.size:
                    raise ValueError(f"needs {f.size} numbers")
                return vec
            if f.kind == "int":
                return int(text)
            if f.kind == "float":
                return float(text)
            return text
        except ValueError as exc:
            self.error = f"{f.name}: {exc}" if "needs" in str(exc) else f"{f.name}: not a number"
            return None


class SceneBuilder(QDialog):
    """The builder window. `saved(path)` fires after a successful save."""

    saved = Signal(object)

    def __init__(
        self,
        spec: SceneSpec | None = None,
        path: Path | None = None,
        faults_source: Callable[[], dict[str, Any] | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Scene Builder")
        self.setModal(False)
        self.spec = spec or SceneSpec()
        self.path = path
        self.faults_source = faults_source  # the Faults & Variations panel's entries
        self.entity_types = {t.name: t for t in entity_catalog()}
        self.sensor_types = {t.name: t for t in sensor_catalog()}
        self._editors: dict[str, FieldEditor] = {}
        self._loading = False
        s = tokens.SPACING
        root = QVBoxLayout(self)
        root.setSpacing(s[1])
        top = QHBoxLayout()
        self.file_label = QLabel(self)
        self.file_label.setProperty("role", "secondary")
        top.addWidget(self.file_label, 1)
        self.dt = QLineEdit(self)
        self.dt.setFixedWidth(tokens.SPACING[5] * 3)
        self.dt.setToolTip("Time step in seconds; sensor rates must divide 1/dt")
        self.seed = QLineEdit(self)
        self.seed.setFixedWidth(tokens.SPACING[5] * 3)
        self.seed.setToolTip("The scene's random seed (a whole number)")
        self.ground = QCheckBox("Ground", self)
        self.ground.setToolTip("An infinite ground plane at z = 0")
        for label, w in (("dt [s]", self.dt), ("Seed", self.seed)):
            top.addWidget(QLabel(label, self))
            top.addWidget(w)
        top.addWidget(self.ground)
        root.addLayout(top)

        split = QSplitter(Qt.Orientation.Horizontal, self)
        left = QWidget(split)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget(left)
        self.tree.setHeaderHidden(True)
        lv.addWidget(self.tree)
        row = QHBoxLayout()
        self.add_button = QPushButton("Add", left)
        self.add_button.setToolTip("Add an entity from the toolbox catalog")
        self.add_menu = QMenu(self.add_button)
        last = None
        for t in self.entity_types.values():
            if last is not None and t.toolbox != last:
                self.add_menu.addSeparator()
            last = t.toolbox
            a = self.add_menu.addAction(f"{t.name}  ·  {t.toolbox}")
            a.setToolTip(t.doc)
            a.triggered.connect(lambda _c=False, n=t.name: self.add_entity(n))
        self.add_button.setMenu(self.add_menu)
        self.sensor_button = QPushButton("Add sensor", left)
        self.sensor_button.setToolTip("Attach a sensor to the selected entity")
        self.sensor_menu = QMenu(self.sensor_button)
        for t in self.sensor_types.values():
            a = self.sensor_menu.addAction(t.name)
            a.setToolTip(t.doc)
            a.triggered.connect(lambda _c=False, n=t.name: self.add_sensor(n))
        self.sensor_button.setMenu(self.sensor_menu)
        self.remove_button = QPushButton("Remove", left)
        self.remove_button.setToolTip("Remove the selected entity or sensor")
        for w in (self.add_button, self.sensor_button, self.remove_button):
            row.addWidget(w)
        lv.addLayout(row)

        self.tabs = QTabWidget(split)
        self.props = QWidget(self.tabs)
        pv = QVBoxLayout(self.props)
        self.title = QLabel("Select something in the list, or add an entity.", self.props)
        self.title.setProperty("role", "secondary")
        self.title.setWordWrap(True)
        pv.addWidget(self.title)
        self.form = QFormLayout()
        pv.addLayout(self.form)
        pv.addStretch(1)
        self.tabs.addTab(self.props, "Properties")
        self.params = QTableWidget(0, 2, self.tabs)
        self.params.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.params.horizontalHeader().setStretchLastSection(True)
        self.params.verticalHeader().hide()
        pw = QWidget(self.tabs)
        pl = QVBoxLayout(pw)
        pl.addWidget(self.params)
        prow = QHBoxLayout()
        self.param_add = QPushButton("Add parameter", pw)
        self.param_remove = QPushButton("Remove", pw)
        prow.addWidget(self.param_add)
        prow.addWidget(self.param_remove)
        prow.addStretch(1)
        pl.addLayout(prow)
        self.tabs.addTab(pw, "Parameters")
        fw = QWidget(self.tabs)
        fl = QVBoxLayout(fw)
        self.faults_label = QLabel(fw)
        self.faults_label.setWordWrap(True)
        self.faults_label.setProperty("role", "secondary")
        fl.addWidget(self.faults_label)
        self.faults_pull = QPushButton("Use the Faults && Variations panel's entries", fw)
        self.faults_clear = QPushButton("Clear", fw)
        fl.addWidget(self.faults_pull)
        fl.addWidget(self.faults_clear)
        fl.addStretch(1)
        self.tabs.addTab(fw, "Faults and variations")
        cw = QWidget(self.tabs)
        cf = QFormLayout(cw)
        self.diagram = QLineEdit(cw)
        self.diagram.setPlaceholderText("none: control it from code below the block")
        self.diagram_browse = QPushButton("Browse…", cw)
        self.diagram_rate = QLineEdit(cw)
        self.diagram_rate.setPlaceholderText("every tick")
        d_row = QHBoxLayout()
        d_row.addWidget(self.diagram, 1)
        d_row.addWidget(self.diagram_browse)
        cf.addRow("Block diagram (.svd)", d_row)
        cf.addRow("Rate [Hz]", self.diagram_rate)
        self.tabs.addTab(cw, "Controller")
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)

        self.code = QPlainTextEdit(self)
        self.code.setReadOnly(True)
        self.code.setProperty("role", "code")
        self.code.setMinimumHeight(tokens.SPACING[5] * 5)
        root.addWidget(self.code)
        self.message = QLabel(self)
        self.message.setProperty("role", "error")
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        bar = QHBoxLayout()
        bar.addStretch(1)
        self.save_button = QPushButton("Save…", self)
        self.save_button.setToolTip("Write the scene file (code outside the builder block is kept)")
        self.close_button = QPushButton("Close", self)
        bar.addWidget(self.save_button)
        bar.addWidget(self.close_button)
        root.addLayout(bar)
        self.resize(*tokens.SCENE_BUILDER_SIZE)

        self.tree.currentItemChanged.connect(lambda *_: self._show_selected())
        self.remove_button.clicked.connect(lambda _c=False: self.remove_selected())
        self.dt.textEdited.connect(lambda _t: self._global_changed())
        self.seed.textEdited.connect(lambda _t: self._global_changed())
        self.ground.toggled.connect(lambda _v: self._global_changed())
        self.param_add.clicked.connect(lambda _c=False: self._add_param_row("", ""))
        self.param_remove.clicked.connect(lambda _c=False: self._remove_param_row())
        self.params.itemChanged.connect(lambda _i: self._params_changed())
        self.faults_pull.clicked.connect(lambda _c=False: self.pull_faults())
        self.faults_clear.clicked.connect(lambda _c=False: self.clear_faults())
        self.diagram.textEdited.connect(lambda _t: self._controller_changed())
        self.diagram_rate.textEdited.connect(lambda _t: self._controller_changed())
        self.diagram_browse.clicked.connect(lambda _c=False: self._browse_diagram())
        self.save_button.clicked.connect(lambda _c=False: self.save())
        self.close_button.clicked.connect(self.close)
        self.load_spec(self.spec, path)

    # ----- the spec <-> the widgets -----------------------------------------------------
    def load_spec(self, spec: SceneSpec, path: Path | None = None) -> None:
        self._loading = True
        self.spec, self.path = spec, path
        self.file_label.setText(str(path) if path else "New scene: Save… chooses the file")
        self.dt.setText(f"{spec.dt:g}")
        self.seed.setText(str(spec.seed))
        self.ground.setChecked(spec.ground)
        self.params.setRowCount(0)
        for k, v in spec.params.items():
            self._add_param_row(k, _fmt(v))
        self.diagram.setText(spec.diagram or "")
        self.diagram_rate.setText(_fmt(spec.diagram_rate))
        self._loading = False
        self._rebuild_tree()
        self._update_faults_label()
        self._refresh()

    def _rebuild_tree(self, select: tuple[str, str | None] | None = None) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        pick: QTreeWidgetItem | None = None
        for e in self.spec.entities:
            item = QTreeWidgetItem([f"{e.name}  ({e.type})"])
            item.setData(0, ROLE, (e.name, None))
            self.tree.addTopLevelItem(item)
            if select == (e.name, None):
                pick = item
            for s in e.sensors:
                child = QTreeWidgetItem([f"{s.name}  ({s.type})"])
                child.setData(0, ROLE, (e.name, s.name))
                item.addChild(child)
                if select == (e.name, s.name):
                    pick = child
            item.setExpanded(True)
        self.tree.blockSignals(False)
        if pick is None and self.tree.topLevelItemCount() and select is None:
            pick = self.tree.topLevelItem(0)
        if pick is not None:
            self.tree.setCurrentItem(pick)
        self._show_selected()

    def selected(self) -> tuple[EntitySpec, SensorSpec | None] | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        ename, sname = item.data(0, ROLE)
        e = self.spec.entity(ename)
        if e is None:
            return None
        return e, next((s for s in e.sensors if s.name == sname), None)

    # ----- adding and removing ------------------------------------------------------------
    def add_entity(self, type_name: str) -> EntitySpec:
        info = self.entity_types[type_name]
        if info.kind == "shape":
            name = self.spec.unique_name(type_name.lower())
        else:  # q0, q1, ... for quadrotors
            used, i = {e.name for e in self.spec.entities}, 0
            while f"{type_name[0].lower()}{i}" in used:
                i += 1
            name = f"{type_name[0].lower()}{i}"
        e = EntitySpec(info.kind, type_name, name, _initial_args(info))
        self.spec.entities.append(e)
        self._rebuild_tree((name, None))
        self._refresh()
        return e

    def add_sensor(self, type_name: str) -> SensorSpec | None:
        sel = self.selected()
        if sel is None or sel[0].kind != "entity":
            self.message.setText("Select an entity (a drone, a vehicle) to attach a sensor to.")
            return None
        entity = sel[0]
        base, i = type_name.lower(), 1
        names = {s.name for s in entity.sensors}
        name = base
        while name in names:
            i += 1
            name = f"{base}{i}"
        s = SensorSpec(type_name, name, {})
        entity.sensors.append(s)
        self._rebuild_tree((entity.name, name))
        self._refresh()
        return s

    def remove_selected(self) -> None:
        sel = self.selected()
        if sel is None:
            return
        entity, sensor = sel
        if sensor is not None:
            entity.sensors.remove(sensor)
        else:
            self.spec.entities.remove(entity)
            for other in self.spec.entities:  # anything pointing at it loses the link
                other.args = {
                    k: v
                    for k, v in other.args.items()
                    if not (isinstance(v, dict) and v.get("ref") == entity.name)
                }
        self._rebuild_tree(None if sensor is None else (entity.name, None))
        self._refresh()

    # ----- the property form --------------------------------------------------------------
    def _clear_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self._editors = {}

    def _show_selected(self) -> None:
        self._clear_form()
        sel = self.selected()
        self.remove_button.setEnabled(sel is not None)
        self.sensor_button.setEnabled(sel is not None and sel[0].kind == "entity")
        if sel is None:
            self.title.setText("Select something in the list, or add an entity.")
            return
        entity, sensor = sel
        target = sensor or entity
        info = (self.sensor_types if sensor else self.entity_types)[target.type]
        self.title.setText(info.doc or target.type)
        self._loading = True
        name = QLineEdit(target.name, self)
        name.editingFinished.connect(lambda: self._rename(name.text()))
        self.form.addRow("Name", name)
        refs = [e.name for e in self.spec.entities if e is not entity]
        for f in info.fields:
            choices = refs
            if f.ref_type:
                choices = [e.name for e in self.spec.entities if e.type == f.ref_type]
            ed = FieldEditor(f, choices, self)
            ed.set_value(target.args.get(f.name))
            ed.changed.connect(self._field_changed)
            label = f.name + (" *" if f.required else "")
            self.form.addRow(label, ed)
            self._editors[f.name] = ed
        self._loading = False

    def _rename(self, text: str) -> None:
        sel = self.selected()
        text = text.strip()
        if sel is None or self._loading:
            return
        entity, sensor = sel
        target = sensor or entity
        if text == target.name:
            return
        old = target.name
        target.name = text
        if sensor is None:  # keep references to it pointing at the new name
            for e in self.spec.entities:
                for k, v in e.args.items():
                    if isinstance(v, dict) and v.get("ref") == old:
                        e.args[k] = {"ref": text}
        self._rebuild_tree((entity.name, sensor.name if sensor else None))
        self._refresh()

    def _field_changed(self) -> None:
        sel = self.selected()
        if sel is None or self._loading:
            return
        entity, sensor = sel
        target = sensor or entity
        errors = []
        for key, ed in self._editors.items():
            v = ed.value()
            if ed.error:
                errors.append(ed.error)
            elif v is None:
                target.args.pop(key, None)
            else:
                target.args[key] = v
        self.message.setText("; ".join(errors))
        self._refresh()

    # ----- scene-wide settings ---------------------------------------------------------------
    def _global_changed(self) -> None:
        if self._loading:
            return
        try:
            self.spec.dt = float(self.dt.text())
        except ValueError:
            self.message.setText("dt must be a number of seconds")
            return
        try:
            self.spec.seed = int(self.seed.text())
        except ValueError:
            self.message.setText("the seed must be a whole number")
            return
        self.spec.ground = self.ground.isChecked()
        self._refresh()

    def _add_param_row(self, key: str, value: str) -> None:
        self._loading = True
        r = self.params.rowCount()
        self.params.insertRow(r)
        self.params.setItem(r, 0, QTableWidgetItem(key))
        self.params.setItem(r, 1, QTableWidgetItem(value))
        self._loading = False

    def _remove_param_row(self) -> None:
        r = self.params.currentRow()
        if r >= 0:
            self.params.removeRow(r)
            self._params_changed()

    def _params_changed(self) -> None:
        if self._loading:
            return
        out: dict[str, float] = {}
        for r in range(self.params.rowCount()):
            k = self.params.item(r, 0).text().strip()
            v = self.params.item(r, 1).text().strip()
            if not k:
                continue
            try:
                out[k] = float(v)
            except ValueError:
                self.message.setText(f"parameter {k}: {v!r} is not a number")
                return
        self.spec.params = out
        self._refresh()

    def _controller_changed(self) -> None:
        if self._loading:
            return
        self.spec.diagram = self.diagram.text().strip() or None
        text = self.diagram_rate.text().strip()
        try:
            self.spec.diagram_rate = float(text) if text else None
        except ValueError:
            self.message.setText("the diagram rate must be a number of Hz")
            return
        self._refresh()

    def _browse_diagram(self) -> None:
        start = str(self.path.parent) if self.path else ""
        file, _ = QFileDialog.getOpenFileName(self, "Block Diagram", start, "Diagrams (*.svd)")
        if file:
            p = Path(file)
            if self.path is not None:
                try:
                    p = p.resolve().relative_to(self.path.resolve().parent)
                except ValueError:
                    pass
            self.diagram.setText(str(p).replace("\\", "/"))
            self._controller_changed()

    # ----- faults and variations ---------------------------------------------------------------
    def pull_faults(self) -> None:
        data = self.faults_source() if self.faults_source is not None else None
        data = data or {}
        self.spec.randomize = dict(data.get("randomize", {}))
        self.spec.faults = [dict(f) for f in data.get("faults", [])]
        self._update_faults_label()
        self._refresh()

    def clear_faults(self) -> None:
        self.spec.randomize, self.spec.faults = {}, []
        self._update_faults_label()
        self._refresh()

    def _update_faults_label(self) -> None:
        n_f, n_v = len(self.spec.faults), len(self.spec.randomize)
        self.faults_label.setText(
            f"{n_f} fault{'s' if n_f != 1 else ''} and {n_v} variation{'s' if n_v != 1 else ''} "
            "will be written. Add them in the Faults && Variations panel, then pull them in here."
        )

    # ----- preview and saving --------------------------------------------------------------------
    def _refresh(self) -> None:
        if self._loading:
            return
        try:
            self.code.setPlainText(render(self.spec))
            if not any(ed.error for ed in self._editors.values()):
                self.message.setText("")
            self.save_button.setEnabled(True)
        except BuilderError as exc:
            self.message.setText(str(exc))
            self.save_button.setEnabled(False)
        self._update_faults_label()

    def save(self, path: Path | None = None) -> Path | None:
        """Write the scene. With no `path` (and none known), ask for one."""
        target = path or self.path
        if target is None:
            file, _ = QFileDialog.getSaveFileName(self, "Save Scene", "scene.py", "Scene (*.py)")
            if not file:
                return None
            target = Path(file)
        try:
            write_scene(target, self.spec, title=self.spec_title(target))
        except (BuilderError, OSError) as exc:
            self.message.setText(str(exc))
            return None
        self.path = Path(target)
        self.file_label.setText(str(self.path))
        self.message.setText("")
        self.saved.emit(self.path)
        return self.path

    @staticmethod
    def spec_title(path: Path) -> str:
        return f"{path.parent.name or 'Scene'}: a scene made with the Scene Builder."


def _initial_args(info: TypeInfo) -> dict[str, Any]:
    """What a new item starts with: shapes need their size."""
    return {f.name: list(f.default) if isinstance(f.default, list) else f.default
            for f in info.fields if f.required}  # fmt: skip


def open_builder(path: Path | None) -> tuple[SceneSpec | None, str]:
    """The spec to start from for `path`: its builder block, a new spec if there is no file,
    or None with the reason the builder can't edit it."""
    if path is None or not Path(path).exists():
        return SceneSpec(), ""
    try:
        spec = read_scene(path)
    except BuilderError as exc:
        return None, str(exc)
    if spec is None:
        return None, (
            f"{Path(path).name} was written by hand, so the builder won't change it. "
            "It can start a new scene (Save… to a new file)."
        )
    return spec, ""
