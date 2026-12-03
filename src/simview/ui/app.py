"""Application entry point: start screen first, then the main window."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from qtpy.QtCore import QSettings, Qt
from qtpy.QtGui import QFont
from qtpy.QtWidgets import QApplication

from simview.ui import theme
from simview.ui.main_window import UNTITLED, MainWindow
from simview.ui.start_screen import StartScreen, add_recent_project
from simview.ui.theme import tokens
from simview.ui.theme.tokens import ThemeName


def default_settings() -> QSettings:
    return QSettings("SimView", "SimView")


def create_app(argv: list[str] | None = None, theme_name: ThemeName | None = None) -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        # VTK's view is a native window; by default Qt then makes its siblings (the docks)
        # native too, and those skip their themed background (black panels in the light theme).
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings)
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("SimView")
    app.setOrganizationName("SimView")
    theme.load_fonts()
    app.setFont(QFont(tokens.FONT_UI, tokens.FONT_SIZE["body"]))
    theme.apply_theme(app, theme_name or "dark")
    return app


class Controller:
    """Switches between the start screen and the main window."""

    def __init__(self, settings: QSettings) -> None:
        self.settings = settings
        self.window: MainWindow | None = None
        self.start = StartScreen(settings)
        self.start.template_chosen.connect(self.open_template)
        self.start.new_scene.connect(lambda: self.open_window(UNTITLED, "Untitled"))
        self.start.project_opened.connect(self.open_project)
        self.start.build_scene.connect(self.open_builder)

    def open_builder(self) -> None:
        """The start screen's Build a Scene: a new window with the Scene Builder open."""
        self.open_window(UNTITLED, "Untitled").open_scene_builder()

    def open_template(self, template_id: str) -> None:
        from simview.templates import scene_path, template

        spec = template(template_id)
        title = spec.title if spec is not None else template_id
        window = self.open_window(f"template/{template_id}", title)
        path = scene_path(template_id)
        if path is not None:
            window.load_scene(path, title)  # D-098
        from simview.ui.tour import SETTING

        if not self.settings.value(SETTING, False, type=bool):  # IR-09: the first time only
            window.start_tour()

    def open_project(self, path: str) -> None:
        add_recent_project(self.settings, path)
        self.start.refresh_recent()
        self.open_window(path, Path(path).name).open_project(path)

    def open_window(self, project_key: str, title: str) -> MainWindow:
        if self.window is not None:
            self.window.close()
        self.window = MainWindow(self.settings, project_key, title)
        self.window.show_start_screen.connect(self.show_start)
        self.window.show()
        self.start.hide()
        return self.window

    def recover(self, session: Any) -> MainWindow:
        """IR-02: reopen what a crashed session had open and put its unsaved work back."""
        project = session.extra.get("project")
        if project and Path(project).exists():
            self.open_project(project)
            assert self.window is not None
            window = self.window
        else:
            key = session.project_key or UNTITLED
            window = self.open_window(key, session.title or "Untitled")
        window.restore_session(session)
        return window

    def offer_recovery(self) -> bool:
        """At start: if a SimView crashed or was killed with unsaved work, offer it back.
        Returns True when a session was restored."""
        from simview.ui import recovery

        sessions = recovery.orphaned_sessions()
        if not sessions:
            return False
        session = sessions[0]  # newest; older ones are offered next time
        if ask_restore(session):
            self.recover(session)
            return True
        recovery.discard(session)
        return False

    def show_start(self) -> None:
        self.start.refresh_recent()
        self.start.show()
        self.start.raise_()


def ask_restore(session: Any, parent: Any = None) -> bool:  # noqa: ANN401
    """The restore prompt: what was unsaved, with the full diff under Show Details."""
    from qtpy.QtWidgets import QMessageBox

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Restore Unsaved Work?")
    box.setText(f"SimView closed unexpectedly. Restore the unsaved work from {session.describe()}?")
    box.setInformativeText("\n".join(it.summary() for it in session.items))
    box.setDetailedText("\n\n".join(it.diff() for it in session.items))
    restore = box.addButton("Restore", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(restore)
    box.exec()
    return box.clickedButton() is restore


def _autosave_on_crash(controller: Controller) -> None:
    """IR-02: an unhandled exception autosaves before the default handler runs."""
    previous = sys.excepthook

    def hook(kind: Any, value: Any, tb: Any) -> None:  # noqa: ANN401
        window = controller.window
        if window is not None:
            try:
                window.autosave_now()
            except Exception:  # noqa: BLE001 - never hide the original error
                pass
        previous(kind, value, tb)

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simview")
    parser.add_argument("--theme", choices=["dark", "light"], help="override the saved theme")
    parser.add_argument("scene", nargs="?", type=Path, help="a scene.py file to open directly")
    args, qt_args = parser.parse_known_args(argv)
    settings = default_settings()
    from simview.toolboxes.registry import discover

    discover()  # TB-01: find installed toolboxes at startup
    chosen: ThemeName = args.theme or str(settings.value("theme", "dark"))  # type: ignore[assignment]
    app = create_app([sys.argv[0], *qt_args], chosen)
    controller = Controller(settings)
    _autosave_on_crash(controller)
    if args.scene is not None:
        if not args.scene.is_file():
            parser.error(f"no scene file at {args.scene}")
        controller.open_window(UNTITLED, args.scene.name).load_scene(args.scene)
    elif not controller.offer_recovery():
        controller.start.show()
    from simview.ui.console.kernel import shutdown

    app.aboutToQuit.connect(shutdown)
    return app.exec()
