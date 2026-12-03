"""Help where you are (IR-09): F1 opens the page for the focused panel, or for the selected
block in a diagram. Panel pages are Markdown files in `simview/help/`; block pages are built
from each block's own description and parameters, so they never fall out of date."""

from __future__ import annotations

import json
from importlib import resources
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QUrl
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from simview.ui.runs_panel import _button
from simview.ui.theme import tokens

if TYPE_CHECKING:
    from simview.ui.main_window import MainWindow

CENTRAL_TOPICS = ("viewport", "diagram")


def _page_file(topic: str) -> Any:  # noqa: ANN401
    return resources.files("simview.help").joinpath(f"{topic}.md")


def has_page(topic: str) -> bool:
    if topic.startswith("blocks/"):
        from simview.blocks.library import BLOCKS

        return topic.removeprefix("blocks/") in BLOCKS
    return _page_file(topic).is_file()


def page_markdown(topic: str) -> str:
    """The Markdown of a help topic: `plots`, `jobs`, ..., or `blocks/<Type>`."""
    if topic.startswith("blocks/"):
        return _block_page(topic.removeprefix("blocks/"))
    f = _page_file(topic)
    if not f.is_file():
        return f"# No help page for {topic!r}\n\n[All help](index)\n"
    return f.read_text(encoding="utf-8")


def _block_page(type_name: str) -> str:
    from simview.blocks.library import BLOCKS

    cls = BLOCKS.get(type_name)
    if cls is None:
        return f"# No block named {type_name!r}\n\n[Blocks](blocks)\n"
    lines = [f"# {type_name} block", "", f"*{cls.category}*", "", str(cls.doc)]
    if cls.defaults:
        lines += ["", "| Parameter | Default |", "|---|---|"]
        for k, v in cls.defaults.items():
            lines.append(f"| `{k}` | `{json.dumps(v)}` |")
        lines += ["", "Edit parameters in the panel to the right of the diagram."]
    lines += ["", "[All blocks](blocks) · [Block Diagram](diagram) · [All help](index)"]
    return "\n".join(lines) + "\n"


def topic_for(window: MainWindow, widget: QWidget | None = None) -> str:
    """The help topic for what has focus: a block, a panel, the 3D view, or the index."""
    w = widget if widget is not None else QApplication.focusWidget()
    editor = window.block_editor
    on_diagram = window.central_pages.currentIndex() == 1
    while w is not None:
        if w is editor:
            return _diagram_topic(window)
        if w is window.central:
            return "viewport"
        for name, dock in window.docks.items():
            if w is dock:
                return name
        w = w.parentWidget()
    return _diagram_topic(window) if on_diagram else "index"


def _diagram_topic(window: MainWindow) -> str:
    editor = window.block_editor
    ids = editor.view.selected_blocks()
    blocks = editor.doc.current.blocks
    if len(ids) == 1 and ids[0] in blocks:
        return f"blocks/{blocks[ids[0]].type}"
    return "diagram"


class HelpWindow(QDialog):
    """A small non-modal help browser; links between pages stay inside it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SimView Help")
        self.topic = "index"
        self.history: list[str] = []
        self.browser = QTextBrowser(self)
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._link)
        self.browser.document().setDocumentMargin(tokens.SPACING[3])
        bar = QHBoxLayout()
        s = tokens.SPACING
        bar.setContentsMargins(s[1], s[0], s[1], s[0])
        self.back = _button(self, "arrow-left", "Back")
        self.back.clicked.connect(lambda _c=False: self.go_back())
        home = _button(self, "house", "All help")
        home.clicked.connect(lambda _c=False: self.show_topic("index"))
        bar.addWidget(self.back)
        bar.addWidget(home)
        bar.addStretch(1)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addLayout(bar)
        v.addWidget(self.browser, 1)
        self.resize(*tokens.TEXT_DIALOG_SIZE)

    def show_topic(self, topic: str, remember: bool = True) -> None:
        if remember and topic != self.topic:
            self.history.append(self.topic)
        self.topic = topic
        self.browser.setMarkdown(page_markdown(topic))
        self.back.setEnabled(bool(self.history))
        self.show()
        self.raise_()

    def go_back(self) -> None:
        if self.history:
            self.show_topic(self.history.pop(), remember=False)

    def _link(self, url: QUrl) -> None:
        if url.scheme() in ("http", "https"):
            from qtpy.QtGui import QDesktopServices

            QDesktopServices.openUrl(url)
            return
        target = url.toString().removesuffix(".md")
        if target.startswith("blocks/") or has_page(target):
            self.show_topic(target)
