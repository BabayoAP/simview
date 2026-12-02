"""IR-02: autosave and crash recovery. A real SimView process is killed with SIGKILL mid-edit;
the next start offers the unsaved script and diagram back, and declining clears them."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from simview.ui import recovery
from simview.ui.app import Controller

CHILD = textwrap.dedent(
    """
    import os, sys, time
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from qtpy.QtCore import QSettings
    from simview.ui.app import create_app
    from simview.ui.main_window import MainWindow

    app = create_app([], "dark")
    w = MainWindow(QSettings(sys.argv[1], QSettings.Format.IniFormat))
    w.editor.open(sys.argv[2])
    w.editor.editor.appendPlainText("kp = 4.2  # typed, never saved")
    w.block_editor.add_block("Gain", (0, 0))
    w.block_editor.add_block("Constant", (-160, 0))
    end = time.monotonic() + 60
    while time.monotonic() < end:  # edit, then idle like a user would; the parent kills us
        app.processEvents()
        if w.autosave.folder.joinpath("state.json").exists():
            print("SAVED", flush=True)
        time.sleep(0.05)
    """
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "recovery"
    monkeypatch.setenv(recovery.ENV, str(r))
    return r


def crash_mid_edit(tmp_path, root):
    script = tmp_path / "ctrl.py"
    script.write_text("kp = 1.0\n")
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    env = {**os.environ, recovery.ENV: str(root)}
    args = [sys.executable, str(child), str(tmp_path / "s.ini"), str(script)]
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True)
    t0 = time.monotonic()
    line = proc.stdout.readline()  # the debounced autosave (2 s after the last edit)
    assert line.strip() == "SAVED", line
    assert time.monotonic() - t0 < 30
    proc.send_signal(signal.SIGKILL)  # kill -9: no cleanup runs
    proc.wait()
    return script


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL")
def test_killed_session_restores_script_and_diagram(qapp, settings, tmp_path, root):
    script = crash_mid_edit(tmp_path, root)
    (session,) = recovery.orphaned_sessions()
    kinds = {it.kind: it for it in session.items}
    assert set(kinds) == {"script", "diagram"}
    added, removed = kinds["script"].changes()  # what changed against the saved file
    assert added >= 1 and removed == 0
    assert "+kp = 4.2" in kinds["script"].diff()
    assert "untitled diagram: new" in kinds["diagram"].summary()

    controller = Controller(settings)
    window = controller.recover(session)
    try:
        assert "kp = 4.2" in window.editor.editor.toPlainText()
        assert window.editor.path == script and window.editor.unsaved  # still to be saved
        assert script.read_text() == "kp = 1.0\n"  # the file itself isn't touched
        types = sorted(b.type for b in window.block_editor.doc.root.blocks.values())
        assert types == ["Constant", "Gain"] and window.block_editor.doc.modified
        assert not recovery.orphaned_sessions()  # offered once
    finally:
        window.close()
    assert not window.autosave.folder.exists()  # a clean close leaves nothing behind


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL")
def test_declining_restores_nothing_and_clears_the_copy(
    qapp, settings, tmp_path, root, monkeypatch
):
    crash_mid_edit(tmp_path, root)
    monkeypatch.setattr("simview.ui.app.ask_restore", lambda session: False)
    controller = Controller(settings)
    assert controller.offer_recovery() is False
    assert controller.window is None
    assert not recovery.orphaned_sessions() and not list(root.glob("session-*"))


def test_autosave_writes_only_unsaved_work(qapp, settings, root):
    from simview.ui.main_window import MainWindow

    w = MainWindow(settings)
    try:
        w.autosave_now()
        assert not w.autosave.folder.exists()  # nothing unsaved, nothing written
        w.editor.editor.insertPlainText("x = 1")
        w.autosave_now()
        s = recovery.load_session(w.autosave.folder)
        assert s is not None and [it.kind for it in s.items] == ["script"]
        assert recovery.orphaned_sessions() == []  # this process is alive: not orphaned
    finally:
        w.close()
