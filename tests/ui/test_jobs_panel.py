"""IR-07: the Jobs panel and the no-code sweep dialog."""

import time
from pathlib import Path

import pytest

from simview.runner import jobs as jb
from simview.ui.jobs_panel import JobsPanel, SweepDialog, fmt_eta
from simview.ui.main_window import MainWindow
from tests.runner.test_montecarlo import SCENE


@pytest.fixture
def scene(tmp_path):
    p = tmp_path / "spring.py"
    p.write_text(SCENE)
    return p


def wait(panel, until, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        panel.poll()
        if until():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_panel_shows_progress_and_notifies(qapp, settings, scene, tmp_path):
    w = MainWindow(settings)
    panel = JobsPanel(jb.JobManager(tmp_path / "jobs"))
    done: list = []
    panel.finished.connect(done.append)
    dialog = SweepDialog(scene, {"k": 4.0, "c": 0.5, "name": "x"}, None)
    assert set(dialog.params) == {"k", "c"}  # numbers only; blank keeps the scene value
    dialog.params["k"].setText("uniform(2, 6)")
    dialog.trials.setValue(5)
    dialog.duration.setValue(0.2)
    job = panel.submit(dialog.job(tmp_path / "sw", tmp_path / "in"))
    assert "--param" in job.args and "k=uniform(2, 6)" in job.args
    item = panel.items[job.id]
    assert item.text(1) == "Running" and panel.tree.itemWidget(item, 2) is not None
    wait(panel, lambda: done)
    assert done[0] is job and job.status == jb.DONE
    assert panel.tree.itemWidget(item, 2) is None  # finished: the count as text, no bar
    assert item.text(2) == "5/5" and item.text(1) == "Done"
    view = w.open_sweep(job.result)  # what Open Results does for a sweep
    assert view is not None and len(view.res) == 5
    w._job_finished(job)
    assert w._job_button.text() == "Open Results"
    panel.clear_finished()
    assert not panel.items
    w.close()


def test_dialog_rejects_bad_distribution_text(qapp, scene):
    dialog = SweepDialog(scene, {"k": 4.0}, {"randomize": {"spring.x": {"scale": "1"}}})
    dialog.params["k"].setText("uniform(2")
    dialog.accept()
    assert dialog.result() == 0 and dialog.error.text()  # stays open with the error
    assert dialog.use_variations.isChecked()  # the panel's entries are included by default


def test_interrupted_jobs_get_a_resume_banner(qapp, tmp_path):
    folder = tmp_path / "jobs"
    m = jb.JobManager(folder)
    j = jb.Job("Sweep · x", ["sweep", "x.py"], "sweep", resume_args=["sweep", "x.py", "--resume"])
    j.status, j.pid = jb.RUNNING, 999_999  # a process that's gone, with no exit code
    m.jobs.append(j)
    m.save()
    panel = JobsPanel(jb.JobManager(folder))
    assert not panel.banner.isHidden() and "Sweep · x" in panel.banner.text()
    panel.tree.topLevelItem(0).setSelected(True)
    assert panel.buttons["resume"].isEnabled() and not panel.buttons["cancel"].isEnabled()


def test_eta_text():
    assert fmt_eta(None) == "" and fmt_eta(65) == "1:05" and fmt_eta(3725) == "1:02:05"
    j = jb.Job("t", [], status=jb.RUNNING, started=time.time() - 10, done=5, total=20)
    assert j.eta() == pytest.approx(30, abs=1)


def test_main_window_has_jobs_actions(qapp, settings):
    w = MainWindow(settings)
    for aid in ("jobs.sweep", "jobs.suite", "jobs.run"):
        assert w.actions_.get(aid)
    w.actions_.get("jobs.sweep").trigger()  # no scene: a message, not a crash
    assert "Open a scene" in w.statusBar().currentMessage()
    assert isinstance(w.jobs.manager.folder, Path)
    w.close()
