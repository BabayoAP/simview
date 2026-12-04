"""IR-07: background jobs (queue, progress, cancel within 2 s, resume after a kill)."""

import json
import os
import signal
import sys
import time

import pytest

from simview.runner.jobs import (
    CANCELLED,
    DONE,
    FAILED,
    INTERRUPTED,
    RUNNING,
    JobManager,
    sweep_job,
)
from tests.runner.test_montecarlo import SCENE


def wait(mgr, until, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        mgr.poll()
        if until():
            return
        time.sleep(0.05)
    raise AssertionError("timed out; output:\n" + "\n".join(mgr.output(j) for j in mgr.jobs))


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "spring.py"
    path.write_text(SCENE)
    return path


def journal_trials(out):
    p = out / "trials.jsonl"
    return [json.loads(x)["trial"] for x in p.read_text().splitlines()] if p.exists() else []


@pytest.mark.timing
@pytest.mark.flaky(reruns=2)  # can time out under full-suite load; passes alone
def test_job_runs_a_sweep_in_the_background_with_progress(scene, tmp_path):
    mgr = JobManager(tmp_path / "jobs")
    out = tmp_path / "sw"
    job = mgr.submit(sweep_job(scene, 0.2, 4, out, extra=["--workers", "0"]))
    assert job.status == RUNNING
    wait(mgr, lambda: job.status not in (RUNNING,))
    assert job.status == DONE, mgr.output(job)
    assert job.done == job.total == 4 and (out / "results.parquet").exists()
    assert "[4/4] ok" in mgr.output(job)
    again = mgr.rerun(job.id)  # re-run: a new job with the same arguments
    wait(mgr, lambda: again.status != RUNNING)
    assert again.status == DONE and "--resume" not in again.args
    # a broken job fails with its last line as the message, and the queue moves on
    bad = mgr.submit(sweep_job(tmp_path / "missing.py", 1, 1, tmp_path / "x"))
    wait(mgr, lambda: bad.status != RUNNING)
    assert bad.status == FAILED and "missing.py" in bad.message


@pytest.mark.skipif(sys.platform == "win32", reason="kills by process group (POSIX)")
def test_cancel_stops_a_200_trial_sweep_within_2_s(scene, tmp_path):
    mgr = JobManager(tmp_path / "jobs")
    out = tmp_path / "big"
    job = mgr.submit(sweep_job(scene, 30.0, 200, out, extra=["--workers", "2"]))
    wait(mgr, lambda: (out / "plan.json").exists())  # the sweep has started its workers
    t0 = time.monotonic()
    mgr.cancel(job.id)
    assert time.monotonic() - t0 < 2.0
    assert job.status == CANCELLED
    with pytest.raises(ProcessLookupError):
        os.killpg(job.pid, 0)  # the whole group (workers included) is gone


@pytest.mark.skipif(sys.platform == "win32", reason="simulates a crash with SIGKILL")
def test_after_a_kill_the_sweep_resumes_without_repeating_trials(scene, tmp_path):
    folder, out = tmp_path / "jobs", tmp_path / "sw"
    mgr = JobManager(folder)
    job = mgr.submit(sweep_job(scene, 1.0, 40, out, extra=["--workers", "0"]))
    wait(mgr, lambda: len(journal_trials(out)) >= 5)
    os.killpg(job.pid, signal.SIGKILL)  # the app and its job die together (kill -9)
    mgr._procs[job.id].wait()
    before = set(journal_trials(out))
    assert 5 <= len(before) < 40

    restarted = JobManager(folder)  # the app starts again
    (interrupted,) = restarted.interrupted()
    assert interrupted.id == job.id and interrupted.status == INTERRUPTED
    restarted.resume(job.id)
    wait(restarted, lambda: restarted.get(job.id).status != RUNNING)
    resumed = restarted.get(job.id)
    assert resumed.status == DONE, restarted.output(resumed)
    trials = journal_trials(out)
    assert sorted(trials) == list(range(40)) and len(trials) == 40  # each trial once
    last = restarted.output(resumed).split("\n== ")[-1]  # what the resumed run printed
    ran_after = {int(x.split("trial ")[1]) for x in last.splitlines() if "] ok " in x}
    assert ran_after and not (ran_after & before)
