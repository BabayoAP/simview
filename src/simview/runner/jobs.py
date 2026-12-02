"""Background jobs (IR-07): sweeps, suites and long headless runs in their own processes,
with a queue, progress, cancel, re-run, and resume after the app was killed.

Each job runs `python -m simview.runner.jobs exec <job folder> -- <simview args>`, which calls
the `simview` command and writes its exit code to `exit` in the job folder, so a job that
outlives the app (it runs in its own process group) is still known to have finished. The queue
is saved as `jobs.json`; on start, a job that was running but whose process is gone and has no
exit code is *interrupted*, and `resume` restarts it (a sweep continues from its journal)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from simview.runner import progress

QUEUED, RUNNING, DONE, FAILED, CANCELLED, INTERRUPTED = (
    "queued",
    "running",
    "done",
    "failed",
    "cancelled",
    "interrupted",
)
ACTIVE = (QUEUED, RUNNING)
CANCEL_GRACE_S = 1.5  # SIGTERM first, then SIGKILL: well inside IR-07's 2 s


@dataclass
class Job:
    title: str
    args: list[str]  # `simview` arguments, e.g. ["sweep", "scene.py", "--duration", "30"]
    kind: str = "run"  # "sweep", "suite" or "run"
    cwd: str = ""
    result: str | None = None  # file or folder to open when it finishes
    resume_args: list[str] | None = None  # arguments that continue it after an interruption
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    status: str = QUEUED
    pid: int | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    done: int = 0
    total: int = 0
    exit_code: int | None = None
    message: str = ""

    def eta(self, now: float | None = None) -> float | None:
        """Seconds left, from the rate so far (None until there is one)."""
        if self.status != RUNNING or not self.started or not self.total or self.done <= 0:
            return None
        rate = ((now or time.time()) - self.started) / self.done
        return max(0.0, rate * (self.total - self.done))

    @property
    def fraction(self) -> float | None:
        return min(1.0, self.done / self.total) if self.total else None


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a finished child we started is a zombie until reaped; reap it so it reads as gone
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return True  # not our child: it exists
    return done == 0


class JobManager:
    """The queue. `poll()` (the app calls it a few times a second) advances it and returns the
    jobs that just finished. One job runs at a time by default: sweeps already use every core."""

    def __init__(self, folder: str | Path, max_running: int = 1) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.max_running = max_running
        self.jobs: list[Job] = []
        self._procs: dict[str, subprocess.Popen] = {}
        self._load()

    # -- persistence ---------------------------------------------------------------------------
    @property
    def _file(self) -> Path:
        return self.folder / "jobs.json"

    def _load(self) -> None:
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = []
        names = Job.__dataclass_fields__
        for item in raw:
            try:
                job = Job(**{k: v for k, v in item.items() if k in names})
            except TypeError:
                continue
            if job.status == RUNNING:
                code = self._exit_code(job)
                if code is not None:
                    self._finish(job, code)
                elif not _alive(job.pid):
                    job.status = INTERRUPTED
                    job.message = "Interrupted (SimView or the computer stopped)"
            self.jobs.append(job)
        self.save()

    def save(self) -> None:
        tmp = self._file.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(j) for j in self.jobs], indent=1), encoding="utf-8")
        os.replace(tmp, self._file)

    # -- queue ---------------------------------------------------------------------------------
    def job_dir(self, job: Job) -> Path:
        return self.folder / job.id

    def output(self, job: Job) -> str:
        """What the job printed so far."""
        try:
            return (self.job_dir(job) / "output.txt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def get(self, job_id: str) -> Job:
        return next(j for j in self.jobs if j.id == job_id)

    def submit(self, job: Job) -> Job:
        job.cwd = job.cwd or os.getcwd()
        self.jobs.append(job)
        self.poll()
        self.save()
        return job

    def interrupted(self) -> list[Job]:
        return [j for j in self.jobs if j.status == INTERRUPTED]

    def running(self) -> list[Job]:
        return [j for j in self.jobs if j.status == RUNNING]

    def _start(self, job: Job, args: list[str]) -> None:
        d = self.job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        (d / "exit").unlink(missing_ok=True)
        (d / "progress.json").unlink(missing_ok=True)
        env = {**os.environ, progress.ENV: str(d / "progress.json"), "PYTHONUNBUFFERED": "1"}
        cmd = [sys.executable, "-m", "simview.runner.jobs", "exec", str(d), "--", *args]
        kw: dict[str, Any] = {}
        if sys.platform == "win32":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            kw["start_new_session"] = True  # its own group: cancel stops the sweep's workers too
        out = (d / "output.txt").open("ab")
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        out.write(f"== {stamp}  simview {' '.join(args)}\n".encode())
        out.flush()
        proc = subprocess.Popen(
            cmd, cwd=job.cwd or None, env=env, stdout=out, stderr=subprocess.STDOUT, **kw
        )
        out.close()
        self._procs[job.id] = proc
        job.pid, job.status, job.started = proc.pid, RUNNING, time.time()
        job.finished, job.exit_code, job.message = None, None, ""

    def _exit_code(self, job: Job) -> int | None:
        try:
            return int((self.job_dir(job) / "exit").read_text().strip())
        except (OSError, ValueError):
            return None

    def _finish(self, job: Job, code: int) -> None:
        job.exit_code = code
        job.finished = time.time()
        if job.status != CANCELLED:
            job.status = DONE if code == 0 else FAILED
            if code != 0 and not job.message:
                tail = [ln for ln in self.output(job).splitlines() if ln.strip()][-1:]
                job.message = tail[0][:200] if tail else f"exit code {code}"
        self._procs.pop(job.id, None)

    def poll(self) -> list[Job]:
        """Update progress, collect finished jobs, start queued ones. Returns the newly
        finished (done or failed) jobs."""
        finished: list[Job] = []
        changed = False
        for job in self.running():
            p = progress.read(self.job_dir(job) / "progress.json")
            if p:
                job.done, job.total = int(p.get("done", 0)), int(p.get("total", 0))
            proc = self._procs.get(job.id)
            code = proc.poll() if proc is not None else None
            if code is None and proc is None and not _alive(job.pid):
                code = self._exit_code(job)
                if code is None:
                    job.status, job.message = INTERRUPTED, "The job's process stopped"
                    changed = True
                    continue
            if code is not None:
                written = self._exit_code(job)
                self._finish(job, written if written is not None else code)
                finished.append(job)
                changed = True
        free = self.max_running - len(self.running())
        for job in [j for j in self.jobs if j.status == QUEUED][: max(0, free)]:
            self._start(job, job.args)
            changed = True
        if changed:
            self.save()
        return finished

    def cancel(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status == QUEUED:
            job.status = CANCELLED
        elif job.status == RUNNING:
            job.status = CANCELLED
            _kill_group(job.pid, self._procs.get(job.id))
            self._finish(job, -1)
        self.save()

    def rerun(self, job_id: str) -> Job:
        old = self.get(job_id)
        args = [a for a in old.args if a != "--resume"]
        new = Job(old.title, args, old.kind, old.cwd, old.result, old.resume_args)
        return self.submit(new)

    def resume(self, job_id: str) -> Job:
        """Continue an interrupted (or cancelled) job: a sweep skips the trials it finished."""
        job = self.get(job_id)
        job.status = QUEUED
        job.args = job.resume_args or job.args
        job.message = ""
        self.poll()
        self.save()
        return job

    def remove(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status in ACTIVE:
            self.cancel(job_id)
        self.jobs.remove(job)
        self.save()

    def clear_finished(self) -> None:
        self.jobs = [j for j in self.jobs if j.status in ACTIVE or j.status == INTERRUPTED]
        self.save()


def _kill_group(pid: int | None, proc: subprocess.Popen | None) -> None:
    if not pid:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        if proc is not None:
            proc.wait(timeout=5)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + CANCEL_GRACE_S
    while time.monotonic() < deadline:
        if (proc.poll() is not None) if proc is not None else not _alive(pid):
            break
        time.sleep(0.02)
    try:
        os.killpg(pid, signal.SIGKILL)  # the group: the sweep's worker processes too
    except ProcessLookupError:
        pass
    if proc is not None:
        proc.wait(timeout=5)


def sweep_job(
    scene: str | Path,
    duration: float,
    trials: int,
    out: str | Path,
    *,
    seed: int = 0,
    extra: list[str] | None = None,
    title: str | None = None,
) -> Job:
    """A sweep as a job, resumable from its journal."""
    args = ["sweep", str(scene), "--duration", f"{duration:g}", "--trials", str(trials)]
    args += ["--seed", str(seed), "--out", str(out), *(extra or [])]
    name = title or f"Sweep · {Path(scene).parent.name or Path(scene).stem} · {trials} trials"
    return Job(name, args, "sweep", result=str(out), resume_args=[*args, "--resume"])


def suite_job(suite: str | Path, out: str | Path) -> Job:
    args = ["test", str(suite), "--out", str(out)]
    return Job(f"Suite · {Path(suite).name}", args, "suite", result=str(Path(out) / "report.html"))


def run_job(scene: str | Path, duration: float, out: str | Path) -> Job:
    args = ["run", str(scene), "--headless", "--duration", f"{duration:g}", "--out", str(out)]
    return Job(f"Run · {Path(scene).stem} · {duration:g} s", args, "run", result=str(out))


def _exec(argv: list[str]) -> int:
    """`python -m simview.runner.jobs exec <folder> -- <simview args>`."""
    folder, args = Path(argv[0]), argv[2:]
    from simview.cli import main

    try:
        code = main(args)
    except SystemExit as exc:  # argparse errors
        code = exc.code if isinstance(exc.code, int) else 2
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    (folder / "exit").write_text(str(int(code or 0)), encoding="utf-8")
    return int(code or 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["exec"]:
        sys.exit(_exec(sys.argv[2:]))
    sys.exit("usage: python -m simview.runner.jobs exec <folder> -- <simview args>")
