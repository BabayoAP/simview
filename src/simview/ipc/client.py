"""The UI side of the sim process (SE-02): start it, send commands, read state and events.

Qt-free on purpose: the UI polls it from a timer, and tests drive it directly. If the sim
process dies (killed, segfault), `poll()` reports a STOPPED event with the exit code and the
UI keeps running (NF-10); `start()` can launch a new one.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import zmq

from simview.ipc import protocol as proto
from simview.ipc.perception import PerceptionIn
from simview.ipc.record import RowLayout
from simview.ipc.server import serve
from simview.ipc.shm import Frame, Layout, StateBuffer


class SimClient:
    def __init__(self) -> None:
        self.ctx = zmq.Context.instance()
        self.sock: zmq.Socket | None = None
        self.proc: mp.process.BaseProcess | None = None
        self.buffer: StateBuffer | None = None
        self.layout: Layout | None = None
        self.description: proto.Description | None = None
        self.row_layout: RowLayout | None = None  # history row columns (VP-05, DA-01)
        self.scene_path: Path | None = None
        self.key = b""  # per-session message signing key, set by start() (D-136)
        self._dead_reported = False
        self.perception = PerceptionIn()  # VW-08: newest perception frames (D-134)

    # -- lifecycle --------------------------------------------------------------------------
    def start(self, scene_path: str | Path) -> None:
        """Launch a sim process for `scene_path` (stopping any current one)."""
        self.stop()
        self.scene_path = Path(scene_path).resolve()
        self.sock = self.ctx.socket(zmq.PAIR)
        port = self.sock.bind_to_random_port("tcp://127.0.0.1")  # loopback only (D-136)
        self.key = proto.new_key()  # signs every message both ways
        spawn = mp.get_context("spawn")  # same behavior on every OS; no forked Qt state
        # The key goes through multiprocessing's pipe, not the child's command line.
        self.proc = spawn.Process(
            target=serve,
            args=(str(self.scene_path), f"tcp://127.0.0.1:{port}", self.key),
            daemon=True,
        )
        with _no_main_file():
            self.proc.start()
        self._dead_reported = False

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def stop(self, timeout: float = 2.0) -> None:
        if self.proc is not None:
            if self.proc.is_alive():
                self.send(proto.QUIT)
                self.proc.join(timeout)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(timeout)
            self.proc = None
        self._release()
        if self.sock is not None:
            self.sock.close(linger=0)
            self.sock = None

    def _release(self) -> None:
        self.perception.clear()
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None

    # -- commands ---------------------------------------------------------------------------------
    def send(self, cmd: str, **kw: Any) -> None:
        if self.sock is not None and self.alive:
            proto.send(self.sock, self.key, {"cmd": cmd, **kw})

    def play(self) -> None:
        self.send(proto.PLAY)

    def pause(self) -> None:
        self.send(proto.PAUSE)

    def step(self, n: int = 1) -> None:
        self.send(proto.STEP, n=n)

    def reset(self) -> None:
        self.send(proto.RESET)

    def set_variations(
        self,
        data: dict[str, Any] | None,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
        config: str | None = None,
    ) -> None:
        """Faults & Variations panel (SR-01/02): reload the scene with these added, and with a
        named configuration's parameter values (IR-06)."""
        self.send(proto.VARIATIONS, data=data, seed=seed, params=params or {}, config=config)

    def set_speed(self, speed: float) -> None:
        """Playback speed as a multiple of real time (0.1-10); 0 runs as fast as possible."""
        self.send(proto.SPEED, speed=speed)

    def replay(self, path: str | Path) -> None:
        """Show a saved or imported run: the sim reloads, then sends its log as rows."""
        self.send(proto.REPLAY, path=str(path))

    def set_param(self, name: str, value: Any) -> None:
        """SC-05: change a live parameter; the sim applies it before its next tick."""
        self.send(proto.PARAM, name=name, value=value)

    def set_target(self, name: str, pose: Any) -> None:
        self.send(proto.TARGET, name=name, pose=pose)

    def set_body_pose(self, name: str, pos: Any, quat: Any) -> None:
        self.send(proto.BODY_POSE, name=name, pos=pos, quat=quat)

    # -- state and events in ---------------------------------------------------------------
    def poll(self) -> list[dict[str, Any]]:
        """All pending events. READY attaches the state buffer; a dead process is reported once."""
        events: list[dict[str, Any]] = []
        while self.sock is not None and self.sock.poll(0):
            ev = proto.recv(self.sock, self.key)
            if not isinstance(ev, dict):
                continue  # unsigned or forged: dropped unread (D-136)
            if ev.get("event") == proto.READY:
                self._release()
                self.layout = ev["layout"]
                self.description = ev["description"]
                self.row_layout = ev["rows"]
                self.buffer = StateBuffer(ev["layout"], name=ev["shm"])
            elif ev.get("event") == proto.FRAMES:
                self.perception.on_event(ev)
            events.append(ev)
        if self.proc is not None and not self.proc.is_alive() and not self._dead_reported:
            self._dead_reported = True
            events.append({"event": proto.STOPPED, "exitcode": self.proc.exitcode})
        return events

    def frame(self) -> Frame | None:
        return self.buffer.read() if self.buffer is not None else None


@contextmanager
def _no_main_file() -> Iterator[None]:
    """Spawn re-runs `__main__.__file__` in the child. The sim process doesn't need it, and
    in the app `__main__` is the console's namespace (IPython puts it there), whose `__file__`
    is whatever script `%run` ran last: the child would run that script again."""
    main = sys.modules.get("__main__")
    saved = main.__dict__.pop("__file__", None) if main is not None else None
    try:
        yield
    finally:
        if main is not None and saved is not None:
            main.__dict__["__file__"] = saved
