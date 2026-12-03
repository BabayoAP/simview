"""The sim process (SE-02): loads a scene file, runs it paced or flat out, and publishes state.

Runs in a child process started by `SimClient`. A user-code exception (in the scene file or a
controller) is sent to the UI as a traceback and pauses the run; the process stays up (NF-10).
`print` output from scene code is forwarded to the UI console.
"""

from __future__ import annotations

import io
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import zmq

from simview.ipc import protocol as proto
from simview.ipc.perception import PerceptionOut
from simview.ipc.record import RowLayout, record_row, replay_rows, row_layout
from simview.ipc.shm import Layout, StateBuffer

PUBLISH_PERIOD = 1 / 120  # s of wall time between state frames (twice the 60 Hz render rate)
MAX_BATCH = 2000  # ticks per loop iteration when running flat out, so commands stay responsive
IDLE_POLL_MS = 10
RTF_WINDOW = 0.5  # s of wall time the reported real-time factor averages over


class _Forward(io.TextIOBase):
    """stdout/stderr of scene code -> LOG events."""

    def __init__(self, server: Server, stream: str) -> None:
        self.server, self.stream = server, stream
        self._pending = ""

    def write(self, s: str) -> int:
        # Line-buffered: print("a", 1) writes "a", " ", "1", "\n" separately.
        self._pending += s
        if "\n" in self._pending:
            lines, self._pending = self._pending.rsplit("\n", 1)
            self.server.send({"event": proto.LOG, "stream": self.stream, "text": lines + "\n"})
        return len(s)

    def flush(self) -> None:
        if self._pending:
            text, self._pending = self._pending, ""
            self.server.send({"event": proto.LOG, "stream": self.stream, "text": text})


class Server:
    def __init__(self, scene_path: str, address: str, key: bytes = b"") -> None:
        self.scene_path = scene_path
        self.extra_variations: dict[str, Any] | None = None  # from the Faults & Variations panel
        self.seed_override: int | None = None
        self.param_overrides: dict[str, Any] = {}  # a named configuration's values (IR-06)
        self.config: str | None = None
        self.key = key  # signs every message both ways (D-136); SimClient passes a random one
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PAIR)
        self.sock.connect(address)
        self.buffer: StateBuffer | None = None
        self.sim: Any = None
        self.scene: Any = None
        self.running = False
        self.speed = 1.0  # x real time; 0 = as fast as possible (SE-10)
        self.rtf = 0.0
        self._published = 0.0
        self._pace_wall = 0.0
        self._pace_sim = 0.0
        self._last_draws: list[tuple] | None = None
        self.perception: PerceptionOut | None = None  # VW-08: perception frames out (D-134)
        self.row_layout: RowLayout | None = None
        self._rows: list[np.ndarray] = []  # recorded since the last publish
        self._rtf_samples: list[tuple[float, float]] = []  # (wall, sim t) over RTF_WINDOW

    # -- loading --------------------------------------------------------------------------
    def load(self) -> bool:
        from simview.core.scheduler import Sim
        from simview.runner.headless import load_scene
        from simview.toolboxes.registry import discover

        discover()  # TB-01: the sim process finds installed toolboxes too
        self.running = False
        try:
            scene = load_scene(
                Path(self.scene_path),
                params=self.param_overrides or None,
                config=self.config,
            )
            robustness = self._add_panel_variations(scene)
            sim = Sim(scene)
            robustness["drawn"] = sim.variations.record() if sim.variations is not None else {}
            desc = proto.describe(scene)
        except Exception:  # noqa: BLE001 - any user error must reach the console (NF-10)
            self.error()
            return False
        self._close_sim()  # the previous run ends: its pipelines finish their files
        self.scene, self.sim = scene, sim
        if self.perception is not None:
            self.perception.close()
        self.perception = PerceptionOut(sim)
        markers = [e.name for e in desc.entities if e.has_marker]
        n_bodies = scene.world.model.nbody if scene.world is not None else 0
        layout = Layout.build(
            [e.name for e in desc.entities],
            [len(scene[e.name].x) for e in desc.entities],
            markers,
            n_bodies,
        )
        if self.buffer is not None:
            self.buffer.close(unlink=True)
        self.buffer = StateBuffer(layout, create=True)
        self.row_layout = row_layout(scene, layout)
        self._rows = []
        self.send(
            {
                "event": proto.READY,
                "layout": layout,
                "rows": self.row_layout,
                "shm": self.buffer.name,
                "description": desc,
                "robustness": robustness,
            }
        )
        try:
            self.record()
        except Exception:  # noqa: BLE001 - a broken log channel must reach the console
            self.error()
        self.publish(force=True)
        return True

    def replay(self, path: str) -> None:
        """Reload the scene, then send a saved run's log as history rows (RI-01, RI-06)."""
        if not self.load():
            return
        assert self.row_layout is not None
        try:
            rows, dt = replay_rows(self.scene, self.sim, self.row_layout, path)
        except Exception:  # noqa: BLE001 - a bad log must reach the console, not kill the sim
            self.error()
            return
        finally:  # the live sim goes back to its start state
            for e in self.scene.entities.values():
                e.reset()
            if self.scene.world is not None:
                self.scene.world.reset()
            self.sim.tick = 0
        self.send({"event": proto.REPLAYED, "rows": rows, "dt": dt, "path": path})

    def _add_panel_variations(self, scene: Any) -> dict[str, Any]:  # noqa: ANN401 - a Scene
        """Add the panel's randomizations and faults to the freshly loaded scene. A bad one
        is reported to the panel and the console; the scene still loads without them."""
        from simview.core.variation import VariationError, describe_targets

        info: dict[str, Any] = {
            "declared": scene.variations.to_data(),  # the scene file's own
            "targets": describe_targets(scene),
            "error": "",
        }
        if self.seed_override is not None:
            scene.seed = self.seed_override
        info["seed"] = scene.seed
        if self.extra_variations:
            before = (list(scene.variations.randomizations), list(scene.variations.faults))
            try:
                scene.add_variations(
                    self.extra_variations.get("randomize"), self.extra_variations.get("faults", ())
                )
            except VariationError as exc:
                scene.variations.restore(*before)
                info["error"] = str(exc)
                self.send({"event": proto.LOG, "stream": "stderr", "text": f"{exc}\n"})
        return info

    def _close_sim(self) -> None:
        """End the current run (`Sim.close()`); a failing user `close()` reaches the console."""
        if self.sim is None:
            return
        try:
            self.sim.close()
        except Exception:  # noqa: BLE001 - a user stage's close() must not kill the sim
            self.error()

    def send(self, msg: dict[str, Any]) -> None:
        proto.send(self.sock, self.key, msg)

    def error(self) -> None:
        self.running = False
        self.send({"event": proto.ERROR, "traceback": traceback.format_exc()})

    # -- state out ------------------------------------------------------------------------------
    def record(self) -> None:
        """Queue the history row for the current tick (sent with the next publish)."""
        assert self.row_layout is not None
        self._rows.append(record_row(self.scene, self.sim, self.row_layout))

    def publish(self, force: bool = False) -> None:
        now = time.monotonic()
        if self.buffer is None or (not force and now - self._published < PUBLISH_PERIOD):
            return
        self._published = now
        scene, sim = self.scene, self.sim
        bodies = None
        if scene.world is not None:
            d = scene.world.data
            scene.world.kinematics()  # poses of the state just stepped to (mocap included)
            bodies = np.hstack([d.xpos, d.xquat])
        if self._rows:
            rows, self._rows = np.vstack(self._rows), []
            self.send({"event": proto.ROWS, "rows": rows})
        layout = self.buffer.layout
        self.buffer.write(
            tick=sim.tick,
            t=sim.t,
            rtf=self.rtf,
            running=self.running,
            wall=now,
            speed=self.speed,
            states={n: scene[n].x for n in layout.entity_names},
            markers={n: scene[n].position() for n in layout.marker_entities},
            bodies=bodies,
        )
        draws = proto.draws_payload(sim.draw.snapshot())
        if not proto.same_draws(self._last_draws, draws):
            self._last_draws = draws
            self.send({"event": proto.DRAWS, "draws": draws, "tick": sim.tick})
        if self.perception is not None and self.perception.active:
            for ev in self.perception.events():
                self.send(ev)

    # -- commands -------------------------------------------------------------------------------
    def handle(self, msg: dict[str, Any]) -> bool:
        """Apply one command; False means quit."""
        cmd = msg.get("cmd")
        if cmd == proto.QUIT:
            return False
        if cmd == proto.RESET:
            self.load()
            return True
        if cmd == proto.VARIATIONS:
            self.extra_variations = msg.get("data") or None
            seed = msg.get("seed")
            self.seed_override = None if seed is None else int(seed)
            self.param_overrides = dict(msg.get("params") or {})
            self.config = msg.get("config")
            self.load()
            return True
        if cmd == proto.REPLAY:
            self.replay(str(msg["path"]))
            return True
        if self.sim is None:
            return True
        if cmd == proto.PLAY:
            self.running = True
            self._rtf_samples.clear()
            self._pace_wall, self._pace_sim = time.monotonic(), self.sim.t
        elif cmd == proto.PAUSE:
            self.running = False
            self.publish(force=True)
        elif cmd == proto.STEP:
            self.running = False
            self.advance(int(msg.get("n", 1)))
            self.publish(force=True)
        elif cmd == proto.SPEED:
            self.speed = float(msg["speed"])
            self._rtf_samples.clear()
            self._pace_wall, self._pace_sim = time.monotonic(), self.sim.t
        elif cmd == proto.TARGET:
            self.scene.targets[msg["name"]].pose = np.array(msg["pose"], dtype=np.float64)
            self.publish(force=True)
        elif cmd == proto.PARAM:
            try:
                self.sim.params.set(str(msg["name"]), msg["value"])
            except (AttributeError, TypeError) as exc:
                self.send({"event": proto.LOG, "stream": "stderr", "text": f"{exc}\n"})
            self.send({"event": proto.PARAMS, "values": self.sim.params.to_dict()})
        elif cmd == proto.BODY_POSE:
            body = self.scene[msg["name"]]
            body.x[:3] = msg["pos"]
            body.x[3:7] = msg["quat"]
            body.x[7:] = 0.0  # a dragged object starts at rest
            self.record()  # the current tick's row now shows the new pose
            self.publish(force=True)
        return True

    def _measure_rtf(self) -> None:
        now = time.monotonic()
        samples = self._rtf_samples
        samples.append((now, self.sim.t))
        while len(samples) > 2 and now - samples[1][0] >= RTF_WINDOW:
            samples.pop(0)
        (w0, t0), (w1, t1) = samples[0], samples[-1]
        if w1 > w0:
            self.rtf = (t1 - t0) / (w1 - w0)

    def advance(self, n: int) -> None:
        try:
            for _ in range(n):
                self.sim.step()
                self.record()
        except Exception:  # noqa: BLE001 - user controller errors pause the run (NF-10)
            self.error()
            self.publish(force=True)  # the UI must see the run as paused

    # -- loop -----------------------------------------------------------------------------------
    def run(self) -> None:
        sys.stdout = _Forward(self, "stdout")  # type: ignore[assignment]
        sys.stderr = _Forward(self, "stderr")  # type: ignore[assignment]
        try:
            self._loop()
        finally:  # also on a crash: shared memory is unlinked and the run's files finished
            self._close_sim()
            if self.buffer is not None:
                self.buffer.close(unlink=True)
                self.buffer = None
            if self.perception is not None:
                self.perception.close()
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__  # the socket closes next
            self.send({"event": proto.STOPPED})
            self.sock.close(linger=500)
            self.ctx.term()

    def _loop(self) -> None:
        self.load()
        poller = zmq.Poller()
        poller.register(self.sock, zmq.POLLIN)
        alive = True
        while alive:
            timeout = 0 if self.running else IDLE_POLL_MS
            while dict(poller.poll(timeout)).get(self.sock):
                msg = proto.recv(self.sock, self.key)
                if not isinstance(msg, dict):
                    continue  # unsigned or forged: dropped unread (D-136)
                if not self.handle(msg):
                    alive = False
                    break
                timeout = 0
            if not alive or not self.running or self.sim is None:
                continue
            start_wall = time.monotonic()
            if self.speed > 0:
                # Paced (SE-10): step until sim time catches up with speed x wall time.
                due = self._pace_sim + (time.monotonic() - self._pace_wall) * self.speed
                n = min(MAX_BATCH, int((due - self.sim.t) / self.sim.dt))
                if n <= 0:
                    self.publish()
                    time.sleep(0.0005)
                    continue
            else:
                n = MAX_BATCH
                deadline = start_wall + PUBLISH_PERIOD
            done = 0
            while done < n and self.running:
                self.advance(1)
                done += 1
                if self.speed <= 0 and time.monotonic() >= deadline:
                    break
            self._measure_rtf()
            self.publish()


def serve(scene_path: str, address: str, key: bytes) -> None:
    """Entry point of the sim process; `key` signs the messages (D-136)."""
    Server(scene_path, address, key).run()
