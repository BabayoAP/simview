"""Measure SimView against the PRD's non-functional targets NF-02, NF-03, NF-05, NF-06, NF-07
(M10 performance pass, D-117). NF-01 and NF-04 are measured by the GL and IPC tests.

    python benchmarks/nf_bench.py              # all, quick (NF-07 on a 60 s run, scaled)
    python benchmarks/nf_bench.py nf03 nf07 --full   # NF-07 on the real 10-minute run

Performance regression gate (MO-02, D-152): run on the reference Mac before merging a
milestone. `--json OUT` saves the numbers; `--baseline FILE` compares with a saved run and exits
1 if a target is missed or a measurement got worse than `--tolerance` (default 15 %). CI
runners are too noisy to gate on, so CI doesn't run this.

    python benchmarks/nf_bench.py --json benchmarks/baseline-mac.json        # after a release
    python benchmarks/nf_bench.py --baseline benchmarks/baseline-mac.json    # before a merge

Close other busy apps first: on a chip with two performance cores, two busy browser tabs push
the sim onto efficiency cores and cost ~30 % (seen 2026-12-01). `--repeat 3` keeps the best of
three runs per check, which filters short bursts of load; the script warns when the machine is
busy.

Each check runs in a fresh child process, so imports and startup are counted where the target
includes them (NF-05) and memory isn't shared between checks. Prints one line per target and
a Markdown table at the end (pasted into docs/PROGRESS.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UC2 = ROOT / "src" / "simview" / "templates" / "drone_delivery" / "scene.py"
UC3 = ROOT / "examples" / "ur5_pick.py"

# Child-process snippets. Each prints one JSON object on its last line.
RTF = """
import json, sys, time
from simview.runner.headless import load_scene
from simview.runner.run import run
scene = load_scene(sys.argv[1])
scene.dt = float(sys.argv[2])
r = run(scene, float(sys.argv[3]), out=sys.argv[4])
print(json.dumps({"rtf": r.rtf, "wall": r.wall_s, "ticks": r.ticks}))
"""

PEAK_RSS = """
def peak_rss_mb():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    except ImportError:  # Windows: psutil comes with ipykernel
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
"""

MEMORY = (
    """
import json, sys
from simview.runner.headless import load_scene
from simview.runner.run import run
scene = load_scene(sys.argv[1])
scene.dt = float(sys.argv[2])
r = run(scene, float(sys.argv[3]), out=sys.argv[4])
"""
    + PEAK_RSS
    + 'print(json.dumps({"peak_mb": peak_rss_mb(), "rtf": r.rtf}))\n'
)

COLD_START = """
import json, os, sys, time
import psutil
born = psutil.Process().create_time()
from qtpy.QtCore import QTimer
from simview.ui.app import Controller, create_app, default_settings
app = create_app([sys.argv[0]])
controller = Controller(default_settings())
which = sys.argv[1]
if which == "start":
    shown = controller.start
    controller.start.show()
else:
    shown = controller.open_window("untitled", "Untitled")
def usable():
    # The event loop is running and the window has painted: it takes input now.
    print(json.dumps({"seconds": time.time() - born}), flush=True)
    shown.close()
    app.quit()
QTimer.singleShot(0, usable)
app.exec()
os._exit(0)  # skip slow interpreter teardown (VTK, kernel); not part of startup
"""


def child(code: str, *args: str, env: dict[str, str] | None = None) -> dict[str, float]:
    out = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, **(env or {})},
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"child failed ({out.returncode}):\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


# A fixed pure-Python workload (float math, lists, dicts, calls: what a tick does), timed in a
# fresh process. Machine load slows it and the sim alike, so the gate compares speeds relative
# to it (D-152); a real regression slows only the sim.
CALIBRATE = """
import json, time
def work():
    acc, d = 0.0, {}
    for i in range(200_000):
        x = [i * 0.5, i * 0.25, 1.0]
        acc += x[0] * x[1] - x[2] / (1.0 + i)
        d[i & 1023] = acc
    return acc
best = float("inf")
for _ in range(5):
    t0 = time.perf_counter(); work(); best = min(best, time.perf_counter() - t0)
print(json.dumps({"ops": 1.0 / best}))
"""


def calibrate() -> float:
    """Reference workloads per second right now (best of 5, in a fresh process)."""
    return float(child(CALIBRATE)["ops"])


# Each check returns (text, target, ok, value, higher_is_better): the value is what the
# regression gate compares (MO-02).
Result = tuple[str, str, bool, float, bool]


def nf02(tmp: Path, full: bool) -> Result:
    r = child(RTF, str(UC3), "1e-3", "10", str(tmp / "uc3.parquet"))
    rtf = r["rtf"]
    return f"{rtf:.1f}x (UC-3 pick, dt 1 ms, 10 s)", ">= 20x", rtf >= 20, rtf, True


def nf03(tmp: Path, full: bool) -> Result:
    r = child(RTF, str(UC2), "1e-3", "30", str(tmp / "uc2.parquet"))
    rtf = r["rtf"]
    return f"{rtf:.1f}x (UC-2, dt 1 ms, 30 s)", ">= 10x", rtf >= 10, rtf, True


def nf05(tmp: Path, full: bool) -> Result:
    env = {"QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "")}
    child(COLD_START, "start", env=env)  # first launch warms the OS file cache
    start = min(child(COLD_START, "start", env=env)["seconds"] for _ in range(3))
    main = min(child(COLD_START, "main", env=env)["seconds"] for _ in range(3))
    text = f"start screen {start:.2f} s, main window {main:.2f} s (best of 3)"
    return text, "<= 4 s", max(start, main) <= 4.0, max(start, main), False


def nf06(tmp: Path, full: bool) -> Result:
    digests = set()
    for i in range(10):
        path = tmp / f"det{i}.parquet"
        child(RTF, str(UC2), "1e-3", "5", str(path))
        digests.add(hashlib.sha256(path.read_bytes()).hexdigest())
    n = len(digests)
    return f"{n} distinct log(s) in 10 UC-2 runs (5 s)", "1", n == 1, float(n), False


def nf07(tmp: Path, full: bool) -> Result:
    seconds = 600.0 if full else 60.0
    r = child(MEMORY, str(UC2), "1e-3", str(seconds), str(tmp / "mem.parquet"))
    peak = r["peak_mb"]
    if full:
        return f"peak {peak:.0f} MB (UC-2, 10 min)", "<= 2048 MB", peak <= 2048, peak, False
    # The log is preallocated (rows x columns x 8 bytes) and dominates growth: scale it.
    base = child(MEMORY, str(UC2), "1e-3", "1", str(tmp / "mem0.parquet"))["peak_mb"]
    est = base + (peak - base) * 600.0 / (seconds - 1.0)
    text = f"peak {peak:.0f} MB at 60 s, ~{est:.0f} MB est. for 10 min (--full measures it)"
    return text, "<= 2048 MB", est <= 2048, est, False


SPEED_CHECKS = {"NF-02", "NF-03", "NF-05"}  # scale with machine speed (memory, NF-06 don't)


def compare(
    current: dict[str, dict],
    baseline: dict[str, dict],
    tolerance: float,
    speed: float = 1.0,
) -> list[str]:
    """Regressions of `current` against `baseline` (both `{label: {"value", "ok",
    "higher_is_better"}}`): a missed target, or a value worse than the baseline by more than
    `tolerance` (relative). `speed` is this machine's calibration over the baseline's (below 1
    when it is busier): speed checks expect the baseline scaled by it. Only checks in both are
    compared."""
    problems = []
    for label, cur in current.items():
        if not cur["ok"]:
            problems.append(f"{label}: target missed ({cur.get('text', cur['value'])})")
        base = baseline.get(label)
        if base is None:
            continue
        b, v = float(base["value"]), float(cur["value"])
        if label in SPEED_CHECKS:
            b = b * speed if cur["higher_is_better"] else b / speed
        if cur["higher_is_better"]:
            worse, limit = v < b * (1 - tolerance), b * (1 - tolerance)
        else:
            worse, limit = v > b * (1 + tolerance), b * (1 + tolerance)
        if worse:
            change = (v - b) / b * 100 if b else float("inf")
            problems.append(
                f"{label}: {v:.4g} vs baseline {b:.4g} ({change:+.0f} %, limit {limit:.4g})"
            )
    return problems


CHECKS = {"nf02": nf02, "nf03": nf03, "nf05": nf05, "nf06": nf06, "nf07": nf07}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checks", nargs="*", help=f"any of {', '.join(CHECKS)} (default: all)")
    parser.add_argument("--full", action="store_true", help="NF-07 on the full 10-minute run")
    parser.add_argument("--json", type=Path, help="save the measurements here (MO-02)")
    parser.add_argument("--baseline", type=Path, help="compare with a saved --json run")
    parser.add_argument(
        "--tolerance", type=float, default=0.15, help="allowed relative slowdown (0.15)"
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="best of N runs per check (gate: use 3)"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # the table's marks
    unknown = set(args.checks) - set(CHECKS)
    if unknown:
        parser.error(f"unknown check(s): {', '.join(sorted(unknown))}")
    rows = []
    results: dict[str, dict] = {}
    cal_before = calibrate()
    with tempfile.TemporaryDirectory() as d:
        for name in args.checks or CHECKS:
            tries = [CHECKS[name](Path(d), args.full) for _ in range(max(1, args.repeat))]
            best = max if tries[0][4] else min  # the best run: least disturbed by other load
            measured, target, ok, value, higher = best(tries, key=lambda r: r[3])
            label = f"NF-{name[2:]}"
            print(f"{label}: {measured}  target {target}  {'PASS' if ok else 'MISS'}", flush=True)
            rows.append((label, target, measured, "✅" if ok else "❌"))
            key = f"{label} full" if name == "nf07" and args.full else label  # not comparable
            results[key] = {
                "value": value,
                "higher_is_better": higher,
                "ok": ok,
                "text": measured,
                "target": target,
            }
    cal = max(cal_before, calibrate())  # before and after: the less disturbed of the two
    print(
        f"\n{platform.platform()}, {platform.processor() or platform.machine()}, "
        f"Python {platform.python_version()}\n"
    )
    print("| Target | Required | Measured | |\n|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if args.json is not None:
        doc = {
            "platform": platform.platform(),
            "machine": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "calibration": cal,
            "checks": results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {args.json}")
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    if load > 2.0:
        print(
            f"\nWarning: load average {load:.1f} while measuring; other apps were busy, so "
            "the numbers may be low. Close them and run again before trusting a failure."
        )
    if args.baseline is not None:
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        if base.get("platform") != platform.platform():
            print(f"\nNote: the baseline is from {base.get('platform')}; compare like with like.")
        speed = cal / float(base.get("calibration", cal))
        print(f"\nMachine speed vs the baseline's: {speed:.2f} (reference workload)")
        problems = compare(results, base["checks"], args.tolerance, speed)
        if problems:
            print("\nRegression gate: FAILED")
            for p in problems:
                print(f"  {p}")
            return 1
        print(f"\nRegression gate: passed (tolerance {args.tolerance:.0%})")
    elif any(not r["ok"] for r in results.values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
