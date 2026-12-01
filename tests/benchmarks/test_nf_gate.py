"""MO-02: the performance regression gate's comparison (benchmarks/nf_bench.py)."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "nf_bench", Path(__file__).resolve().parents[2] / "benchmarks" / "nf_bench.py"
)
nf_bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nf_bench)


def check(value, higher=True, ok=True):
    return {"value": value, "higher_is_better": higher, "ok": ok, "text": f"{value}"}


BASE = {"NF-03": check(12.0), "NF-05": check(1.0, higher=False), "NF-07": check(800, False)}


def test_unchanged_passes_and_a_30_percent_slowdown_fails_naming_nf03():
    assert nf_bench.compare(BASE, BASE, 0.15) == []
    slow = {**BASE, "NF-03": check(12.0 * 0.7)}
    (problem,) = nf_bench.compare(slow, BASE, 0.15)
    assert problem.startswith("NF-03:") and "-30 %" in problem


def test_lower_is_better_checks_fail_when_they_grow():
    (problem,) = nf_bench.compare({"NF-07": check(1000, False)}, BASE, 0.15)
    assert problem.startswith("NF-07:")
    assert nf_bench.compare({"NF-07": check(900, False)}, BASE, 0.15) == []


def test_a_missed_target_fails_even_without_a_baseline_entry():
    (problem,) = nf_bench.compare({"NF-02": check(15.0, ok=False)}, BASE, 0.15)
    assert "target missed" in problem


@pytest.mark.parametrize("speed", [0.7, 1.0, 1.3])
def test_machine_speed_scales_speed_checks_only(speed):
    # A machine running at `speed` of the baseline's: RTF and start time follow it...
    same = {"NF-03": check(12.0 * speed), "NF-05": check(1.0 / speed, False)}
    assert nf_bench.compare(same, BASE, 0.15, speed) == []
    # ...a real 30 % regression on top still fails...
    worse = {"NF-03": check(12.0 * speed * 0.7)}
    assert len(nf_bench.compare(worse, BASE, 0.15, speed)) == 1
    # ...and memory is not scaled by speed.
    assert nf_bench.compare({"NF-07": check(800, False)}, BASE, 0.15, speed) == []
