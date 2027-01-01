"""Unit and smoke tests for the Stage 1 benchmarking toolkit and solver skeleton."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from tools.bench import _delta_pct, _expand_cpulist, parse_sibling_lists
from tools.bench import main as bench_main
from tools.solver_skeleton import (
    AtomicSink,
    Budget,
    parse_standard_args,
    run_isolated_subprocess,
    run_killable_fork,
)


def test_budget_margins_and_properties() -> None:
    now = time.monotonic()
    b = Budget(60.0, hard_margin_s=3.0, large_problem_margin_s=5.0, start_time=now)
    assert abs((b.hard_deadline - now) - 57.0) < 1e-6
    assert abs((b.soft_deadline - now) - 52.0) < 1e-6
    assert b.remaining > 50.0
    assert b.soft_remaining > 45.0
    assert not b.expired

    expired = Budget(1.0, hard_margin_s=0.1, start_time=now - 5.0)
    assert expired.expired
    assert expired.remaining == 0.0


def test_atomic_sink_min_and_max(tmp_path: Path) -> None:
    min_path = tmp_path / "min.json"
    sink_min = AtomicSink(min_path, minimize=True)
    assert sink_min.read_best() is None
    assert sink_min.offer(100.0, {"x": 1})
    assert not sink_min.offer(120.0, {"x": 2})
    assert not sink_min.offer(100.0, {"x": 3})
    assert sink_min.offer(85.5, {"x": 4})
    assert sink_min.read_best() == (85.5, {"x": 4})
    assert not min_path.with_suffix(".json.tmp").exists()

    max_path = tmp_path / "max.json"
    sink_max = AtomicSink(max_path, minimize=False)
    assert sink_max.offer(10.0, {"y": 1})
    assert not sink_max.offer(9.0, {"y": 2})
    assert sink_max.offer(15.0, {"y": 3})
    assert sink_max.read_best() == (15.0, {"y": 3})


def test_run_killable_fork_normal_and_killed(tmp_path: Path) -> None:
    ok_path = tmp_path / "fork_ok.json"

    def _quick(out: Path) -> None:
        sink = AtomicSink(out, minimize=True)
        sink.offer(42.0, {"status": "done"})

    clean, data = run_killable_fork(_quick, time.monotonic() + 3.0, ok_path)
    assert clean is True
    assert data == {"objective": 42.0, "payload": {"status": "done"}}

    kill_path = tmp_path / "fork_kill.json"

    def _slow(out: Path) -> None:
        sink = AtomicSink(out, minimize=True)
        sink.offer(77.0, {"status": "partial"})
        time.sleep(10.0)
        sink.offer(1.0, {"status": "never"})

    start = time.monotonic()
    clean, data = run_killable_fork(_slow, start + 0.35, kill_path, poll_s=0.02)
    elapsed = time.monotonic() - start
    assert clean is False
    assert elapsed < 2.0
    assert data == {"objective": 77.0, "payload": {"status": "partial"}}


def test_run_isolated_subprocess_normal_and_killed(tmp_path: Path) -> None:
    ok_path = tmp_path / "sub_ok.json"
    script_ok = f"import json, pathlib; pathlib.Path({str(ok_path)!r}).write_text(json.dumps({{'ok': True}}))"
    code, data = run_isolated_subprocess([sys.executable, "-c", script_ok], time.monotonic() + 3.0, ok_path)
    assert code == 0
    assert data == {"ok": True}

    kill_path = tmp_path / "sub_kill.json"
    script_slow = (
        f"import json, pathlib, time; "
        f"pathlib.Path({str(kill_path)!r}).write_text(json.dumps({{'partial': 1}})); "
        f"time.sleep(10)"
    )
    start = time.monotonic()
    code, data = run_isolated_subprocess([sys.executable, "-c", script_slow], start + 0.35, kill_path, poll_s=0.02)
    elapsed = time.monotonic() - start
    assert code is None
    assert elapsed < 2.0
    assert data == {"partial": 1}


def test_cpulist_and_sibling_parsing() -> None:
    assert _expand_cpulist("0,6") == [0, 6]
    assert _expand_cpulist("0-2,4") == [0, 1, 2, 4]
    assert parse_sibling_lists(["0,6", "6,0", "1,7", "7,1", "2-3"]) == ["0,6", "1,7", "2,3"]


def test_delta_pct_direction() -> None:
    assert abs(_delta_pct(100.0, 90.0, "min") - 10.0) < 1e-9
    assert abs(_delta_pct(100.0, 110.0, "max") - 10.0) < 1e-9


def test_parse_standard_args() -> None:
    ns = parse_standard_args(
        ["--problem", "demo", "--instance", "i.json", "--output", "o.json", "--time-limit", "30", "--extra", "1"]
    )
    assert ns.problem == "demo"
    assert ns.instance == "i.json"
    assert ns.output == "o.json"
    assert ns.time_limit == 30
    assert ns.threads == 2


def test_bench_run_hoffman_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_out"
    rc = bench_main(
        [
            "run",
            "--slug",
            "hoffman1993",
            "--time-limit",
            "15",
            "--no-pin-cores",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert len(summary) == 1
    assert summary[0]["feasible"] is True
    assert summary[0]["objective"] == 16.0
