"""Self-contained, copy-pasteable engineering primitives for Stage 1 solvers.

WARNING: NEVER `import tools` from inside `algorithms/<slug>/solve.py`!
The Main-track sandbox mounts only `algorithms/<slug>/`. Copy the needed classes/functions
directly into your problem folder (e.g., `algorithms/<slug>/solve.py` or a local helper module).

Key sandbox reminders:
- HiGHS 1.15 locks global thread count on the first `run()` call in a process.
  Never call HiGHS in the parent before `fork()` if the child will also run HiGHS.
- Never import both `highspy` and `ortools` in the same Python process (`libhighs` ABI clash).
  Use `run_isolated_subprocess` to pair OR-Tools (CP-SAT / SCIP / PDLP) with HiGHS.
- `/tmp` is a 64 MB tmpfs inside the sandbox; keep atomic incumbent payloads small and clean them up.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any


class Budget:
    """Wall-clock time budget tracker with separate soft and hard safety margins."""

    def __init__(
        self,
        time_limit_s: float,
        *,
        hard_margin_s: float | None = None,
        large_problem_margin_s: float = 0.0,
        start_time: float | None = None,
    ) -> None:
        self.time_limit_s = float(time_limit_s)
        self.start_time = time.monotonic() if start_time is None else float(start_time)
        default_hard = min(3.5, max(1.0, 0.06 * self.time_limit_s))
        self.hard_margin_s = default_hard if hard_margin_s is None else float(hard_margin_s)
        self.large_problem_margin_s = float(large_problem_margin_s)
        self.hard_deadline = self.start_time + max(0.2, self.time_limit_s - self.hard_margin_s)
        self.soft_deadline = max(
            self.start_time + 0.1,
            self.hard_deadline - self.large_problem_margin_s,
        )

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    @property
    def remaining(self) -> float:
        return max(0.0, self.hard_deadline - time.monotonic())

    @property
    def soft_remaining(self) -> float:
        return max(0.0, self.soft_deadline - time.monotonic())

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self.hard_deadline


class AtomicSink:
    """Thread/process-safe atomic JSON incumbent writer (`<path>.tmp` + `os.replace`)."""

    def __init__(self, path: str | Path, *, minimize: bool = True, tol: float = 1e-9) -> None:
        self.path = Path(path)
        self.minimize = minimize
        self.tol = tol
        self.best_obj: float | None = None

    def _is_better(self, objective: float) -> bool:
        if self.best_obj is None:
            return True
        if self.minimize:
            return objective < self.best_obj - self.tol * max(1.0, abs(self.best_obj))
        return objective > self.best_obj + self.tol * max(1.0, abs(self.best_obj))

    def offer(self, objective: float, payload: Any) -> bool:
        """Atomically persist `payload` only if `objective` strictly improves on the best seen."""
        obj_f = float(objective)
        if not self._is_better(obj_f):
            return False
        self.best_obj = obj_f
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        data = {"objective": obj_f, "payload": payload}
        tmp_path.write_text(json.dumps(data))
        os.replace(tmp_path, self.path)
        return True

    def read_best(self) -> tuple[float, Any] | None:
        """Load the latest persisted incumbent, or return None if absent/unreadable."""
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text())
            return float(data["objective"]), data.get("payload")
        except (OSError, ValueError, KeyError, TypeError):
            return None


def _load_json_if_exists(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def run_killable_fork(
    target_fn: Callable[[Path], Any],
    kill_deadline: float,
    result_path: str | Path,
    *,
    poll_s: float = 0.05,
) -> tuple[bool, Any | None]:
    """Run `target_fn(result_path)` in a forked child killed strictly at `kill_deadline`.

    Useful when wrapping solvers like HiGHS that can block inside an uninterruptible root cut round.
    NEVER call HiGHS in the parent before `fork()` if the child will also invoke HiGHS.
    """
    out_path = Path(result_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()

    if pid == 0:
        try:
            target_fn(out_path)
            os._exit(0)
        except BaseException:
            os._exit(1)

    exited_cleanly = False
    while True:
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            exited_cleanly = os.waitstatus_to_exitcode(status) == 0
            break
        remaining = kill_deadline - time.monotonic()
        if remaining <= 0:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)
            break
        time.sleep(min(poll_s, remaining))

    return exited_cleanly, _load_json_if_exists(out_path)


def run_isolated_subprocess(
    cmd: list[str],
    kill_deadline: float,
    result_path: str | Path,
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    poll_s: float = 0.05,
) -> tuple[int | None, Any | None]:
    """Run an ABI-isolated engine (e.g., OR-Tools alongside a HiGHS parent) in a new process group."""
    out_path = Path(result_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    exit_code: int | None = None
    while True:
        rc = proc.poll()
        if rc is not None:
            exit_code = rc
            break
        remaining = kill_deadline - time.monotonic()
        if remaining <= 0:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired, ChildProcessError):
                proc.wait(timeout=2.0)
            break
        time.sleep(min(poll_s, remaining))

    return exit_code, _load_json_if_exists(out_path)


def parse_standard_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the FrontierOR sandbox CLI contract, ignoring any extra flags gracefully."""
    parser = argparse.ArgumentParser(description="FrontierOR solver entry point.")
    parser.add_argument("--problem", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=int, default=60)
    parser.add_argument("--threads", type=int, default=2)
    args, _ = parser.parse_known_args(argv)
    return args
