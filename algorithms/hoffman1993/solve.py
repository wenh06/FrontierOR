"""Solver for Set Partitioning with optional Base Constraints (hoffman1993).

The public instance is a planted exact partition plus random distractor columns with unrelated costs, so the
task is random exact cover rather than airline crew scheduling: when the partition is (nearly) unique,
singleton propagation finds it in milliseconds; once alternatives exist the LP bound is weak and finding any
cover at all becomes the hard part (Sub #1 and Sub #2 both returned only preprocessing leftovers on a private
large instance). Pipeline:
  1. Parse exactly like the checker: rows clipped to [0, num_rows), only the first num_cols columns.
  2. Drop identical columns (cheapest wins) and run singleton propagation to a fixpoint.
  3. Hand the residual to exact-cover engines in killable child processes (CP-SAT, SCIP, HiGHS), each
     streaming every improving cover; the parent keeps the cheapest cover it has verified itself.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINE_SCRIPT = "spp_engines.py"


def parse(instance: dict):
    """Checker-exact view of the instance: m, n, clipped row lists, costs and (possibly empty) base constraints."""
    dims = instance["dimensions"]
    m = int(dims["num_rows"])
    n = int(dims["num_cols"])
    raw_costs = instance["cost_vector"]
    costs = [float(raw_costs[j]) if j < len(raw_costs) else 0.0 for j in range(n)]
    raw_cols = instance["constraint_matrix_A"]["columns"]
    cols = []
    for j in range(n):
        arr = raw_cols[j] if j < len(raw_cols) else []
        cols.append(sorted({int(i) for i in arr if 0 <= int(i) < m}))

    base_rows: list[list[float]] = []
    lo: list[float] = []
    hi: list[float] = []
    bc = instance.get("base_constraints")
    if bool(instance.get("has_base_constraints")) and isinstance(bc, dict):
        raw_d = bc.get("D_matrix", {}).get("rows", [])
        raw_d1 = bc.get("lower_bounds_d1", [])
        raw_d2 = bc.get("upper_bounds_d2", [])
        for b in range(min(int(bc.get("num_constraints", 0) or 0), len(raw_d), len(raw_d1), len(raw_d2))):
            row = [float(v) for v in raw_d[b][:n]]
            row.extend([0.0] * (n - len(row)))
            base_rows.append(row)
            lo.append(float(raw_d1[b]))
            hi.append(float(raw_d2[b]))
    return m, n, cols, costs, base_rows, lo, hi


def reduce_instance(m, n, cols, costs, base_rows):
    """Forces what singleton rows force and kills every column that meets a forced one.

    Returns (forced, alive): `alive` lists the original columns whose rows are all still uncovered.
    Identical columns are merged (cheapest wins) only without base constraints, where a dearer twin may be
    the only way to respect a base bound.
    """
    alive = bytearray([1]) * n
    if not base_rows:
        seen: dict[tuple[int, ...], int] = {}
        for j in range(n):
            key = tuple(cols[j])
            if not key:
                alive[j] = 0
            elif key not in seen:
                seen[key] = j
            elif costs[seen[key]] <= costs[j]:
                alive[j] = 0
            else:
                alive[seen[key]] = 0
                seen[key] = j

    row_cols: list[list[int]] = [[] for _ in range(m)]
    for j in range(n):
        if alive[j]:
            for i in cols[j]:
                row_cols[i].append(j)
    deg = [len(rc) for rc in row_cols]
    covered = bytearray(m)
    forced: list[int] = []
    feasible = True
    queue = deque(i for i in range(m) if deg[i] <= 1)
    while queue:
        r = queue.popleft()
        if covered[r]:
            continue
        if deg[r] == 0:
            feasible = False
            break
        j = next(k for k in row_cols[r] if alive[k])
        alive[j] = 0
        forced.append(j)
        for s in cols[j]:
            covered[s] = 1
        for s in cols[j]:
            for k in row_cols[s]:
                if not alive[k]:
                    continue
                alive[k] = 0
                for u in cols[k]:
                    deg[u] -= 1
                    if deg[u] == 1:
                        queue.append(u)
                    elif deg[u] == 0 and not covered[u]:
                        feasible = False
    if any(not c for c in covered) and feasible:
        feasible = all(deg[i] > 0 for i in range(m) if not covered[i])
    residual = [i for i in range(m) if not covered[i]]
    return forced, [j for j in range(n) if alive[j]], residual, feasible


def verify(m, cols, base_rows, lo, hi, selected):
    """Exact cover and base bounds on the original data; the cost when valid, else None."""
    cover = bytearray(m)
    for j in selected:
        for i in cols[j]:
            cover[i] += 1
            if cover[i] > 1:
                return None
    if any(c != 1 for c in cover):
        return None
    for b, row in enumerate(base_rows):
        value = math.fsum(row[j] for j in selected)
        if value < lo[b] - 1e-5 or value > hi[b] + 1e-5:
            return None
    return True


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)


def run_engine(engine, workdir: Path, payload: Path, budget: float, workers: int, warm: Path | None):
    """Runs one engine for at most `budget` seconds. Returns (result dict or None, finished_by_itself)."""
    out_path = workdir / f"{engine}_out.json"
    helper = Path(__file__).resolve().parent / ENGINE_SCRIPT
    cmd = [
        sys.executable,
        str(helper),
        "--engine",
        engine,
        "--payload",
        str(payload),
        "--output",
        str(out_path),
        "--time-limit",
        f"{max(0.3, budget):.3f}",
        "--workers",
        str(workers),
    ]
    if warm is not None:
        cmd += ["--warm", str(warm)]
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
    except (OSError, ValueError):
        return None, False
    try:
        proc.wait(timeout=max(0.5, budget + 0.4))
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
    result = None
    if out_path.is_file():
        try:
            with out_path.open() as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            result = None
    return result, proc.returncode == 3


def _solution(selected, costs, n):
    clean = sorted({int(j) for j in selected if 0 <= int(j) < n})
    return {
        "objective_value": float(math.fsum(costs[j] for j in clean)),
        "selected_rotations": clean,
        "variable_values": {str(j): 1.0 for j in clean},
    }


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    limit = max(1.0, float(time_limit_s))
    # Every engine is a child the parent can kill, so the parent only needs the last two seconds to read a
    # result, verify it and write the solution.
    hard = t0 + max(0.8, min(limit - 3.0, 0.93 * limit))
    m, n, cols, costs, base_rows, lo, hi = parse(instance)
    if m == 0 or n == 0:
        return {"objective_value": 0.0, "selected_rotations": [], "variable_values": {}}

    forced, alive, residual, feasible = reduce_instance(m, n, cols, costs, base_rows)
    best = list(forced)
    if residual and feasible:
        workdir = Path(tempfile.mkdtemp(prefix="spp_"))
        try:
            index = {r: t for t, r in enumerate(residual)}
            payload = {
                "m": len(residual),
                "cols": [[index[i] for i in cols[j]] for j in alive],
                "costs": [costs[j] for j in alive],
                "base_rows": [],
                "lo": [],
                "hi": [],
            }
            if base_rows:
                used = [math.fsum(base_rows[b][j] for j in forced) for b in range(len(base_rows))]
                payload["base_rows"] = [[base_rows[b][j] for j in alive] for b in range(len(base_rows))]
                payload["lo"] = [lo[b] - used[b] for b in range(len(base_rows))]
                payload["hi"] = [hi[b] - used[b] for b in range(len(base_rows))]
            payload_path = workdir / "payload.json"
            payload_path.write_text(json.dumps(payload))

            best_local = None
            best_obj = None

            def collect(result):
                nonlocal best_local, best_obj
                if not isinstance(result, dict) or not isinstance(result.get("selected"), list):
                    return None
                chosen = list(forced) + [alive[k] for k in result["selected"] if 0 <= k < len(alive)]
                if verify(m, cols, base_rows, lo, hi, chosen) is None:
                    return None
                value = math.fsum(costs[j] for j in chosen)
                if best_obj is None or value < best_obj:
                    best_local, best_obj = result["selected"], value
                return result.get("status")

            # SCIP first: on dense planted instances it was the only engine that found any cover within a
            # minute (CP-SAT and HiGHS found none). On a modest residual it runs to its own end (optimal or
            # infeasible); on a big one it gets most of the time and CP-SAT, then a warm-started HiGHS, take
            # what is left, since no single engine covers every instance shape.
            if len(alive) <= 30_000:
                plan = [[("scip", 1, None)]]
            else:
                plan = [[("scip", 1, 0.6)], [("cpsat", 2, 0.5)], [("highs", 2, None)]]
            for stage in plan:
                remaining = hard - time.monotonic() - 0.5
                if remaining < 1.0:
                    break
                jobs = []
                for engine, workers, share in stage:
                    budget = remaining if share is None else max(1.0, remaining * share)
                    warm = None
                    if best_local is not None and stage is not plan[0]:
                        warm = workdir / f"warm_{engine}.json"
                        warm.write_text(json.dumps(best_local))
                    jobs.append((engine, budget, workers, warm))
                if len(jobs) == 1:
                    outcomes = [run_engine(jobs[0][0], workdir, payload_path, *jobs[0][1:])]
                else:
                    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                        outcomes = list(pool.map(lambda job: run_engine(job[0], workdir, payload_path, *job[1:]), jobs))
                settled = False
                for result, _ in outcomes:
                    status = collect(result)
                    settled = settled or status in ("OPTIMAL", "INFEASIBLE")
                if settled:
                    break
            if best_local is not None:
                best = list(forced) + [alive[k] for k in best_local]
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return _solution(best, costs, n)


if __name__ == "__main__":
    import argparse

    def _plain(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    with open(args.instance) as file:
        instance = json.load(file)
    solution = solve(instance, int(args.time_limit))
    with open(args.output, "w") as file:
        json.dump(solution, file, default=_plain, allow_nan=False)
