"""Solver for Set Partitioning Problem with Optional Base Constraints (SPB/SPP) — Hoffman & Padberg (1993).

Strategy:
1. Clip columns to [0, num_rows) x [0, num_cols) matching the official checker contract; when no base
   constraints exist, deduplicate identical columns keeping only the cheapest rotation per coverage set.
2. Primary engine: HiGHS MILP (2 threads) built via sparse CSC matrix for fast handling of large n.
3. Secondary fallback (when HiGHS has not proven optimality and n <= 25,000): invoke OR-Tools CP-SAT
   in an isolated subprocess (avoiding libhighs/libortools ABI collision) with HiGHS warm-start hint.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import highspy
import numpy as np
from scipy.sparse import csc_matrix

_CPSAT_WORKER = """
import json, math, sys
from ortools.sat.python import cp_model

data = json.loads(open(sys.argv[1]).read())
m = data["m"]
n = data["n"]
costs = data["costs"]
cols = data["cols"]
base_rows = data["base_rows"]
d1 = data["d1"]
d2 = data["d2"]
hint = set(data["hint"])
tlim = float(data["time_limit"])

model = cp_model.CpModel()
x = [model.new_bool_var(f"x_{j}") for j in range(n)]
r2c = [[] for _ in range(m)]
for j, cr in enumerate(cols):
    for i in cr:
        r2c[i].append(j)
for i in range(m):
    if not r2c[i]:
        print("[]")
        sys.exit(0)
    model.add_exactly_one(x[j] for j in r2c[i])

if base_rows is not None:
    scale = 10000
    for b, row in enumerate(base_rows):
        terms = [round(float(row[j]) * scale) * x[j] for j in range(min(n, len(row))) if float(row[j]) != 0.0]
        lo = math.ceil(float(d1[b]) * scale - 1e-6)
        hi = math.floor(float(d2[b]) * scale + 1e-6)
        expr = sum(terms)
        model.add(expr >= lo)
        model.add(expr <= hi)

cscale = 1 if all(abs(c - round(c)) < 1e-9 for c in costs) else 1000
model.minimize(sum(round(costs[j] * cscale) * x[j] for j in range(n)))
if hint:
    for j in range(n):
        model.add_hint(x[j], 1 if j in hint else 0)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = max(0.5, tlim)
solver.parameters.num_workers = 2
status = solver.solve(model)
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    print(json.dumps([j for j in range(n) if solver.value(x[j]) == 1]))
else:
    print("[]")
"""


def _verify_solution(
    selected: list[int],
    m: int,
    n: int,
    clipped_cols: list[list[int]],
    base_rows: list[list[float]] | None,
    d1: list[float] | None,
    d2: list[float] | None,
) -> bool:
    cov = [0] * m
    for j in selected:
        if j < 0 or j >= n:
            return False
        for i in clipped_cols[j]:
            cov[i] += 1
    if any(c != 1 for c in cov):
        return False
    if base_rows is not None and d1 is not None and d2 is not None:
        for b, row in enumerate(base_rows):
            val = sum(float(row[j]) for j in selected if j < len(row))
            if val < float(d1[b]) - 1e-6 or val > float(d2[b]) + 1e-6:
                return False
    return True


def _build_lp(
    m: int,
    active_cols: list[int],
    costs: list[float],
    clipped_cols: list[list[int]],
    base_rows: list[list[float]] | None,
    d1: list[float] | None,
    d2: list[float] | None,
) -> highspy.HighsLp:
    n_act = len(active_cols)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for pos, j in enumerate(active_cols):
        for i in clipped_cols[j]:
            rows.append(i)
            cols.append(pos)
            vals.append(1.0)

    row_lower = [1.0] * m
    row_upper = [1.0] * m
    num_rows = m

    if base_rows is not None and d1 is not None and d2 is not None:
        for b, d_row in enumerate(base_rows):
            r_idx = num_rows
            num_rows += 1
            row_lower.append(float(d1[b]))
            row_upper.append(float(d2[b]))
            for pos, j in enumerate(active_cols):
                if j < len(d_row):
                    v = float(d_row[j])
                    if v != 0.0:
                        rows.append(r_idx)
                        cols.append(pos)
                        vals.append(v)

    mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, n_act), dtype=np.float64)
    lp = highspy.HighsLp()
    lp.num_col_ = n_act
    lp.num_row_ = num_rows
    lp.col_cost_ = np.asarray([costs[j] for j in active_cols], dtype=np.float64)
    lp.col_lower_ = np.zeros(n_act, dtype=np.float64)
    lp.col_upper_ = np.ones(n_act, dtype=np.float64)
    lp.row_lower_ = np.asarray(row_lower, dtype=np.float64)
    lp.row_upper_ = np.asarray(row_upper, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n_act
    return lp


def _solve_highs(
    lp: highspy.HighsLp,
    active_cols: list[int],
    m: int,
    n: int,
    clipped_cols: list[list[int]],
    base_rows: list[list[float]] | None,
    d1: list[float] | None,
    d2: list[float] | None,
    time_budget: float,
    heur_effort: float = 0.1,
    seed: int = 0,
) -> tuple[list[int] | None, bool]:
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", max(0.5, time_budget))
    h.setOptionValue("mip_rel_gap", 1e-7)
    h.setOptionValue("mip_abs_gap", 1e-6)
    h.setOptionValue("mip_heuristic_effort", heur_effort)
    h.setOptionValue("random_seed", seed)
    h.passModel(lp)
    h.run()

    status = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != len(active_cols):
        return None, False

    selected = [active_cols[pos] for pos, v in enumerate(sol.col_value) if v > 0.5]
    if not _verify_solution(selected, m, n, clipped_cols, base_rows, d1, d2):
        return None, False
    return selected, status == highspy.HighsModelStatus.kOptimal


def _solve_cpsat_subprocess(
    m: int,
    n: int,
    active_cols: list[int],
    costs: list[float],
    clipped_cols: list[list[int]],
    base_rows: list[list[float]] | None,
    d1: list[float] | None,
    d2: list[float] | None,
    hint_selected: list[int] | None,
    time_budget: float,
) -> list[int] | None:
    if time_budget <= 1.0 or len(active_cols) > 25_000:
        return None
    pos_map = {j: pos for pos, j in enumerate(active_cols)}
    hint_pos = [pos_map[j] for j in (hint_selected or []) if j in pos_map]
    sub_base = [[row[j] if j < len(row) else 0.0 for j in active_cols] for row in base_rows] if base_rows is not None else None
    payload = {
        "m": m,
        "n": len(active_cols),
        "costs": [costs[j] for j in active_cols],
        "cols": [clipped_cols[j] for j in active_cols],
        "base_rows": sub_base,
        "d1": d1,
        "d2": d2,
        "hint": hint_pos,
        "time_limit": max(0.5, time_budget - 0.8),
    }
    try:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "spb.json"
            in_path.write_text(json.dumps(payload))
            proc = subprocess.run(
                [sys.executable, "-c", _CPSAT_WORKER, str(in_path)],
                capture_output=True,
                text=True,
                timeout=max(2.0, time_budget + 1.0),
            )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        chosen_pos = json.loads(proc.stdout.strip().splitlines()[-1])
        if not chosen_pos:
            return None
        selected = [active_cols[pos] for pos in chosen_pos]
        if _verify_solution(selected, m, n, clipped_cols, base_rows, d1, d2):
            return selected
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return None
    return None


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.0, float(time_limit_s) - 3.5)

    m = int(instance["dimensions"]["num_rows"])
    n = int(instance["dimensions"]["num_cols"])
    costs = [float(c) for c in instance["cost_vector"][:n]]
    if len(costs) < n:
        costs.extend([0.0] * (n - len(costs)))

    raw_columns = instance["constraint_matrix_A"]["columns"]
    clipped_cols: list[list[int]] = []
    for j in range(n):
        if j < len(raw_columns):
            seen = sorted({int(i) for i in raw_columns[j] if 0 <= int(i) < m})
            clipped_cols.append(seen)
        else:
            clipped_cols.append([])

    has_base = bool(instance.get("has_base_constraints", False))
    bc = instance.get("base_constraints")
    if has_base and bc is not None:
        num_base = int(bc["num_constraints"])
        base_rows = bc["D_matrix"]["rows"][:num_base]
        d1 = bc["lower_bounds_d1"][:num_base]
        d2 = bc["upper_bounds_d2"][:num_base]
    else:
        base_rows = d1 = d2 = None

    # Exact duplicate-column elimination when there are no base constraints
    if base_rows is None:
        best_col_for_sig: dict[tuple[int, ...], int] = {}
        for j in range(n):
            sig = tuple(clipped_cols[j])
            if not sig:
                continue
            prev = best_col_for_sig.get(sig)
            if prev is None or costs[j] < costs[prev]:
                best_col_for_sig[sig] = j
        active_cols = sorted(best_col_for_sig.values())
    else:
        active_cols = [j for j in range(n) if clipped_cols[j]]

    lp = _build_lp(m, active_cols, costs, clipped_cols, base_rows, d1, d2)

    pass1_budget = max(1.0, (deadline - time.monotonic()) * 0.65)
    best_selected, is_opt = _solve_highs(
        lp, active_cols, m, n, clipped_cols, base_rows, d1, d2, pass1_budget, heur_effort=0.1, seed=0
    )
    best_obj = sum(costs[j] for j in best_selected) if best_selected is not None else float("inf")

    rem = deadline - time.monotonic()
    if not is_opt and rem > 2.0:
        cp_sel = _solve_cpsat_subprocess(m, n, active_cols, costs, clipped_cols, base_rows, d1, d2, best_selected, rem)
        if cp_sel is not None:
            cp_obj = sum(costs[j] for j in cp_sel)
            if cp_obj < best_obj - 1e-9:
                best_selected = cp_sel
                best_obj = cp_obj

    rem = deadline - time.monotonic()
    if best_selected is None and rem > 1.0:
        alt_sel, _ = _solve_highs(lp, active_cols, m, n, clipped_cols, base_rows, d1, d2, rem, heur_effort=0.5, seed=42)
        if alt_sel is not None:
            best_selected = alt_sel

    if best_selected is None:
        best_selected = []

    selected_set = set(best_selected)
    if n <= 100_000:
        var_values = {str(j): (1.0 if j in selected_set else 0.0) for j in range(n)}
    else:
        var_values = {str(j): 1.0 for j in best_selected}

    return {
        "objective_value": float(sum(costs[j] for j in best_selected)),
        "selected_rotations": [int(j) for j in best_selected],
        "variable_values": var_values,
    }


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
