"""Exact-cover engines for hoffman1993, each run by solve.py in its own child process.

One process per engine keeps OR-Tools and HiGHS apart (their shared libraries clash when imported together) and
lets the parent kill an engine that is still inside presolve or a root LP when the time is up. An engine writes
its best cover to --output (atomically) whenever it improves, so a kill only loses what it had not found yet.

Payload (JSON): m rows, cols (row lists, local indices), costs, optional base rows lo <= D x <= hi, warm start.
Result (JSON): {"objective", "selected", "status", "bound"}; selected are local column indices.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import threading
import time


class _Sink:
    """Writes the best solution so far to the output path, atomically."""

    def __init__(self, path):
        self.path = path
        self.best = None

    def offer(self, objective, selected):
        if self.best is not None and objective >= self.best[0] - 1e-9:
            return
        self.best = (objective, list(selected))
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as handle:
            json.dump({"objective": float(objective), "selected": self.best[1], "status": "feasible", "bound": None}, handle)
        os.replace(tmp, self.path)

    def finish(self, status, bound):
        if self.best is None:
            return
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as handle:
            json.dump(
                {"objective": float(self.best[0]), "selected": self.best[1], "status": str(status), "bound": bound}, handle
            )
        os.replace(tmp, self.path)


def _scale_base(base_rows, lo, hi, n):
    """Integer-scaled base rows and bounds (1000x); empty when there are no base constraints."""
    if not base_rows:
        return [], [], []
    scale = 1000
    rows = [[round(v * scale) for v in row] for row in base_rows]
    return rows, [math.ceil(v * scale - 1e-6) for v in lo], [math.floor(v * scale + 1e-6) for v in hi]


def run_cpsat(data, budget, sink, workers):
    from ortools.sat.python import cp_model

    m, cols, costs = data["m"], data["cols"], data["costs"]
    n = len(cols)
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x{j}") for j in range(n)]
    row_cols = [[] for _ in range(m)]
    for j, rows in enumerate(cols):
        for i in rows:
            row_cols[i].append(j)
    for i in range(m):
        model.add_exactly_one(x[j] for j in row_cols[i])
    d_rows, lo, hi = _scale_base(data.get("base_rows"), data.get("lo", []), data.get("hi", []), n)
    for row, low, high in zip(d_rows, lo, hi, strict=True):
        expr = sum(v * x[j] for j, v in enumerate(row) if v)
        model.add(expr >= low)
        model.add(expr <= high)
    model.minimize(sum(c * x[j] for j, c in enumerate(costs) if c))
    warm = data.get("warm")
    if warm:
        chosen = set(warm)
        for j in range(n):
            model.add_hint(x[j], 1 if j in chosen else 0)

    class _Callback(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            selected = [j for j in range(n) if self.value(x[j])]
            sink.offer(sum(costs[j] for j in selected), selected)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.2, budget)
    solver.parameters.num_workers = int(workers)
    solver.parameters.log_search_progress = False
    status = solver.solve(model, _Callback())
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sink.finish(solver.status_name(status), solver.best_objective_bound)
    return status in (cp_model.OPTIMAL, cp_model.INFEASIBLE)


def run_scip(data, budget, sink, workers):
    from ortools.linear_solver import pywraplp

    start = time.monotonic()
    m, cols, costs = data["m"], data["cols"], data["costs"]
    n = len(cols)
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return False
    x = [solver.BoolVar(f"x{j}") for j in range(n)]
    row_terms = [[] for _ in range(m)]
    for j, rows in enumerate(cols):
        for i in rows:
            row_cols = row_terms[i]
            row_cols.append(x[j])
    for terms in row_terms:
        solver.Add(solver.Sum(terms) == 1)
    if data.get("base_rows"):
        for row, low, high in zip(data["base_rows"], data["lo"], data["hi"], strict=True):
            expr = solver.Sum(v * x[j] for j, v in enumerate(row) if v)
            solver.Add(expr >= low)
            solver.Add(expr <= high)
    solver.Minimize(solver.Sum(c * x[j] for j, c in enumerate(costs) if c))
    warm = data.get("warm")
    if warm:
        chosen = set(warm)
        with contextlib.suppress(Exception):
            solver.SetHint(x, [1.0 if j in chosen else 0.0 for j in range(n)])
    budget = max(0.2, budget - (time.monotonic() - start))
    solver.SetTimeLimit(int(budget * 1000))

    # pywraplp has no solution callback, so SCIP streams nothing: interrupt it well before its own limit so the
    # process always gets to write the cover it found instead of being killed first. Stopping and extracting the
    # solution took about 0.4 s alone but over a second while sharing the two CPUs with another engine.
    def _watchdog():
        time.sleep(max(0.2, budget - min(2.5, max(0.8, budget / 10))))
        with contextlib.suppress(Exception):
            solver.InterruptSolve()

    threading.Thread(target=_watchdog, daemon=True).start()
    status = solver.Solve()
    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        selected = [j for j in range(n) if x[j].solution_value() > 0.5]
        sink.offer(sum(costs[j] for j in selected), selected)
    bound = None
    with contextlib.suppress(Exception):
        bound = solver.Objective().BestBound()
    sink.finish({pywraplp.Solver.OPTIMAL: "OPTIMAL", pywraplp.Solver.FEASIBLE: "FEASIBLE"}.get(status, str(status)), bound)
    return status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.INFEASIBLE)


def run_highs(data, budget, sink, workers):
    import highspy
    import numpy as np
    from scipy.sparse import coo_matrix

    m, cols, costs = data["m"], data["cols"], data["costs"]
    n = len(cols)
    rows, col_idx, vals = [], [], []
    for j, c in enumerate(cols):
        rows.extend(c)
        col_idx.extend([j] * len(c))
        vals.extend([1.0] * len(c))
    lo = [1.0] * m
    hi = [1.0] * m
    if data.get("base_rows"):
        for b, row in enumerate(data["base_rows"]):
            for j, v in enumerate(row):
                if v:
                    rows.append(m + b)
                    col_idx.append(j)
                    vals.append(float(v))
            lo.append(float(data["lo"][b]))
            hi.append(float(data["hi"][b]))
    matrix = coo_matrix((vals, (rows, col_idx)), shape=(len(lo), n)).tocsc()

    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = len(lo)
    lp.col_cost_ = np.asarray(costs, dtype=np.float64)
    lp.col_lower_ = np.zeros(n)
    lp.col_upper_ = np.ones(n)
    lp.row_lower_ = np.asarray(lo, dtype=np.float64)
    lp.row_upper_ = np.asarray(hi, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matrix.indptr.astype(np.int32)
    lp.a_matrix_.index_ = matrix.indices.astype(np.int32)
    lp.a_matrix_.value_ = matrix.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", int(workers))
    h.setOptionValue("time_limit", max(0.2, budget - min(2.0, max(0.5, budget / 10))))
    h.setOptionValue("mip_heuristic_effort", 0.3)
    h.passModel(lp)
    warm = data.get("warm")
    if warm:
        hs = highspy.HighsSolution()
        vec = [0.0] * n
        for j in warm:
            vec[j] = 1.0
        hs.col_value = vec
        h.setSolution(hs)
    h.run()
    info = h.getInfo()
    sol = h.getSolution()
    optimal = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    if info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible and len(sol.col_value) == n:
        selected = [j for j in range(n) if sol.col_value[j] > 0.5]
        sink.offer(sum(costs[j] for j in selected), selected)
    bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else None
    sink.finish(h.getModelStatus(), bound)
    return optimal


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("cpsat", "scip", "highs"), required=True)
    parser.add_argument("--payload", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--warm", default=None, help="JSON list of local column indices to start from.")
    args = parser.parse_args()
    start = time.monotonic()
    with open(args.payload) as handle:
        data = json.load(handle)
    if args.warm:
        with open(args.warm) as handle:
            data["warm"] = json.load(handle)
    budget = args.time_limit - (time.monotonic() - start)
    done = {"cpsat": run_cpsat, "scip": run_scip, "highs": run_highs}[args.engine](
        data, budget, _Sink(args.output), args.workers
    )
    # Exit code 3 tells the parent the engine finished on its own (optimal or infeasible).
    sys.exit(3 if done else 0)
