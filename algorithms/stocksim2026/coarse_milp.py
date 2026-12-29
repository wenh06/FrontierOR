"""Coarse-tree MILP for stocksim2026: the Sub #1 relaxed MILP on the top of the scenario tree only.

The whole-tree MILP is out of reach on big instances (v1_milp.py stops at 12,000 node-items), but the top
levels are what decide the plan. Solve the first `coarse_days` days only; nothing is planned below the coarse
tree: a regular order there cannot arrive inside it (so those are zero) and every node under a coarse leaf
repeats that leaf's express orders. The plan is repaired to feasibility and handed to the descent; on
benchmarks with 10,000-80,000 node-items the descent from it lands 1.4-2.3 % below where the evolved solver
plateaus.

usage: coarse_milp.py --problem stocksim2026 --instance I --output O --time-limit S --coarse-days K[K1:B1,K2:B2,...]
`--coarse-days` is one depth (the whole box) or a list depth:box solved one after the other, alone. Every
improving incumbent is expanded, repaired and written the moment HiGHS finds it, so a killed child has
already delivered.
"""

from __future__ import annotations

import numpy as np
import v1_milp as v1

MIN_COARSE_DAYS = 4


def coarse_instance(d: dict, coarse_days: int) -> dict:
    """The instance seen through the first `coarse_days` days (a shallow copy: arrays are sliced, not copied)."""
    if coarse_days >= int(d["days"]):
        return d
    edges = 2 * ((1 << coarse_days) - 1)  # two edges per node of the coarse tree, indexed from 0 like the original
    coarse = dict(d)
    coarse["days"] = coarse_days
    coarse["demand"] = d["demand"][:edges]
    coarse["regular_capacity"] = d["regular_capacity"][:coarse_days]
    coarse["express_capacity"] = d["express_capacity"][:coarse_days]
    return coarse


def expand(d: dict, regular, express, coarse_days: int):
    """Orders on the full tree: the top `coarse_days` levels as planned, everything below with the orders of
    the ancestor at the last coarse level."""
    if coarse_days >= int(d["days"]):
        return [list(r) for r in regular], [list(e) for e in express]
    B = (1 << int(d["days"])) - 1
    nodes = np.arange(B)
    depth = np.empty(B, dtype=np.int64)
    depth[0] = 0
    for b in range(1, B):
        depth[b] = depth[(b - 1) >> 1] + 1
    deep = depth >= coarse_days
    shift = depth[deep] - (coarse_days - 1)
    src = nodes.copy()
    # node b at depth k is item (b - 2^k + 1) of its level; the ancestor s levels up is item (that >> s)
    src[deep] = ((nodes[deep] - ((1 << depth[deep]) - 1)) >> shift) + ((1 << (coarse_days - 1)) - 1)
    return np.asarray(regular, dtype=np.int64)[src].tolist(), np.asarray(express, dtype=np.int64)[src].tolist()


def solve(instance: dict, time_limit_s: float, plan, threads: int = 1, progress=None):
    """The cheapest expanded, repaired and verified plan the coarse MILPs produce: `plan` is a list of
    (coarse_days, box seconds), solved one after the other; a box of None takes the whole time limit."""
    best = None

    def run(coarse_days: int, box: float) -> None:
        coarse_days = max(MIN_COARSE_DAYS, min(int(coarse_days), int(instance["days"])))
        coarse = coarse_instance(instance, coarse_days)

        def accept(regular, express) -> None:
            nonlocal best
            full_r, full_e = expand(instance, regular, express, coarse_days)
            full_r, full_e = v1._repair_cold_capacity(instance, full_r, full_e)
            cost = v1.evaluate_tree(instance, full_r, full_e)
            if cost is None or (best is not None and cost >= best["objective_value"]):
                return
            best = {"regular": full_r, "express": full_e, "objective_value": int(cost)}
            if progress is not None:
                progress(best)

        res = v1._solve_milp(coarse, max(0.5, float(box)), strict_fifo=False, threads=threads, on_incumbent=accept)
        if res is not None:
            accept(res[0], res[1])

    schedule = [(int(k), None if b is None else float(b)) for k, b in plan]
    used = sum(0.0 if b is None else b for _, b in schedule)
    for coarse_days, box in schedule:
        run(coarse_days, float(time_limit_s) - used if box is None else box)
    return best


if __name__ == "__main__":
    import argparse
    import json
    import os

    def _plain(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit", "--coarse-days"):
        parser.add_argument(name, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    plan = [
        (int(spec.split(":")[0]), None if ":" not in spec else float(spec.split(":")[1]))
        for spec in args.coarse_days.split(",")
    ]

    with open(args.instance) as file:
        instance = json.load(file)

    def _write(path, solution):
        tmp = path + ".tmp"
        with open(tmp, "w") as file:
            json.dump(solution, file, default=_plain, allow_nan=False)
        os.replace(tmp, path)

    _write(args.output, {"regular": [], "express": [], "objective_value": 0})
    solution = solve(instance, float(args.time_limit), plan, threads=args.threads, progress=lambda p: _write(args.output, p))
    if solution is not None:
        _write(args.output, solution)
