"""Solver for Set Partitioning with Base Constraints (SPB/SPP) — Hoffman & Padberg (1993).

Strategy:
1. Checker-exact 0-based parsing (`0 <= i < num_rows`, first `num_cols` columns) with exact
   duplicate-column elimination (both with and without base constraints).
2. Hoffman & Padberg (1993) exact preprocessing: iterative singleton-row forcing, base
   upper-bound column pruning, identical-row deduplication, and subset-row (row domination)
   elimination.
3. Root LP relaxation in HiGHS:
   - Instant exit if LP solution is integral (common on airline crew scheduling).
   - LP-guided restricted column-pool MIP (LP support + per-row lowest reduced-cost columns +
     global lowest reduced-cost pool) to rapidly grab a near-optimal feasible incumbent even when
     n reaches 100,000–1,000,000 columns.
   - Exact reduced-cost fixing (`lb_lp + rc_j >= ub - gap`) to permanently eliminate dominated
     columns before launching the full warm-started HiGHS MIP.
4. Escalating rescue ladder if the initial restricted pool finds no incumbent: LP-guided
   non-conflicting diving, widened column pool, full-model high-heuristic-effort HiGHS MIP,
   isolated CP-SAT subprocess (when n_surv <= 20,000, avoiding libhighs/libortools ABI collision),
   and randomized MRV exact-cover fallback.
5. Compact sparse `variable_values` emission (`{str(j): 1.0}` for selected columns) and exact
   recomputed `objective_value`.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import highspy
import numpy as np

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

if base_rows:
    scale = 10000
    for b, row in enumerate(base_rows):
        terms = [round(float(row[j]) * scale) * x[j] for j in range(n) if float(row[j]) != 0.0]
        lo = math.ceil(float(d1[b]) * scale - 1e-5)
        hi = math.floor(float(d2[b]) * scale + 1e-5)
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


def _verify_full(
    selected: list[int],
    m: int,
    n0: int,
    cols: list[list[int]],
    d_rows: list[list[float]],
    d1: list[float],
    d2: list[float],
) -> bool:
    if not selected or len(selected) != len(set(selected)):
        return False
    cov = [0] * m
    for j in selected:
        if j < 0 or j >= n0:
            return False
        for r in cols[j]:
            cov[r] += 1
    if any(c != 1 for c in cov):
        return False
    for b, row in enumerate(d_rows):
        val = math.fsum(float(row[j]) for j in selected if j < len(row))
        if val < d1[b] - 1e-5 or val > d2[b] + 1e-5:
            return False
    return True


def _build_highs_lp(
    m2: int,
    sub_local: list[int],
    col_rows: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    *,
    integer: bool,
) -> highspy.HighsLp:
    ns = len(sub_local)
    num_b = len(d_active)
    nnz = sum(len(col_rows[k]) for k in sub_local)
    if num_b > 0:
        for b in range(num_b):
            row_b = d_active[b]
            for k in sub_local:
                if row_b[k] != 0.0:
                    nnz += 1

    starts = np.empty(ns + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    values = np.empty(nnz, dtype=np.float64)
    pos = 0
    for idx_s, k in enumerate(sub_local):
        starts[idx_s] = pos
        for r in col_rows[k]:
            indices[pos] = r
            values[pos] = 1.0
            pos += 1
        for b in range(num_b):
            v = d_active[b][k]
            if v != 0.0:
                indices[pos] = m2 + b
                values[pos] = v
                pos += 1
    starts[ns] = pos

    n_rows = m2 + num_b
    row_lo = np.ones(n_rows, dtype=np.float64)
    row_hi = np.ones(n_rows, dtype=np.float64)
    for b in range(num_b):
        row_lo[m2 + b] = l_eff[b]
        row_hi[m2 + b] = u_res[b]

    lp = highspy.HighsLp()
    lp.num_col_ = ns
    lp.num_row_ = n_rows
    lp.col_cost_ = np.asarray([col_cost[k] for k in sub_local], dtype=np.float64)
    lp.col_lower_ = np.zeros(ns, dtype=np.float64)
    lp.col_upper_ = np.ones(ns, dtype=np.float64)
    lp.row_lower_ = row_lo
    lp.row_upper_ = row_hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = starts
    lp.a_matrix_.index_ = indices
    lp.a_matrix_.value_ = values
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * ns
    return lp


def _solve_mip_subset(
    m2: int,
    sub_local: list[int],
    col_rows: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    *,
    time_limit: float,
    all_int_costs: bool,
    warm_local: list[int] | None = None,
    heur_effort: float = 0.2,
    seed: int = 0,
) -> tuple[list[int] | None, bool, float | None]:
    if not sub_local or time_limit <= 0.08:
        return None, False, None
    lp = _build_highs_lp(m2, sub_local, col_rows, col_cost, d_active, l_eff, u_res, integer=True)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("presolve", "on")
    h.setOptionValue("time_limit", max(0.05, float(time_limit)))
    h.setOptionValue("mip_heuristic_effort", float(heur_effort))
    h.setOptionValue("random_seed", int(seed))
    if all_int_costs:
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 0.999999)
    else:
        h.setOptionValue("mip_rel_gap", 1e-6)
        h.setOptionValue("mip_abs_gap", 1e-6)
    h.passModel(lp)

    if warm_local:
        pos_map = {k: pos for pos, k in enumerate(sub_local)}
        if all(k in pos_map for k in warm_local):
            vec = [0.0] * len(sub_local)
            for k in warm_local:
                vec[pos_map[k]] = 1.0
            try:
                hs = highspy.HighsSolution()
                hs.col_value = vec
                h.setSolution(hs)
            except Exception:
                pass

    h.run()
    status = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != len(sub_local):
        return None, status == highspy.HighsModelStatus.kInfeasible, None
    sel_local = [sub_local[i] for i, v in enumerate(sol.col_value) if float(v) > 0.5]
    dual_bound = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else None
    return sel_local, status == highspy.HighsModelStatus.kOptimal, dual_bound


def _solve_lp_relaxation(
    m2: int,
    n2: int,
    col_rows: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    *,
    time_limit: float,
) -> tuple[bool, float, np.ndarray | None, np.ndarray | None]:
    if n2 == 0 or time_limit <= 0.15:
        return False, -1e30, None, None
    sub_all = list(range(n2))
    lp = _build_highs_lp(m2, sub_all, col_rows, col_cost, d_active, l_eff, u_res, integer=False)
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("presolve", "on")
    h.setOptionValue("time_limit", max(0.1, float(time_limit)))
    h.passModel(lp)
    h.run()
    status = h.getModelStatus()
    sol = h.getSolution()
    if status == highspy.HighsModelStatus.kOptimal and len(sol.col_value) == n2 and len(sol.col_dual) == n2:
        return (
            True,
            float(h.getObjectiveValue()),
            np.asarray(sol.col_value, dtype=np.float64),
            np.asarray(sol.col_dual, dtype=np.float64),
        )
    return False, -1e30, None, None


def _solve_cpsat_subprocess(
    m2: int,
    sub_local: list[int],
    col_rows: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    warm_local: list[int] | None,
    time_budget: float,
) -> list[int] | None:
    if time_budget <= 1.2 or len(sub_local) > 20_000 or not sub_local:
        return None
    pos_map = {k: i for i, k in enumerate(sub_local)}
    hint_pos = [pos_map[k] for k in (warm_local or []) if k in pos_map]
    payload = {
        "m": m2,
        "n": len(sub_local),
        "costs": [col_cost[k] for k in sub_local],
        "cols": [col_rows[k] for k in sub_local],
        "base_rows": [[row[k] for k in sub_local] for row in d_active],
        "d1": l_eff,
        "d2": u_res,
        "hint": hint_pos,
        "time_limit": max(0.5, time_budget - 0.8),
    }
    try:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "spb.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", _CPSAT_WORKER, str(in_path)],
                capture_output=True,
                text=True,
                timeout=max(2.0, time_budget + 1.0),
            )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        chosen = json.loads(proc.stdout.strip().splitlines()[-1])
        if not chosen:
            return None
        return [sub_local[pos] for pos in chosen]
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return None


def _run_mrv_fallback(
    m2: int,
    n2: int,
    col_rows: list[list[int]],
    row_cols: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    deadline: float,
) -> list[int] | None:
    num_b = len(d_active)
    rng = random.Random(42)
    for attempt in range(40):
        if time.monotonic() >= deadline:
            break
        slice_end = min(deadline, time.monotonic() + 0.35)
        blocked = [0] * n2
        row_avail = [len(row_cols[r]) for r in range(m2)]
        uncovered = list(range(m2))
        row_pos = list(range(m2))
        selected: list[int] = []
        base_sums = [0.0] * num_b
        nodes = 0
        abort = False

        def _cover(c: int) -> None:
            for r in col_rows[c]:
                idx = row_pos[r]
                last = uncovered[-1]
                uncovered[idx] = last
                row_pos[last] = idx
                uncovered.pop()
                row_pos[r] = -1
            for r in col_rows[c]:
                for k in row_cols[r]:
                    if blocked[k] == 0:
                        for s in col_rows[k]:
                            row_avail[s] -= 1
                    blocked[k] += 1

        def _uncover(c: int) -> None:
            for r in col_rows[c]:
                row_pos[r] = len(uncovered)
                uncovered.append(r)
            for r in col_rows[c]:
                for k in row_cols[r]:
                    blocked[k] -= 1
                    if blocked[k] == 0:
                        for s in col_rows[k]:
                            row_avail[s] += 1

        def _dfs() -> bool:
            nonlocal nodes, abort
            nodes += 1
            if nodes > 12000 or ((nodes & 31) == 0 and time.monotonic() > slice_end):
                abort = True
                return False
            if not uncovered:
                return all(base_sums[b] >= l_eff[b] - 1e-6 for b in range(num_b))
            best_r = uncovered[0]
            best_deg = row_avail[best_r]
            for r in uncovered[1:]:
                deg = row_avail[r]
                if deg < best_deg:
                    best_deg = deg
                    best_r = r
                    if deg == 0:
                        return False
            if best_deg == 0:
                return False
            cands = []
            for c in row_cols[best_r]:
                if blocked[c] != 0:
                    continue
                if num_b > 0 and any(base_sums[b] + d_active[b][c] > u_res[b] + 1e-6 for b in range(num_b)):
                    continue
                key = (col_cost[c] / max(1, len(col_rows[c]))) * (0.8 + 0.4 * rng.random())
                cands.append((key, c))
            cands.sort()
            for _, c in cands:
                selected.append(c)
                for b in range(num_b):
                    base_sums[b] += d_active[b][c]
                _cover(c)
                if _dfs():
                    return True
                _uncover(c)
                for b in range(num_b):
                    base_sums[b] -= d_active[b][c]
                selected.pop()
                if abort:
                    return False
            return False

        try:
            if _dfs():
                return list(selected)
        except RecursionError:
            continue
    return None


def _lns_polish_spb(
    initial_sel: list[int],
    m2: int,
    col_rows: list[list[int]],
    row_cols: list[list[int]],
    col_cost: list[float],
    d_active: list[list[float]],
    l_eff: list[float],
    u_res: list[float],
    end_time: float,
) -> list[int]:
    """Fast randomized k-rotation destroy-and-repair LNS polish for Set Partitioning."""
    inc_set = set(initial_sel)
    num_b = len(d_active)
    rng = random.Random(0xBADC0DE)
    base_tot = [math.fsum(d_active[b][k] for k in inc_set) for b in range(num_b)]
    row_owner = [-1] * m2
    for c in inc_set:
        for r in col_rows[c]:
            row_owner[r] = c

    last_improve = time.monotonic()
    iters = 0
    while time.monotonic() < end_time:
        iters += 1
        sel_cover = [c for c in inc_set if col_rows[c]]
        if not sel_cover:
            break
        maxk = min(5, len(sel_cover))
        rv = rng.random()
        k = 1 if maxk <= 1 or rv < 0.25 else (2 if rv < 0.65 else (3 if rv < 0.90 else rng.randint(1, maxk)))
        k = min(k, maxk)

        seed_c = rng.choice(sel_cover)
        destroyed = [seed_c]
        dset = {seed_c}
        freed_set = set(col_rows[seed_c])
        too_big = False
        while len(destroyed) < k:
            neigh: set[int] = set()
            sc = 0
            for rr in freed_set:
                for c in row_cols[rr]:
                    sc += 1
                    if sc > 1200:
                        break
                    if not col_rows[c]:
                        continue
                    own = row_owner[col_rows[c][rng.randrange(len(col_rows[c]))]]
                    if own >= 0 and own not in dset:
                        neigh.add(own)
                if sc > 1200:
                    break
            if neigh:
                nc = rng.choice(tuple(neigh))
            else:
                rem_cov = [c for c in sel_cover if c not in dset]
                if not rem_cov:
                    break
                nc = rng.choice(rem_cov)
            destroyed.append(nc)
            dset.add(nc)
            freed_set.update(col_rows[nc])
            if len(freed_set) > 256:
                too_big = True
                break
        if too_big or not freed_set:
            continue

        removed_cost = math.fsum(col_cost[c] for c in destroyed)
        budget = removed_cost - max(1e-7, 1e-9 * abs(removed_cost))
        if budget <= 1e-9:
            continue

        base_fixed = [base_tot[b] - math.fsum(d_active[b][c] for c in destroyed) for b in range(num_b)]
        u_rem = [u_res[b] - base_fixed[b] for b in range(num_b)]
        l_rem = [max(0.0, l_eff[b] - base_fixed[b]) for b in range(num_b)]
        if any(u_rem[b] < -1e-6 for b in range(num_b)):
            continue

        freed_list = list(freed_set)
        f_len = len(freed_list)
        r_idx = {r: i for i, r in enumerate(freed_list)}
        cand_set: set[int] = set()
        scanned = 0
        for r in freed_list:
            for c in row_cols[r]:
                scanned += 1
                if scanned > 30000:
                    break
                if c not in cand_set and all(rr in freed_set for rr in col_rows[c]):
                    cand_set.add(c)
            if scanned > 30000:
                break

        cands: list[tuple[int, float, int, list[tuple[int, float]]]] = []
        for c in cand_set:
            if len(cands) >= 4000:
                break
            cost_c = col_cost[c]
            if cost_c >= budget - 1e-9:
                continue
            mask = 0
            for rr in col_rows[c]:
                mask |= 1 << r_idx[rr]
            if mask == 0:
                continue
            ents: list[tuple[int, float]] = []
            bad = False
            for b in range(num_b):
                v = d_active[b][c]
                if v != 0.0:
                    if v > u_rem[b] + 1e-6:
                        bad = True
                        break
                    ents.append((b, v))
            if not bad:
                cands.append((mask, cost_c, c, ents))
        if not cands:
            continue

        row_lists: list[list[int]] = [[] for _ in range(f_len)]
        for ci, item in enumerate(cands):
            mm = item[0]
            while mm:
                lsb = mm & -mm
                row_lists[lsb.bit_length() - 1].append(ci)
                mm ^= lsb

        full_mask = (1 << f_len) - 1
        cur_b = [0.0] * num_b
        chosen: list[int] = []
        sub_end = min(end_time, time.monotonic() + 0.12)
        nodes = [0]
        aborted = [False]

        def _dfs_rep(cov_mask: int, cost_so_far: float) -> bool:
            if cov_mask == full_mask:
                return cost_so_far < budget - 1e-9 and all(cur_b[b] >= l_rem[b] - 1e-6 for b in range(num_b))
            nodes[0] += 1
            if nodes[0] > 2500 or ((nodes[0] & 31) == 0 and time.monotonic() > sub_end):
                aborted[0] = True
                return False
            rem_m = full_mask ^ cov_mask
            best_comp: list[int] | None = None
            best_len = 10**9
            tmp = rem_m
            while tmp:
                bit = tmp & -tmp
                rpos = bit.bit_length() - 1
                comp = []
                for ci in row_lists[rpos]:
                    mm, cc, _cid, ents = cands[ci]
                    if (mm & cov_mask) or cost_so_far + cc >= budget - 1e-9:
                        continue
                    if num_b > 0 and any(cur_b[b] + v > u_rem[b] + 1e-6 for b, v in ents):
                        continue
                    comp.append(ci)
                if not comp:
                    return False
                if len(comp) < best_len:
                    best_len = len(comp)
                    best_comp = comp
                    if best_len == 1:
                        break
                tmp ^= bit
            if best_comp is None:
                return False
            best_comp.sort(key=lambda ci: cands[ci][1])
            for ci in best_comp:
                mm, cc, cid, ents = cands[ci]
                chosen.append(cid)
                for b, v in ents:
                    cur_b[b] += v
                if _dfs_rep(cov_mask | mm, cost_so_far + cc):
                    return True
                for b, v in ents:
                    cur_b[b] -= v
                chosen.pop()
                if aborted[0]:
                    return False
            return False

        if _dfs_rep(0, 0.0):
            inc_set = (inc_set - dset) | set(chosen)
            for b in range(num_b):
                base_tot[b] = math.fsum(d_active[b][k] for k in inc_set)
            for rr in freed_set:
                row_owner[rr] = -1
            for c in chosen:
                for rr in col_rows[c]:
                    row_owner[rr] = c
            last_improve = time.monotonic()

        if iters > 50 and time.monotonic() - last_improve > 3.0:
            break
    return list(inc_set)


def _preprocess_spb(
    m: int,
    n0: int,
    cols: list[list[int]],
    costs: list[float],
    d_rows: list[list[float]],
    d1: list[float],
    d2: list[float],
    pre_deadline: float,
) -> tuple[list[int], list[int], list[list[int]], list[float], list[list[float]], list[float], list[float], int]:
    """Exact Hoffman-Padberg preprocessing: duplicates, singletons, base bounds, row domination."""
    num_b = len(d_rows)

    # 1. Exact duplicate-column elimination (preserving base-constraint coefficients when B > 0).
    groups: dict[tuple, int] = {}
    keep = [False] * n0
    forced: list[int] = []
    for j in range(n0):
        cr = cols[j]
        if not cr:
            if num_b == 0:
                if costs[j] < -1e-12:
                    forced.append(j)
                continue
            # Keep empty-row columns if they contribute to base constraints.
            if any(abs(d_rows[b][j]) > 1e-12 for b in range(num_b)):
                keep[j] = True
            continue
        if num_b > 0:
            dkey = tuple(round(float(d_rows[b][j]), 8) for b in range(num_b))
            key: tuple = (tuple(cr), dkey)
        else:
            key = tuple(cr)
        prev = groups.get(key)
        if prev is None:
            groups[key] = j
            keep[j] = True
        elif costs[j] < costs[prev] - 1e-12:
            keep[prev] = False
            groups[key] = j
            keep[j] = True
    groups.clear()

    active = keep
    row_cols_orig: list[list[int]] = [[] for _ in range(m)]
    for j in range(n0):
        if active[j]:
            for r in cols[j]:
                row_cols_orig[r].append(j)

    covered = [False] * m
    row_cnt = [len(row_cols_orig[r]) for r in range(m)]
    queue: deque[int] = deque(r for r in range(m) if row_cnt[r] == 1)

    def _deactivate(k: int) -> None:
        if not active[k]:
            return
        active[k] = False
        for r in cols[k]:
            if not covered[r]:
                row_cnt[r] -= 1
                if row_cnt[r] == 1:
                    queue.append(r)

    def _force(j: int) -> None:
        if not active[j]:
            return
        active[j] = False
        forced.append(j)
        for r in cols[j]:
            covered[r] = True
        for r in cols[j]:
            for k in row_cols_orig[r]:
                if k != j and active[k]:
                    _deactivate(k)

    def _drain_singletons() -> None:
        while queue:
            r = queue.popleft()
            if covered[r] or row_cnt[r] != 1:
                continue
            for k in row_cols_orig[r]:
                if active[k]:
                    _force(k)
                    break

    # 2. Iterative singleton forcing + base upper-bound pruning.
    for _wave in range(30 if num_b > 0 else 1):
        _drain_singletons()
        if num_b == 0:
            break
        u_now = [d2[b] - math.fsum(float(d_rows[b][j]) for j in forced) for b in range(num_b)]
        changed = False
        for k in range(n0):
            if not active[k]:
                continue
            if any(float(d_rows[b][k]) > u_now[b] + 1e-7 for b in range(num_b)):
                _deactivate(k)
                changed = True
        if not changed:
            break

    # 3. Exact subset-row (row domination) elimination: if cols(r1) subset cols(r2),
    # any column in cols(r2) \ cols(r1) must be 0.
    uncov_rows = [r for r in range(m) if not covered[r]]
    if 1 < len(uncov_rows) <= 2500 and time.monotonic() < pre_deadline:
        # Build active column sets per uncovered row via compact Python int bitmasks.
        act_list = [j for j in range(n0) if active[j]]
        pos_of = {j: idx for idx, j in enumerate(act_list)}
        row_sets: dict[int, set[int]] = {}
        row_masks: dict[int, int] = {}
        col_to_rows: dict[int, list[int]] = {}
        for r in uncov_rows:
            s: set[int] = set()
            mask = 0
            for j in row_cols_orig[r]:
                if active[j]:
                    s.add(j)
                    mask |= 1 << pos_of[j]
            if s:
                row_sets[r] = s
                row_masks[r] = mask
                # Attach row r to its rarest column or first column to index candidate supersets.
                for j in s:
                    col_to_rows.setdefault(j, []).append(r)

        # Check rows in increasing degree order for supersets sharing their first column.
        sorted_r = sorted(row_sets.keys(), key=lambda r: len(row_sets[r]))
        for r1 in sorted_r:
            if time.monotonic() >= pre_deadline:
                break
            if covered[r1]:
                continue
            s1 = [j for j in row_sets[r1] if active[j]]
            if not s1:
                continue
            # A superset r2 must contain EVERY column in s1, so inspect rows containing the rarest j in s1.
            anchor = min(s1, key=lambda j: len(col_to_rows.get(j, ())))
            m1 = 0
            for j in s1:
                m1 |= 1 << pos_of[j]
            s1_set = set(s1)
            for r2 in col_to_rows.get(anchor, ()):
                if r2 == r1 or covered[r2]:
                    continue
                if len(row_sets[r2]) < len(s1_set):
                    continue
                if (row_masks[r2] & m1) == m1:
                    # Every column in s1 is in r2 => deactivate columns in r2 \ s1!
                    to_drop = [j for j in row_sets[r2] if active[j] and j not in s1_set]
                    if to_drop:
                        for j in to_drop:
                            _deactivate(j)
                        row_sets[r2] = set(s1_set)
                        row_masks[r2] = m1
        _drain_singletons()

    # Re-index remaining uncovered rows (and drop exact duplicate rows).
    final_rows_seen: dict[tuple[int, ...], int] = {}
    kept_orig_rows: list[int] = []
    for r in range(m):
        if covered[r]:
            continue
        act_r = tuple(j for j in row_cols_orig[r] if active[j])
        if act_r not in final_rows_seen:
            final_rows_seen[act_r] = len(kept_orig_rows)
            kept_orig_rows.append(r)

    m2 = len(kept_orig_rows)
    row_map = [-1] * m
    for new_r, orig_r in enumerate(kept_orig_rows):
        row_map[orig_r] = new_r

    active_cols: list[int] = []
    col_rows: list[list[int]] = []
    for j in range(n0):
        if not active[j]:
            continue
        mapped = [row_map[r] for r in cols[j] if row_map[r] >= 0]
        if mapped or num_b > 0:
            active_cols.append(j)
            col_rows.append(mapped)

    col_cost = [costs[j] for j in active_cols]
    d_active = [[float(d_rows[b][j]) for j in active_cols] for b in range(num_b)]
    forced_d = [math.fsum(float(d_rows[b][j]) for j in forced) for b in range(num_b)]
    l_eff = [max(0.0, d1[b] - forced_d[b]) for b in range(num_b)]
    u_res = [max(0.0, d2[b] - forced_d[b]) for b in range(num_b)]
    return forced, active_cols, col_rows, col_cost, d_active, l_eff, u_res, m2


def _build_solution_dict(selected: list[int], costs: list[float], n0: int) -> dict:
    clean = sorted({int(j) for j in selected if 0 <= int(j) < n0})
    obj = float(math.fsum(costs[j] for j in clean))
    return {
        "objective_value": obj,
        "selected_rotations": clean,
        "variable_values": {str(j): 1.0 for j in clean},
    }


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    tl = max(1.0, float(time_limit_s))

    dims = instance["dimensions"]
    m = int(dims["num_rows"])
    n0 = int(dims["num_cols"])
    margin_s = 5.0 if n0 > 15_000 else 1.8
    hard_deadline = t0 + max(0.8, min(tl - margin_s, tl * (0.80 if n0 > 15_000 else 0.88)))
    raw_costs = instance["cost_vector"]
    costs = [float(raw_costs[j]) if j < len(raw_costs) else 0.0 for j in range(n0)]
    all_int_costs = all(abs(c - round(c)) <= 1e-9 for c in costs)

    # Strictly follow checker's 0-based clipping contract (`0 <= i < m`, first `n0` columns).
    raw_columns = instance["constraint_matrix_A"]["columns"]
    cols: list[list[int]] = []
    for j in range(n0):
        if j < len(raw_columns):
            arr = raw_columns[j]
            cleaned = sorted({int(i) for i in arr if 0 <= int(i) < m})
            cols.append(cleaned)
        else:
            cols.append([])

    has_base = bool(instance.get("has_base_constraints", False))
    bc = instance.get("base_constraints")
    d_rows: list[list[float]] = []
    d1: list[float] = []
    d2: list[float] = []
    if has_base and isinstance(bc, dict):
        num_b = int(bc.get("num_constraints", 0) or 0)
        raw_d = bc.get("D_matrix", {}).get("rows", [])
        raw_d1 = bc.get("lower_bounds_d1", [])
        raw_d2 = bc.get("upper_bounds_d2", [])
        for b in range(min(num_b, len(raw_d), len(raw_d1), len(raw_d2))):
            row = [float(v) for v in raw_d[b][:n0]]
            if len(row) < n0:
                row.extend([0.0] * (n0 - len(row)))
            d_rows.append(row)
            d1.append(float(raw_d1[b]))
            d2.append(float(raw_d2[b]))

    pre_deadline = min(hard_deadline - 0.5, t0 + min(2.0, tl * 0.08))
    forced, active_cols, col_rows, col_cost, d_active, l_eff, u_res, m2 = _preprocess_spb(
        m, n0, cols, costs, d_rows, d1, d2, pre_deadline
    )
    n2 = len(active_cols)

    # Trivial after exact preprocessing!
    if m2 == 0 and len(d_rows) == 0:
        if _verify_full(forced, m, n0, cols, d_rows, d1, d2):
            return _build_solution_dict(forced, costs, n0)
    if n2 == 0:
        return _build_solution_dict(forced, costs, n0)

    best_local: list[int] | None = None
    best_local_obj = float("inf")
    best_full: list[int] | None = None

    def _record_local(sel_local: list[int] | None) -> bool:
        nonlocal best_local, best_local_obj, best_full
        if sel_local is None:
            return False
        full_cand = forced + [active_cols[k] for k in sel_local]
        if not _verify_full(full_cand, m, n0, cols, d_rows, d1, d2):
            return False
        obj_local = math.fsum(col_cost[k] for k in sel_local)
        if best_local is None or obj_local < best_local_obj - 1e-9:
            best_local = list(sel_local)
            best_local_obj = obj_local
            best_full = sorted(set(full_cand))
            return True
        return False

    row_cols: list[list[int]] = [[] for _ in range(m2)]
    for k, cr in enumerate(col_rows):
        for r in cr:
            row_cols[r].append(k)

    # Small instance fast-path: go straight to exact HiGHS MIP!
    if n2 <= 3000:
        rem = hard_deadline - time.monotonic()
        sel, is_opt, _ = _solve_mip_subset(
            m2,
            list(range(n2)),
            col_rows,
            col_cost,
            d_active,
            l_eff,
            u_res,
            time_limit=rem * 0.72,
            all_int_costs=all_int_costs,
            heur_effort=0.2,
        )
        _record_local(sel)
        if is_opt and best_full is not None:
            return _build_solution_dict(best_full, costs, n0)

        rem = hard_deadline - time.monotonic()
        if rem > 1.8:
            cp_sel = _solve_cpsat_subprocess(
                m2, list(range(n2)), col_rows, col_cost, d_active, l_eff, u_res, best_local, rem - 0.3
            )
            _record_local(cp_sel)
        if best_full is not None:
            return _build_solution_dict(best_full, costs, n0)

    # Phase 1: Full LP Relaxation (Hoffman & Padberg root LP + reduced costs).
    rem = hard_deadline - time.monotonic()
    lp_ok, lb_lp, x_lp, rc = _solve_lp_relaxation(
        m2, n2, col_rows, col_cost, d_active, l_eff, u_res, time_limit=min(12.0, rem * 0.25)
    )

    if lp_ok and x_lp is not None:
        # Check if root LP is already integral -> instant proven optimum!
        max_frac = float(np.max(np.minimum(x_lp, 1.0 - x_lp))) if n2 > 0 else 0.0
        if max_frac < 1e-5:
            lp_int_sel = np.nonzero(x_lp > 0.5)[0].tolist()
            if _record_local(lp_int_sel) and best_full is not None:
                return _build_solution_dict(best_full, costs, n0)

    # Phase 2: LP-Guided Restricted Column-Pool MIP (scales cleanly to n2 = 1,000,000!).
    surviving = list(range(n2))
    gap_eps = (1.0 - 1e-6) if all_int_costs else 1e-5

    def _apply_exact_rc_fixing(pool_idx: list[int]) -> list[int]:
        if not (lp_ok and x_lp is not None and rc is not None and best_local is not None):
            return pool_idx
        ub = best_local_obj
        kept_set = set(best_local)
        pruned: list[int] = []
        for k in pool_idx:
            if k in kept_set or x_lp[k] > 1e-7 or lb_lp + float(rc[k]) < ub - gap_eps:
                pruned.append(k)
        return pruned if len(pruned) >= len(best_local) else pool_idx

    if n2 > 2500 and time.monotonic() < hard_deadline - 2.0:
        if lp_ok and x_lp is not None and rc is not None:
            score_arr = rc
            support = set(np.nonzero(x_lp > 1e-7)[0].tolist())
        else:
            score_arr = np.asarray([col_cost[k] / max(1, len(col_rows[k])) for k in range(n2)], dtype=np.float64)
            support = set()

        def _build_rc_pool(target_size: int, k_row: int, k_short_row: int) -> list[int]:
            p_set = set(support)
            for r in range(m2):
                r_list = row_cols[r]
                if len(r_list) <= k_row:
                    p_set.update(r_list)
                else:
                    r_arr = np.asarray(r_list, dtype=np.int32)
                    r_sc = score_arr[r_arr]
                    top_idx = np.argpartition(r_sc, k_row - 1)[:k_row]
                    p_set.update(r_arr[top_idx].tolist())
                    k_sh = min(k_short_row, len(r_list))
                    r_len = np.asarray([len(col_rows[c]) for c in r_list], dtype=np.int32)
                    short_idx = np.argpartition(r_len, k_sh - 1)[:k_sh]
                    p_set.update(r_arr[short_idx].tolist())
            t_cap = min(n2, target_size)
            if len(p_set) < t_cap:
                order_rc = np.argpartition(score_arr, t_cap - 1)[:t_cap]
                p_set.update(order_rc.tolist())
            return sorted(p_set)

        # Tier 1: compact LP-guided pool (very fast on LP-tight airline crew scheduling).
        k_row_1 = max(10, min(25, 3000 // max(1, m2)))
        restricted = _build_rc_pool(max(4500, 16 * m2), k_row_1, 6)
        rem = hard_deadline - time.monotonic()
        if rem > 1.5:
            sel_r, _, _ = _solve_mip_subset(
                m2,
                restricted,
                col_rows,
                col_cost,
                d_active,
                l_eff,
                u_res,
                time_limit=min(6.0, rem * 0.24),
                all_int_costs=all_int_costs,
                warm_local=best_local,
                heur_effort=0.35,
            )
            _record_local(sel_r)

        if best_local is not None and lp_ok and best_local_obj <= lb_lp + gap_eps and best_full is not None:
            return _build_solution_dict(best_full, costs, n0)

        # Tier 2: widened diverse pool if Tier 1 found no incumbent (still far smaller than n2 = 100k+).
        rem = hard_deadline - time.monotonic()
        if best_local is None and n2 > len(restricted) * 1.4 and rem > 4.0:
            k_row_2 = max(25, min(60, 10000 // max(1, m2)))
            wide_pool = _build_rc_pool(max(16000, 50 * m2), k_row_2, 15)
            sel_w, _, _ = _solve_mip_subset(
                m2,
                wide_pool,
                col_rows,
                col_cost,
                d_active,
                l_eff,
                u_res,
                time_limit=min(9.0, rem * 0.35),
                all_int_costs=all_int_costs,
                heur_effort=0.55,
                seed=7,
            )
            _record_local(sel_w)

        # Phase 2b: LP-Guided Diving if restricted pools still found no incumbent!
        if best_local is None and lp_ok and x_lp is not None and time.monotonic() < hard_deadline - 3.5:
            # Greedily fix high-fractional non-conflicting LP columns and solve residual MIP.
            high_cols = [int(k) for k in np.argsort(-x_lp) if x_lp[k] >= 0.45]
            fixed_cols: list[int] = []
            cov_dive = [False] * m2
            b_used = [0.0] * len(d_active)
            for k in high_cols:
                if any(cov_dive[r] for r in col_rows[k]):
                    continue
                if any(b_used[b] + d_active[b][k] > u_res[b] + 1e-6 for b in range(len(d_active))):
                    continue
                fixed_cols.append(k)
                for r in col_rows[k]:
                    cov_dive[r] = True
                for b in range(len(d_active)):
                    b_used[b] += d_active[b][k]
            if fixed_cols:
                # Keep all columns disjoint from covered rows + fixed_cols.
                dive_pool = list(fixed_cols)
                fixed_set = set(fixed_cols)
                for k in restricted:
                    if k not in fixed_set and not any(cov_dive[r] for r in col_rows[k]):
                        dive_pool.append(k)
                # Ensure uncovered rows have extra candidates from full set.
                for r in range(m2):
                    if cov_dive[r]:
                        continue
                    cands_r = [k for k in row_cols[r] if not any(cov_dive[rr] for rr in col_rows[k])]
                    if len(cands_r) > 40:
                        cands_r.sort(key=lambda k: float(score_arr[k]))
                        cands_r = cands_r[:40]
                    dive_pool.extend(cands_r)
                dive_pool = sorted(set(dive_pool))
                rem = hard_deadline - time.monotonic()
                sel_d, _, _ = _solve_mip_subset(
                    m2,
                    dive_pool,
                    col_rows,
                    col_cost,
                    d_active,
                    l_eff,
                    u_res,
                    time_limit=min(5.0, rem * 0.20),
                    all_int_costs=all_int_costs,
                    heur_effort=0.45,
                )
                _record_local(sel_d)

        surviving = _apply_exact_rc_fixing(surviving)

    # Phase 3: Exact Warm-Started HiGHS MIP on all surviving (non-RC-fixed) columns.
    rem = hard_deadline - time.monotonic()
    min_start = 6.0 if len(surviving) > 30_000 else (3.0 if len(surviving) > 10_000 else 1.0)
    if rem > min_start:
        # Leave budget for LNS polish / CP-SAT when surviving is manageable.
        mip_share = 0.55 if (best_local is not None and len(surviving) <= 20_000 and rem > 4.0) else 0.72
        stop_pad = 2.5 if len(surviving) > 20_000 else 1.0
        mip_lim = max(0.3, min(rem * mip_share, rem - stop_pad))
        sel_full, is_opt, _ = _solve_mip_subset(
            m2,
            surviving,
            col_rows,
            col_cost,
            d_active,
            l_eff,
            u_res,
            time_limit=mip_lim,
            all_int_costs=all_int_costs,
            warm_local=best_local,
            heur_effort=0.55 if best_local is None else 0.15,
            seed=1,
        )
        _record_local(sel_full)
        if is_opt and best_full is not None:
            return _build_solution_dict(best_full, costs, n0)

        if best_local is not None:
            surviving = _apply_exact_rc_fixing(surviving)

    # Phase 4: LNS destroy-and-repair polish when incumbent exists + CP-SAT polish if time remains.
    rem = hard_deadline - time.monotonic()
    if best_local is not None and rem > 0.6:
        lns_share = min(rem - 0.3, 4.5 if len(surviving) <= 20_000 else rem - 0.3)
        if lns_share > 0.2:
            polished = _lns_polish_spb(
                best_local, m2, col_rows, row_cols, col_cost, d_active, l_eff, u_res, time.monotonic() + lns_share
            )
            _record_local(polished)

    rem = hard_deadline - time.monotonic()
    if rem > 2.2 and len(surviving) <= 20_000:
        cp_sel = _solve_cpsat_subprocess(m2, surviving, col_rows, col_cost, d_active, l_eff, u_res, best_local, rem - 0.6)
        _record_local(cp_sel)
    elif best_local is None and rem > (6.0 if len(surviving) > 20_000 else 2.0):
        sel_retry, _, _ = _solve_mip_subset(
            m2,
            surviving,
            col_rows,
            col_cost,
            d_active,
            l_eff,
            u_res,
            time_limit=max(0.3, rem - (2.5 if len(surviving) > 20_000 else 1.0)),
            all_int_costs=all_int_costs,
            heur_effort=0.80,
            seed=42,
        )
        _record_local(sel_retry)

    # Phase 5: Last-resort MRV exact-cover fallback if HiGHS somehow still has no incumbent.
    if best_full is None and time.monotonic() < hard_deadline - 0.2:
        mrv_sel = _run_mrv_fallback(m2, n2, col_rows, row_cols, col_cost, d_active, l_eff, u_res, hard_deadline - 0.1)
        _record_local(mrv_sel)

    if best_full is not None:
        return _build_solution_dict(best_full, costs, n0)
    return _build_solution_dict(forced if forced else ([0] if n0 > 0 else []), costs, n0)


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
