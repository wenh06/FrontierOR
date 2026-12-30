"""Solver for Joint Replenishment of Perishables Under Branching Demand — stocksim2026.

Strategy:
1. Exact O(B * N * H) DFS tree evaluator computing the exact integer replay cost over all 2^days
   paths and verifying every hard constraint (regular/express volume, minimums, horizon arrivals,
   per-path express-day cap, pre-sales cold capacity, strict FIFO sales, terminal disposal).
2. Exact strict-FIFO MILP in HiGHS for small/medium trees (B * N * H <= 4000), capturing exact
   supplier fixed fees, threshold rebates, express fees, path express limits, and strict FIFO via
   cumulative-stock indicators.
3. Fast relaxed-MILP + top-down strict-FIFO repair + subtree coordinate descent / local search
   for larger trees (and as anytime polish), always verifying exact integer objective via DFS replay.
"""

from __future__ import annotations

import os
import time

import highspy
import numpy as np
from scipy.sparse import csc_matrix


def evaluate_tree(d: dict, regular: list[list[int]], express: list[list[int]]) -> int | None:
    """Exact O(B * N * H) DFS evaluator matching feasibility_check.replay() bit-for-bit.

    Returns exact integer total cost across all 2^days paths, or None if any hard constraint fails.
    """
    T = int(d["days"])
    items = d["items"]
    suppliers = d["suppliers"]
    n = len(items)
    B = (1 << T) - 1
    cold_cap = int(d["cold_capacity"])
    reg_cap = d["regular_capacity"]
    exp_cap = d["express_capacity"]
    max_exp_days = int(d["express_days"])
    exp_fee = int(d["express_fee"])
    demand = d["demand"]

    # 1. Local node order constraints & order pricing
    node_cost = [0] * B
    node_uses_exp = [0] * B
    for node in range(B):
        day = (node + 1).bit_length() - 1
        r_row = regular[node]
        e_row = express[node]
        r_vol = 0
        e_vol = 0
        c_ord = 0
        c_exp = 0
        sup_packs: dict[int, int] = {}
        used_e = 0
        for j in range(n):
            q = r_row[j]
            e = e_row[j]
            if q < 0 or e < 0:
                return None
            it = items[j]
            pv = it["pack"] * it["volume"]
            if q:
                if day + it["lead"] >= T or q < it["minimum"]:
                    return None
                r_vol += q * pv
                c_ord += q * it["regular"]
                s = it["supplier"]
                sup_packs[s] = sup_packs.get(s, 0) + q
            if e:
                used_e = 1
                e_vol += e * pv
                c_exp += e * it["express"]
        if r_vol > reg_cap[day] or e_vol > exp_cap[day]:
            return None
        for s, packs in sup_packs.items():
            sup = suppliers[s]
            c_ord += sup["fee"]
            if packs >= sup["threshold"]:
                c_ord -= packs * sup["rebate"]
        if used_e:
            c_exp += exp_fee
        node_cost[node] = c_ord + c_exp
        node_uses_exp[node] = used_e

    # 2. DFS across tree nodes (visits each node ONCE; exact weighted sum over 2^T paths)
    init_lots = [list(it["initial"]) for it in items]
    init_receipts = [[0] * n for _ in range(T)]
    vols = [int(it["volume"]) for it in items]
    packs_arr = [int(it["pack"]) for it in items]
    leads = [int(it["lead"]) for it in items]
    lost_c = [int(it["lost"]) for it in items]
    hold_c = [int(it["hold"]) for it in items]
    exp_c = [int(it["expire"]) for it in items]

    total = 0

    def dfs(node: int, day: int, lots: list[list[int]], receipts: list[list[int]], exp_used: int) -> bool:
        nonlocal total
        exp_used += node_uses_exp[node]
        if exp_used > max_exp_days:
            return False

        weight_node = 1 << (T - day)
        total += weight_node * node_cost[node]

        r_row = regular[node]
        e_row = express[node]

        # Schedule future regular arrivals and apply today's arrivals (in fresh bucket H-1)
        next_receipts = [list(r) for r in receipts]
        cur_lots = [list(lt) for lt in lots]
        occupied = 0
        for j in range(n):
            q = r_row[j]
            if q:
                next_receipts[day + leads[j]][j] += q * packs_arr[j]
            fresh = next_receipts[day][j] + e_row[j] * packs_arr[j]
            if fresh:
                cur_lots[j][-1] += fresh
            occupied += vols[j] * sum(cur_lots[j])

        if occupied > cold_cap:
            return False

        weight_edge = 1 << (T - 1 - day)
        for bit in (0, 1):
            edge = 2 * node + bit
            dem_row = demand[edge]
            edge_cost = 0
            child_lots: list[list[int]] = []
            for j in range(n):
                lt = list(cur_lots[j])
                req = dem_row[j]
                H = len(lt)
                for r in range(H):
                    if req == 0:
                        break
                    take = req if req < lt[r] else lt[r]
                    lt[r] -= take
                    req -= take
                edge_cost += req * lost_c[j]
                edge_cost += lt[0] * exp_c[j]
                surv = lt[1:]
                edge_cost += sum(surv) * hold_c[j]
                if day == T - 1:
                    # Terminal disposal after final hold charge
                    edge_cost += sum(surv) * exp_c[j]
                else:
                    child_lots.append([*surv, 0])

            total += weight_edge * edge_cost
            if day < T - 1 and not dfs(edge + 1, day + 1, child_lots, next_receipts, exp_used):
                return False
        return True

    if not dfs(0, 0, init_lots, init_receipts, 0):
        return None
    return int(total)


def _solve_milp(
    d: dict, time_budget: float, strict_fifo: bool, threads: int = 2, on_incumbent=None
) -> tuple[list[list[int]], list[list[int]]] | None:
    """Build and solve exact (or relaxed-FIFO) MILP in HiGHS.

    `on_incumbent(regular, express)`, if given, sees every improving solution the moment HiGHS finds it: a caller that
    is killed before `run()` returns (HiGHS overruns its limit inside a root cut round) still has the solution.
    """
    T = int(d["days"])
    items = d["items"]
    suppliers = d["suppliers"]
    n = len(items)
    S = len(suppliers)
    B = (1 << T) - 1
    cold_cap = int(d["cold_capacity"])
    reg_cap = [int(v) for v in d["regular_capacity"]]
    exp_cap = [int(v) for v in d["express_capacity"]]
    max_exp_days = int(d["express_days"])
    exp_fee = int(d["express_fee"])
    demand = d["demand"]

    # Helper to find ancestor at `steps` levels above `node`
    def ancestor(node: int, steps: int) -> int:
        cur = node
        for _ in range(steps):
            cur = (cur - 1) >> 1
        return cur

    # Variable registration
    col_cost: list[float] = []
    col_lb: list[float] = []
    col_ub: list[float] = []
    col_int: list[bool] = []

    def add_var(cost: float, lb: float, ub: float, is_int: bool) -> int:
        idx = len(col_cost)
        col_cost.append(cost)
        col_lb.append(lb)
        col_ub.append(ub)
        col_int.append(is_int)
        return idx

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    def add_row(terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        r_idx = len(row_lb)
        row_lb.append(lb)
        row_ub.append(ub)
        for c_idx, v in terms:
            if v != 0.0:
                rows.append(r_idx)
                cols.append(c_idx)
                vals.append(v)

    q_var = [[0] * n for _ in range(B)]
    e_var = [[0] * n for _ in range(B)]
    v_exp = [0] * B

    sup_items: list[list[int]] = [[] for _ in range(S)]
    for j, it in enumerate(items):
        sup_items[int(it["supplier"])].append(j)

    # Order variables & local node constraints
    for node in range(B):
        day = (node + 1).bit_length() - 1
        w_node = float(1 << (T - day))

        # Express indicator
        v_exp[node] = add_var(w_node * exp_fee, 0.0, 1.0, True)
        exp_terms = []
        reg_terms = []

        for j, it in enumerate(items):
            pv = int(it["pack"]) * int(it["volume"])
            # Max regular packs
            max_q = min(reg_cap[day] // pv, cold_cap // pv) if day + int(it["lead"]) < T and pv > 0 else 0
            if max_q < int(it["minimum"]):
                max_q = 0

            qj = add_var(w_node * float(it["regular"]), 0.0, float(max_q), True)
            q_var[node][j] = qj
            if max_q > 0:
                reg_terms.append((qj, float(pv)))
                if int(it["minimum"]) > 1:
                    uj = add_var(0.0, 0.0, 1.0, True)
                    add_row([(qj, 1.0), (uj, -float(it["minimum"]))], 0.0, highspy.kHighsInf)
                    add_row([(qj, 1.0), (uj, -float(max_q))], -highspy.kHighsInf, 0.0)

            # Max express packs
            max_e = min(exp_cap[day] // pv, cold_cap // pv) if pv > 0 else 0
            ej = add_var(w_node * float(it["express"]), 0.0, float(max_e), True)
            e_var[node][j] = ej
            if max_e > 0:
                exp_terms.append((ej, float(pv)))

        if reg_terms:
            add_row(reg_terms, -highspy.kHighsInf, float(reg_cap[day]))
        if exp_terms:
            # The day's switch and its capacity in one row, by volume: sum_j pv_j e_j <= exp_cap * v_exp. A pack
            # count against the sum of the per-item bounds is the same for integers and N times looser in the
            # relaxation (v_exp at 1/N paid a 1/N share of the express fee and of the path's express days).
            add_row([*exp_terms, (v_exp[node], -float(exp_cap[day]))], -highspy.kHighsInf, 0.0)
        else:
            col_ub[v_exp[node]] = 0.0

        # Supplier fee & threshold rebate
        for s, j_list in enumerate(sup_items):
            sup = suppliers[s]
            max_s_packs = sum(int(col_ub[q_var[node][j]]) for j in j_list)
            if max_s_packs <= 0:
                continue
            z_sup = add_var(w_node * float(sup["fee"]), 0.0, 1.0, True)
            s_terms = [(q_var[node][j], 1.0) for j in j_list if col_ub[q_var[node][j]] > 0]
            s_vol = [
                (q_var[node][j], float(items[j]["pack"] * items[j]["volume"])) for j in j_list if col_ub[q_var[node][j]] > 0
            ]
            # By volume against the day's regular capacity, for the same reason as the express switch above.
            add_row([*s_vol, (z_sup, -float(reg_cap[day]))], -highspy.kHighsInf, 0.0)

            rebate = int(sup["rebate"])
            thresh = int(sup["threshold"])
            if rebate > 0 and max_s_packs >= thresh:
                w_reb = add_var(0.0, 0.0, 1.0, True)
                min_pv = min(items[j]["pack"] * items[j]["volume"] for j in j_list if col_ub[q_var[node][j]] > 0)
                max_s_reb = min(max_s_packs, reg_cap[day] // max(min_pv, 1))  # no more packs than the day admits
                r_packs = add_var(-w_node * float(rebate), 0.0, float(max_s_reb), False)
                # P_s >= thresh * w_reb
                add_row([*s_terms, (w_reb, -float(thresh))], 0.0, highspy.kHighsInf)
                # r_packs <= P_s
                add_row([(r_packs, 1.0), *[(c, -1.0) for c, _ in s_terms]], -highspy.kHighsInf, 0.0)
                # r_packs <= max_s_packs * w_reb
                add_row([(r_packs, 1.0), (w_reb, -float(max_s_reb))], -highspy.kHighsInf, 0.0)

    # Per-path express-day limits at bottom-level nodes (day == T-1)
    first_leaf_node = (1 << (T - 1)) - 1
    for leaf_node in range(first_leaf_node, B):
        anc_terms = []
        cur = leaf_node
        while True:
            anc_terms.append((v_exp[cur], 1.0))
            if cur == 0:
                break
            cur = (cur - 1) >> 1
        add_row(anc_terms, -highspy.kHighsInf, float(max_exp_days))

    # Inventory variables I[node][j][r] (pre-sales stock at node, age bucket r=0..H-1, 0=oldest)
    I_var: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(B)]
    for node in range(B):
        day = (node + 1).bit_length() - 1
        cold_terms = []
        for j, it in enumerate(items):
            H = len(it["initial"])
            vol_j = int(it["volume"])
            max_units_j = cold_cap // max(vol_j, 1)
            buckets = [add_var(0.0, 0.0, float(max_units_j), False) for _ in range(H)]
            I_var[node][j] = buckets
            for r in range(H):
                cold_terms.append((buckets[r], float(vol_j)))

            if node == 0:
                # Day 0: initial lots + day 0 express into freshest bucket H-1
                for r in range(H - 1):
                    val = float(it["initial"][r])
                    col_lb[buckets[r]] = val
                    col_ub[buckets[r]] = val
                root_terms = [(buckets[H - 1], 1.0), (e_var[0][j], -float(it["pack"]))]
                if int(it["lead"]) == 0:  # a regular order of the root with no lead arrives there and then
                    root_terms.append((q_var[0][j], -float(it["pack"])))
                add_row(root_terms, float(it["initial"][H - 1]), float(it["initial"][H - 1]))
            else:
                # Fresh bucket H-1 receives express today + regular placed `lead` days ago
                lead = int(it["lead"])
                rhs_terms = [(buckets[H - 1], 1.0), (e_var[node][j], -float(it["pack"]))]
                if day >= lead:
                    anc = ancestor(node, lead)
                    rhs_terms.append((q_var[anc][j], -float(it["pack"])))
                add_row(rhs_terms, 0.0, 0.0)
        add_row(cold_terms, -highspy.kHighsInf, float(cold_cap))

    # Sales, lost sales, expiry, holding, transitions along every edge
    for node in range(B):
        day = (node + 1).bit_length() - 1
        w_edge = float(1 << (T - 1 - day))
        for bit in (0, 1):
            edge = 2 * node + bit
            child = edge + 1
            for j, it in enumerate(items):
                H = len(it["initial"])
                dem = int(demand[edge][j])
                vol_j = int(it["volume"])
                max_u = cold_cap // max(vol_j, 1)
                buckets = I_var[node][j]

                s_vars = [add_var(0.0, 0.0, float(min(dem, max_u)), False) for _ in range(H)]
                lost_v = add_var(w_edge * float(it["lost"]), 0.0, float(dem), False)

                # sum_r s_r + lost = dem
                add_row([*[(sv, 1.0) for sv in s_vars], (lost_v, 1.0)], float(dem), float(dem))

                # s_r <= I_r
                for r in range(H):
                    add_row([(s_vars[r], 1.0), (buckets[r], -1.0)], -highspy.kHighsInf, 0.0)

                # Strict FIFO indicators (delta_r = 1 => bucket r fully depleted before selling from r+1.. or taking lost)
                if strict_fifo and dem > 0:
                    for r in range(H):
                        # If delta_r == 1: I_r - s_r <= 0  (bucket r is 100% sold)
                        # If delta_r == 0: sum_{k>r} s_k + lost <= 0 (nothing sold from fresher buckets or lost)
                        delta_r = add_var(0.0, 0.0, 1.0, True)
                        # I_r - s_r <= max_u * (1 - delta_r)  => I_r - s_r + max_u * delta_r <= max_u
                        add_row(
                            [(buckets[r], 1.0), (s_vars[r], -1.0), (delta_r, float(max_u))],
                            -highspy.kHighsInf,
                            float(max_u),
                        )
                        later_terms = [(s_vars[k], 1.0) for k in range(r + 1, H)] + [(lost_v, 1.0)]
                        add_row([*later_terms, (delta_r, -float(dem))], -highspy.kHighsInf, 0.0)

                # Bucket 0 expires if unsold
                exp0 = add_var(w_edge * float(it["expire"]), 0.0, float(max_u), False)
                add_row([(exp0, 1.0), (buckets[0], -1.0), (s_vars[0], 1.0)], 0.0, 0.0)

                # Surviving buckets r = 1..H-1 incur hold (+ terminal expire if day == T-1)
                surv_cost = w_edge * float(it["hold"] + (it["expire"] if day == T - 1 else 0))
                for r in range(1, H):
                    if day < T - 1:
                        nxt_i = I_var[child][j][r - 1]
                        col_cost[nxt_i] += surv_cost
                        # I_child[r-1] = I_node[r] - s_r
                        add_row([(nxt_i, 1.0), (buckets[r], -1.0), (s_vars[r], 1.0)], 0.0, 0.0)
                    else:
                        rem_v = add_var(surv_cost, 0.0, float(max_u), False)
                        add_row([(rem_v, 1.0), (buckets[r], -1.0), (s_vars[r], 1.0)], 0.0, 0.0)

    num_vars = len(col_cost)
    num_rows = len(row_lb)
    mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", max(0.5, time_budget))
    h.setOptionValue("mip_rel_gap", 1e-6)
    h.setOptionValue("mip_abs_gap", 0.5)

    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = num_rows
    lp.col_cost_ = np.asarray(col_cost, dtype=np.float64)
    lp.col_lower_ = np.asarray(col_lb, dtype=np.float64)
    lp.col_upper_ = np.asarray(col_ub, dtype=np.float64)
    lp.row_lower_ = np.asarray(row_lb, dtype=np.float64)
    lp.row_upper_ = np.asarray(row_ub, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger if is_i else highspy.HighsVarType.kContinuous for is_i in col_int]

    h.passModel(lp)

    def _report(kind, message, out, data_in, user) -> None:
        if kind != highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution:
            return
        try:
            cv = out.mip_solution
            on_incumbent(
                [[round(cv[q_var[node][j]]) for j in range(n)] for node in range(B)],
                [[round(cv[e_var[node][j]]) for j in range(n)] for node in range(B)],
            )
        except Exception:
            pass  # the solution is handed over again when run() returns

    if on_incumbent is not None:
        h.setCallback(_report, None)
        h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.run()

    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != num_vars:
        return None

    cv = sol.col_value
    regular = [[round(cv[q_var[node][j]]) for j in range(n)] for node in range(B)]
    express = [[round(cv[e_var[node][j]]) for j in range(n)] for node in range(B)]
    return regular, express


def _repair_cold_capacity(
    d: dict, regular: list[list[int]], express: list[list[int]]
) -> tuple[list[list[int]], list[list[int]]]:
    """Ensure feasibility under strict FIFO by trimming offending express/regular orders if needed."""
    regular = [list(r) for r in regular]
    express = [list(r) for r in express]
    if evaluate_tree(d, regular, express) is not None:
        return regular, express

    T = int(d["days"])
    n = len(d["items"])
    B = (1 << T) - 1
    # Trim non-zero orders from bottom up until feasible
    for node in range(B - 1, -1, -1):
        for j in range(n):
            while express[node][j] > 0:
                express[node][j] -= 1
                if evaluate_tree(d, regular, express) is not None:
                    return regular, express
            if regular[node][j] > 0:
                saved = regular[node][j]
                regular[node][j] = 0
                if evaluate_tree(d, regular, express) is not None:
                    return regular, express
                # Keep zeroed since it caused infeasibility
                _ = saved
    return [[0] * n for _ in range(B)], [[0] * n for _ in range(B)]


def _coordinate_polish(
    d: dict,
    regular: list[list[int]],
    express: list[list[int]],
    best_cost: int,
    deadline: float,
    progress=None,
) -> tuple[list[list[int]], list[list[int]], int]:
    """Fast coordinate-descent polish directly against exact evaluate_tree().

    `progress`, if given, is called with the current plan every couple of seconds once it has improved, so
    that a caller who has to kill this process still gets it.
    """
    reported = best_cost
    next_report = time.monotonic() + 2.0
    T = int(d["days"])
    n = len(d["items"])
    B = (1 << T) - 1
    items = d["items"]
    reg_cap = d["regular_capacity"]
    exp_cap = d["express_capacity"]

    regular = [list(r) for r in regular]
    express = [list(r) for r in express]

    for _ in range(3):
        improved = False
        for node in range(B):
            if time.monotonic() >= deadline:
                return regular, express, best_cost
            day = (node + 1).bit_length() - 1
            for j in range(n):
                if time.monotonic() >= deadline:
                    return regular, express, best_cost
                it = items[j]
                pv = it["pack"] * it["volume"]
                # Try express adjustments
                cur_e = express[node][j]
                max_e = exp_cap[day] // max(pv, 1)
                for cand_e in {max(0, cur_e - 1), min(max_e, cur_e + 1), 0}:
                    if cand_e == cur_e:
                        continue
                    express[node][j] = cand_e
                    c = evaluate_tree(d, regular, express)
                    if c is not None and c < best_cost:
                        best_cost = c
                        cur_e = cand_e
                        improved = True
                    else:
                        express[node][j] = cur_e

                # Try regular adjustments
                if day + it["lead"] < T:
                    cur_q = regular[node][j]
                    max_q = reg_cap[day] // max(pv, 1)
                    mn = it["minimum"]
                    cands_q = {0, min(max_q, max(mn, cur_q + 1))}
                    if cur_q > mn:
                        cands_q.add(cur_q - 1)
                    for cand_q in cands_q:
                        if cand_q == cur_q or (cand_q > 0 and cand_q < mn):
                            continue
                        regular[node][j] = cand_q
                        c = evaluate_tree(d, regular, express)
                        if c is not None and c < best_cost:
                            best_cost = c
                            cur_q = cand_q
                            improved = True
                        else:
                            regular[node][j] = cur_q
            if progress is not None and best_cost < reported and time.monotonic() >= next_report:
                next_report = time.monotonic() + 2.0
                reported = best_cost
                progress(_plan(regular, express, best_cost))
        if not improved:
            break
    return regular, express, best_cost


def _plan(regular, express, cost) -> dict:
    return {"regular": regular, "express": express, "objective_value": int(cost)}


def solve(instance: dict, time_limit_s: int, threads: int = 2, progress=None) -> dict:
    """`progress` is called with the best plan so far for every incumbent of a MILP and after each stage."""
    start = time.monotonic()
    deadline = start + max(1.0, float(time_limit_s) - 3.5)

    T = int(instance["days"])
    n = len(instance["items"])
    B = (1 << T) - 1
    max_H = max(len(it["initial"]) for it in instance["items"])

    # Guaranteed feasible baseline: zero orders
    best_reg = [[0] * n for _ in range(B)]
    best_exp = [[0] * n for _ in range(B)]
    base_cost = evaluate_tree(instance, best_reg, best_exp)
    best_cost = base_cost if base_cost is not None else 0

    size_metric = B * n * max_H
    rem = deadline - time.monotonic()

    def accept(cand_r, cand_e, repair: bool) -> None:
        """Keeps the candidate if it verifies and is cheaper than the best plan; reports it then."""
        nonlocal best_reg, best_exp, best_cost
        if repair:
            cand_r, cand_e = _repair_cold_capacity(instance, cand_r, cand_e)
        c = evaluate_tree(instance, cand_r, cand_e)
        if c is not None and c < best_cost:
            best_reg, best_exp, best_cost = cand_r, cand_e, c
            if progress is not None:
                progress(_plan(best_reg, best_exp, best_cost))

    def reporter(repair: bool):
        """The incumbent hook of a MILP stage, or None when nobody listens."""
        if progress is None:
            return None
        return lambda cand_r, cand_e: accept(cand_r, cand_e, repair)

    # 1. Exact strict-FIFO MILP for small/medium trees
    if size_metric <= 5000 and rem > 1.0:
        res = _solve_milp(instance, min(rem * 0.80, 42.0), strict_fifo=True, threads=threads, on_incumbent=reporter(False))
        if res is not None:
            accept(res[0], res[1], repair=False)

    # 2. If large tree (or strict MILP didn't beat baseline), try relaxed MILP + strict-FIFO repair
    rem = deadline - time.monotonic()
    if (size_metric > 5000 or best_cost == base_cost) and B * n <= 12_000 and rem > 1.5:
        res = _solve_milp(instance, min(rem * 0.65, 30.0), strict_fifo=False, threads=threads, on_incumbent=reporter(True))
        if res is not None:
            accept(res[0], res[1], repair=True)

    # 3. Coordinate polish if time remains and not tiny proven-optimal
    rem = deadline - time.monotonic()
    if size_metric > 200 and rem > 1.0:
        best_reg, best_exp, best_cost = _coordinate_polish(instance, best_reg, best_exp, best_cost, deadline, progress)

    # Exact integer recompute matching feasibility_check.replay()
    final_cost = evaluate_tree(instance, best_reg, best_exp)
    if final_cost is None:
        best_reg = [[0] * n for _ in range(B)]
        best_exp = [[0] * n for _ in range(B)]
        final_cost = evaluate_tree(instance, best_reg, best_exp) or 0

    return {
        "regular": best_reg,
        "express": best_exp,
        "objective_value": int(final_cost),
    }


if __name__ == "__main__":
    import argparse
    import json

    def _plain(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(name, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    with open(args.instance) as file:
        instance = json.load(file)

    def _write(path, solution):
        tmp = path + ".tmp"
        with open(tmp, "w") as file:
            json.dump(solution, file, default=_plain, allow_nan=False)
        os.replace(tmp, path)

    solution = solve(instance, int(args.time_limit), threads=args.threads, progress=lambda plan: _write(args.output, plan))
    _write(args.output, solution)
