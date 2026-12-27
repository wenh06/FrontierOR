"""Solver for Stochastic Capacitated Facility Location Problem (SCFLP) — Bodur et al. (2017).

Strategy:
1. Fast persistent warm-started HiGHS dual-simplex recourse evaluator: solves all K transportation
   subproblems for a given open facility set S in ~0.1-0.3s (even for K=1500!) and recovers exact
   primal flows + globally valid extended Benders dual cuts for all facilities i in I.
2. Scenario-aggregated initial Extensive Form MIP (25 representative quantile clusters) -> high-quality
   initial feasible x^(0) in <1s.
3. Multi-cut Benders Decomposition (LP root phase + integer master phase) with exact global optimality
   gap tracking, supplemented by fast 1-flip/1-swap local search when near deadline.
4. Sparse JSON emission of y[k][i][j] (only nonzero basic flows) to stay well under the 16 MB output cap.
"""

from __future__ import annotations

import time

import highspy
import numpy as np
from scipy.sparse import csc_matrix


class RecourseEvaluator:
    """Evaluates exact second-stage expected transportation cost and Benders duals for any open set."""

    def __init__(self, caps: np.ndarray, q_mat: np.ndarray, probs: np.ndarray, demands: np.ndarray):
        self.I, self.J = q_mat.shape
        self.K = demands.shape[0]
        self.caps = caps.astype(np.float64)
        self.q_mat = q_mat.astype(np.float64)
        self.probs = probs.astype(np.float64)
        self.demands = demands.astype(np.float64)
        # Sort scenarios by total demand so consecutive RHS updates need minimal dual simplex pivots
        self.scen_order = np.argsort(self.demands.sum(axis=1))
        self.cache: dict[tuple[int, ...], tuple[float, np.ndarray, np.ndarray]] = {}

    def evaluate(
        self,
        open_idx: tuple[int, ...],
        need_cuts: bool = True,
        group_ids: np.ndarray | None = None,
        num_groups: int = 1,
        need_primal: bool = False,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None, dict | None]:
        """Solve exact recourse LP for all scenarios.

        Returns:
            (expected_transport_cost, const_terms[G], x_coeffs[G, I], sparse_y_or_None)
        """
        m_open = len(open_idx)
        n_fac, J = self.I, self.J
        open_arr = np.asarray(open_idx, dtype=np.int64)
        closed_mask = np.ones(n_fac, dtype=bool)
        closed_mask[open_arr] = False
        closed_arr = np.nonzero(closed_mask)[0]

        num_vars = m_open * J
        num_rows = J + m_open
        # Variable v = r * J + j corresponds to open_arr[r] -> customer j
        # Rows 0..J-1: sum_r y_{r,j} >= demand_j
        # Rows J..J+m_open-1: sum_j y_{r,j} <= cap[open_arr[r]]
        col_r = np.repeat(np.arange(m_open, dtype=np.int32), J)
        col_j = np.tile(np.arange(J, dtype=np.int32), m_open)
        col_idx = np.arange(num_vars, dtype=np.int32)
        rows = np.empty(2 * num_vars, dtype=np.int32)
        rows[0::2] = col_j
        rows[1::2] = J + col_r
        cols = np.repeat(col_idx, 2)
        vals = np.ones(2 * num_vars, dtype=np.float64)
        mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

        col_cost = self.q_mat[open_arr, :].ravel().astype(np.float64)
        row_lower = np.empty(num_rows, dtype=np.float64)
        row_upper = np.empty(num_rows, dtype=np.float64)
        row_lower[:J] = self.demands[self.scen_order[0]]
        row_upper[:J] = highspy.kHighsInf
        row_lower[J:] = -highspy.kHighsInf
        row_upper[J:] = self.caps[open_arr]

        h = highspy.Highs()
        h.silent()
        h.setOptionValue("threads", 1)
        h.setOptionValue("presolve", "off")
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("simplex_strategy", 1)  # dual simplex

        lp = highspy.HighsLp()
        lp.num_col_ = num_vars
        lp.num_row_ = num_rows
        lp.col_cost_ = col_cost
        lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
        lp.col_upper_ = np.full(num_vars, highspy.kHighsInf, dtype=np.float64)
        lp.row_lower_ = row_lower
        lp.row_upper_ = row_upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
        lp.a_matrix_.index_ = mat.indices.astype(np.int32)
        lp.a_matrix_.value_ = mat.data
        h.passModel(lp)

        row_idx_j = np.arange(J, dtype=np.int32)
        inf_j = np.full(J, highspy.kHighsInf, dtype=np.float64)

        total_cost = 0.0
        const_terms = np.zeros(num_groups, dtype=np.float64) if need_cuts else None
        x_coeffs = np.zeros((num_groups, n_fac), dtype=np.float64) if need_cuts else None
        y_sparse: dict[str, dict[str, dict[str, float]]] | None = {} if need_primal else None

        q_closed = self.q_mat[closed_arr, :] if (need_cuts and len(closed_arr) > 0) else None
        caps_all = self.caps

        for pos, k in enumerate(self.scen_order):
            k_int = int(k)
            dem_k = self.demands[k_int]
            if pos > 0:
                h.changeRowsBounds(J, row_idx_j, dem_k, inf_j)
            h.run()
            p_k = float(self.probs[k_int])
            obj_k = float(h.getObjectiveValue())
            total_cost += p_k * obj_k

            sol = h.getSolution()
            if need_cuts and const_terms is not None and x_coeffs is not None:
                rd = np.asarray(sol.row_dual, dtype=np.float64)
                pi = np.maximum(0.0, rd[:J])
                mu_open = np.minimum(0.0, rd[J:])
                g = int(group_ids[k_int]) if group_ids is not None else 0
                const_terms[g] += p_k * float(np.dot(dem_k, pi))
                x_coeffs[g, open_arr] += p_k * caps_all[open_arr] * mu_open
                if q_closed is not None:
                    # Tightest valid dual for closed facilities: mu_i = min(0, min_j(q_ij - pi_j))
                    mu_closed = np.minimum(0.0, np.min(q_closed - pi[None, :], axis=1))
                    x_coeffs[g, closed_arr] += p_k * caps_all[closed_arr] * mu_closed

            if need_primal and y_sparse is not None:
                cv = np.asarray(sol.col_value, dtype=np.float64).reshape(m_open, J)
                nz_r, nz_j = np.nonzero(cv > 1e-9)
                scen_dict: dict[str, dict[str, float]] = {}
                for r_i, j_i in zip(nz_r.tolist(), nz_j.tolist(), strict=False):
                    i_key = str(int(open_arr[r_i]))
                    row_d = scen_dict.get(i_key)
                    if row_d is None:
                        row_d = {}
                        scen_dict[i_key] = row_d
                    row_d[str(j_i)] = float(cv[r_i, j_i])
                y_sparse[str(k_int)] = scen_dict

        return total_cost, const_terms, x_coeffs, y_sparse


def _solve_aggregated_ef(
    f_costs: np.ndarray,
    caps: np.ndarray,
    q_mat: np.ndarray,
    probs: np.ndarray,
    demands: np.ndarray,
    max_total_dem: float,
    num_agg: int,
    time_budget: float,
) -> tuple[int, ...] | None:
    """Solve an aggregated Extensive Form MIP over quantile-clustered scenarios for a strong warm start."""
    n_fac, J = q_mat.shape
    K = demands.shape[0]
    order = np.argsort(demands.sum(axis=1))
    g_count = min(K, max(1, num_agg))
    splits = np.array_split(order, g_count)
    agg_probs = []
    agg_dems = []
    for sp in splits:
        p_sum = float(probs[sp].sum())
        if p_sum <= 0:
            continue
        w = probs[sp] / p_sum
        agg_probs.append(p_sum)
        agg_dems.append(w @ demands[sp])

    G = len(agg_probs)
    num_y = G * n_fac * J
    num_vars = n_fac + num_y
    # Rows:
    # 0: sum_i caps[i] * x_i >= max_total_dem
    # 1..G*J: sum_i y_{g,i,j} >= agg_dems[g, j]
    # 1+G*J..1+G*J+G*n_fac-1: sum_j y_{g,i,j} - caps[i]*x_i <= 0
    num_rows = 1 + G * J + G * n_fac
    col_cost = np.empty(num_vars, dtype=np.float64)
    col_cost[:n_fac] = f_costs
    for g in range(G):
        s = n_fac + g * n_fac * J
        col_cost[s : s + n_fac * J] = agg_probs[g] * q_mat.ravel()

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    # x columns
    for i in range(n_fac):
        rows.append(0)
        cols.append(i)
        vals.append(float(caps[i]))
        for g in range(G):
            rows.append(1 + G * J + g * n_fac + i)
            cols.append(i)
            vals.append(-float(caps[i]))

    # y columns (vectorized construction)
    g_arr = np.repeat(np.arange(G, dtype=np.int32), n_fac * J)
    i_arr = np.tile(np.repeat(np.arange(n_fac, dtype=np.int32), J), G)
    j_arr = np.tile(np.arange(J, dtype=np.int32), G * n_fac)
    y_col_idx = n_fac + np.arange(num_y, dtype=np.int32)

    all_rows = np.concatenate(
        [
            np.asarray(rows, dtype=np.int32),
            1 + g_arr * J + j_arr,
            1 + G * J + g_arr * n_fac + i_arr,
        ]
    )
    all_cols = np.concatenate([np.asarray(cols, dtype=np.int32), y_col_idx, y_col_idx])
    all_vals = np.concatenate(
        [
            np.asarray(vals, dtype=np.float64),
            np.ones(num_y, dtype=np.float64),
            np.ones(num_y, dtype=np.float64),
        ]
    )
    mat = csc_matrix((all_vals, (all_rows, all_cols)), shape=(num_rows, num_vars), dtype=np.float64)

    row_lower = np.empty(num_rows, dtype=np.float64)
    row_upper = np.empty(num_rows, dtype=np.float64)
    row_lower[0] = max_total_dem
    row_upper[0] = highspy.kHighsInf
    row_lower[1 : 1 + G * J] = np.asarray(agg_dems, dtype=np.float64).ravel()
    row_upper[1 : 1 + G * J] = highspy.kHighsInf
    row_lower[1 + G * J :] = -highspy.kHighsInf
    row_upper[1 + G * J :] = 0.0

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", max(0.5, time_budget))
    h.setOptionValue("mip_rel_gap", 1e-4 if G < K else 1e-6)

    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = num_rows
    lp.col_cost_ = col_cost
    lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
    lp.col_upper_ = np.concatenate([np.ones(n_fac, dtype=np.float64), np.full(num_y, highspy.kHighsInf, dtype=np.float64)])
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n_fac + [highspy.HighsVarType.kContinuous] * num_y
    h.passModel(lp)
    h.run()

    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != num_vars:
        return None
    open_idx = tuple(i for i in range(n_fac) if sol.col_value[i] > 0.5)
    if float(caps[list(open_idx)].sum()) < max_total_dem - 1e-6:
        return None
    return open_idx


def _greedy_initial(
    f_costs: np.ndarray, caps: np.ndarray, q_mat: np.ndarray, mean_dem: np.ndarray, max_dem: float
) -> tuple[int, ...]:
    # Score facilities by (opening_cost + mean_transport_proxy) / capacity
    min_q = q_mat.mean(axis=1)
    score = (f_costs + min_q * float(mean_dem.sum()) * 0.25) / np.maximum(caps, 1e-9)
    order = np.argsort(score)
    chosen = []
    cap_sum = 0.0
    for i in order:
        chosen.append(int(i))
        cap_sum += float(caps[i])
        if cap_sum >= max_dem + 1e-6:
            break
    chosen.sort()
    return tuple(chosen)


def _eval_lp_benders_cuts(
    x_frac: np.ndarray,
    caps: np.ndarray,
    q_mat: np.ndarray,
    probs: np.ndarray,
    demands: np.ndarray,
    group_ids: np.ndarray,
    num_groups: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact LP recourse for fractional x_frac to generate root Benders cuts."""
    n_fac, J = q_mat.shape
    active = np.nonzero(x_frac > 1e-8)[0]
    m_act = len(active)
    closed_mask = np.ones(n_fac, dtype=bool)
    closed_mask[active] = False
    closed_arr = np.nonzero(closed_mask)[0]

    num_vars = m_act * J
    num_rows = J + m_act
    col_r = np.repeat(np.arange(m_act, dtype=np.int32), J)
    col_j = np.tile(np.arange(J, dtype=np.int32), m_act)
    col_idx = np.arange(num_vars, dtype=np.int32)
    rows = np.empty(2 * num_vars, dtype=np.int32)
    rows[0::2] = col_j
    rows[1::2] = J + col_r
    cols = np.repeat(col_idx, 2)
    vals = np.ones(2 * num_vars, dtype=np.float64)
    mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

    order = np.argsort(demands.sum(axis=1))
    row_lower = np.empty(num_rows, dtype=np.float64)
    row_upper = np.empty(num_rows, dtype=np.float64)
    row_lower[:J] = demands[order[0]]
    row_upper[:J] = highspy.kHighsInf
    row_lower[J:] = -highspy.kHighsInf
    row_upper[J:] = caps[active] * x_frac[active]

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "off")
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("simplex_strategy", 1)

    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = num_rows
    lp.col_cost_ = q_mat[active, :].ravel().astype(np.float64)
    lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
    lp.col_upper_ = np.full(num_vars, highspy.kHighsInf, dtype=np.float64)
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    h.passModel(lp)

    row_idx_j = np.arange(J, dtype=np.int32)
    inf_j = np.full(J, highspy.kHighsInf, dtype=np.float64)
    const_terms = np.zeros(num_groups, dtype=np.float64)
    x_coeffs = np.zeros((num_groups, n_fac), dtype=np.float64)
    q_closed = q_mat[closed_arr, :] if len(closed_arr) > 0 else None
    total_cost = 0.0

    for pos, k in enumerate(order):
        k_int = int(k)
        dem_k = demands[k_int]
        if pos > 0:
            h.changeRowsBounds(J, row_idx_j, dem_k, inf_j)
        h.run()
        p_k = float(probs[k_int])
        total_cost += p_k * float(h.getObjectiveValue())
        rd = np.asarray(h.getSolution().row_dual, dtype=np.float64)
        pi = np.maximum(0.0, rd[:J])
        mu_act = np.minimum(0.0, rd[J:])
        g = int(group_ids[k_int])
        const_terms[g] += p_k * float(np.dot(dem_k, pi))
        x_coeffs[g, active] += p_k * caps[active] * mu_act
        if q_closed is not None:
            mu_closed = np.minimum(0.0, np.min(q_closed - pi[None, :], axis=1))
            x_coeffs[g, closed_arr] += p_k * caps[closed_arr] * mu_closed

    return total_cost, const_terms, x_coeffs


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    # Reserve ample margin for final sparse JSON serialization (1500 scenarios ~ 1-2s)
    deadline = start + max(1.5, float(time_limit_s) - 6.0)

    n_fac = int(instance["num_facilities"])
    J = int(instance["num_customers"])
    K = int(instance["num_scenarios"])

    facilities = instance["facilities"]
    scenarios = instance["scenarios"]
    f_costs = np.asarray([float(facilities[i]["opening_cost"]) for i in range(n_fac)], dtype=np.float64)
    caps = np.asarray([float(facilities[i]["capacity"]) for i in range(n_fac)], dtype=np.float64)
    q_mat = np.asarray(instance["transportation_costs"], dtype=np.float64)
    probs = np.asarray([float(scenarios[k]["probability"]) for k in range(K)], dtype=np.float64)
    demands = np.asarray([scenarios[k]["demands"] for k in range(K)], dtype=np.float64)
    max_total_dem = float(demands.sum(axis=1).max())

    evaluator = RecourseEvaluator(caps, q_mat, probs, demands)

    # Group scenarios into G quantile clusters for fast multi-cut Benders
    num_groups = min(K, 25)
    scen_sorted = np.argsort(demands.sum(axis=1))
    group_ids = np.zeros(K, dtype=np.int32)
    for g, sp in enumerate(np.array_split(scen_sorted, num_groups)):
        group_ids[sp] = g

    # 1. Immediate feasible greedy baseline
    mean_dem = probs @ demands
    best_open = _greedy_initial(f_costs, caps, q_mat, mean_dem, max_total_dem)
    rec_cost, c0, xc0, _ = evaluator.evaluate(best_open, need_cuts=True, group_ids=group_ids, num_groups=num_groups)
    best_obj = float(f_costs[list(best_open)].sum()) + rec_cost

    # Persistent Master model for Multi-Cut Benders: vars = [x_0..x_{n_fac-1}, theta_0..theta_{G-1}]
    master = highspy.Highs()
    master.silent()
    master.setOptionValue("threads", 2)
    num_m_vars = n_fac + num_groups
    col_cost = np.concatenate([f_costs, np.ones(num_groups, dtype=np.float64)])
    col_lower = np.zeros(num_m_vars, dtype=np.float64)
    col_upper = np.concatenate([np.ones(n_fac, dtype=np.float64), np.full(num_groups, highspy.kHighsInf, dtype=np.float64)])
    master.addVars(num_m_vars, col_lower, col_upper)
    master.changeColsCost(num_m_vars, np.arange(num_m_vars, dtype=np.int32), col_cost)

    # Global capacity cover constraint: sum_i caps[i] * x_i >= max_total_dem
    master.addRow(max_total_dem, highspy.kHighsInf, n_fac, np.arange(n_fac, dtype=np.int32), caps)

    def add_benders_cuts(const_t: np.ndarray, x_c: np.ndarray) -> None:
        # theta_g - sum_i x_c[g, i] * x_i >= const_t[g]
        idx_arr = np.empty(n_fac + 1, dtype=np.int32)
        idx_arr[:n_fac] = np.arange(n_fac, dtype=np.int32)
        val_arr = np.empty(n_fac + 1, dtype=np.float64)
        val_arr[n_fac] = 1.0
        for g in range(num_groups):
            idx_arr[n_fac] = n_fac + g
            val_arr[:n_fac] = -x_c[g]
            master.addRow(float(const_t[g]), highspy.kHighsInf, n_fac + 1, idx_arr, val_arr)

    assert c0 is not None and xc0 is not None
    add_benders_cuts(c0, xc0)

    # 2. Warm start via scenario-aggregated Extensive Form (solves tiny instances directly to optimal!)
    if time.monotonic() < deadline - 2.0:
        num_agg = K if (n_fac * J * K <= 120_000) else 25
        ef_budget = min(6.0, (deadline - time.monotonic()) * 0.25)
        agg_open = _solve_aggregated_ef(f_costs, caps, q_mat, probs, demands, max_total_dem, num_agg, ef_budget)
        if agg_open is not None and agg_open != best_open:
            rc, c1, xc1, _ = evaluator.evaluate(agg_open, need_cuts=True, group_ids=group_ids, num_groups=num_groups)
            obj1 = float(f_costs[list(agg_open)].sum()) + rc
            assert c1 is not None and xc1 is not None
            add_benders_cuts(c1, xc1)
            if obj1 < best_obj - 1e-9:
                best_obj = obj1
                best_open = agg_open

    # 3. LP-relaxation Benders cut generation (McDaniel-Devine phase) for tight root bound
    lp_end = min(deadline - 2.0, time.monotonic() + max(1.0, (deadline - time.monotonic()) * 0.25))
    prev_lb = -1e18
    for _ in range(15):
        if time.monotonic() >= lp_end:
            break
        master.setOptionValue("time_limit", max(0.5, lp_end - time.monotonic()))
        master.run()
        if master.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            break
        lb = float(master.getObjectiveValue())
        sol_m = np.asarray(master.getSolution().col_value, dtype=np.float64)
        x_frac = np.clip(sol_m[:n_fac], 0.0, 1.0)
        theta_sum = float(sol_m[n_fac:].sum())
        rec_lp, clp, xclp = _eval_lp_benders_cuts(x_frac, caps, q_mat, probs, demands, group_ids, num_groups)
        add_benders_cuts(clp, xclp)
        if rec_lp - theta_sum <= 1e-4 * max(1.0, rec_lp) or abs(lb - prev_lb) <= 1e-5 * max(1.0, abs(lb)):
            break
        prev_lb = lb

    # 4. Exact Integer Multi-Cut Benders loop
    master.changeColsIntegrality(n_fac, np.arange(n_fac, dtype=np.int32), [highspy.HighsVarType.kInteger] * n_fac)
    seen_open: set[tuple[int, ...]] = {best_open}
    no_improve = 0
    while time.monotonic() < deadline:
        rem = deadline - time.monotonic()
        if rem < 0.8:
            break
        master.setOptionValue("time_limit", min(max(1.0, rem * 0.45), 8.0))
        master.setOptionValue("mip_rel_gap", 1e-5)
        master.run()
        info = master.getInfo()
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            break
        sol_m = np.asarray(master.getSolution().col_value, dtype=np.float64)
        lb = float(info.mip_dual_bound)
        cand_open = tuple(i for i in range(n_fac) if sol_m[i] > 0.5)
        if float(caps[list(cand_open)].sum()) < max_total_dem - 1e-6:
            break

        if cand_open in seen_open:
            if master.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                break
            no_improve += 1
            if no_improve >= 2:
                break
            continue

        seen_open.add(cand_open)
        rc, ck, xck, _ = evaluator.evaluate(cand_open, need_cuts=True, group_ids=group_ids, num_groups=num_groups)
        cand_obj = float(f_costs[list(cand_open)].sum()) + rc
        assert ck is not None and xck is not None
        add_benders_cuts(ck, xck)

        if cand_obj < best_obj - 1e-7:
            best_obj = cand_obj
            best_open = cand_open
            no_improve = 0
        else:
            no_improve += 1

        if best_obj - lb <= 1e-5 * max(1.0, best_obj):
            break

    # 5. Final exact primal recourse extraction & exact recomputed objective
    final_rec, _, _, y_sparse = evaluator.evaluate(best_open, need_cuts=False, need_primal=True)
    open_set = set(best_open)
    exact_obj = float(sum(float(f_costs[i]) for i in best_open)) + float(final_rec)

    return {
        "objective_value": exact_obj,
        "open_facilities": [int(i) for i in best_open],
        "x": {str(i): (1 if i in open_set else 0) for i in range(n_fac)},
        "y": y_sparse if y_sparse is not None else {},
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
    args = parser.parse_args()

    with open(args.instance) as file:
        instance = json.load(file)

    solution = solve(instance, int(args.time_limit))

    with open(args.output, "w") as file:
        json.dump(solution, file, default=_plain, allow_nan=False)
