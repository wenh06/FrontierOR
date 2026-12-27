"""Solver for Origin-Destination Integer Multicommodity Flow (ODIMCF) — Barnhart et al. (2000).

Strategy:
1. Per-commodity capacity & reachability graph pruning.
2. Fast multi-order greedy + congestion-weighted rerouting baseline (guaranteed anytime feasible).
3. Exact pruned Node-Arc MIP in HiGHS for small/medium pruned sizes; LP column-generation pricing
   + Path-Formulation MIP in HiGHS for large instances, followed by residual greedy polishing.
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict, deque

import highspy
import numpy as np
from scipy.sparse import csc_matrix


def _build_adj(arcs: list[dict]) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    out_adj: dict[int, list[int]] = defaultdict(list)
    in_adj: dict[int, list[int]] = defaultdict(list)
    for idx, arc in enumerate(arcs):
        out_adj[arc["from_node"]].append(idx)
        in_adj[arc["to_node"]].append(idx)
    return out_adj, in_adj


def _prune_arcs_for_commodity(
    origin: int,
    dest: int,
    demand: int,
    arcs: list[dict],
    out_adj: dict[int, list[int]],
    in_adj: dict[int, list[int]],
) -> list[int]:
    if origin == dest:
        return []

    fwd: set[int] = {origin}
    q = deque([origin])
    while q:
        u = q.popleft()
        for idx in out_adj.get(u, ()):
            arc = arcs[idx]
            if arc["capacity"] >= demand:
                v = arc["to_node"]
                if v not in fwd:
                    fwd.add(v)
                    q.append(v)
    if dest not in fwd:
        return []

    bwd: set[int] = {dest}
    q = deque([dest])
    while q:
        v = q.popleft()
        for idx in in_adj.get(v, ()):
            arc = arcs[idx]
            if arc["capacity"] >= demand:
                u = arc["from_node"]
                if u in fwd and u not in bwd:
                    bwd.add(u)
                    q.append(u)

    valid = []
    for u in bwd:
        for idx in out_adj.get(u, ()):
            arc = arcs[idx]
            if arc["capacity"] >= demand and arc["to_node"] in bwd:
                valid.append(idx)
    return valid


def _shortest_path(
    origin: int,
    dest: int,
    demand: int,
    arcs: list[dict],
    out_adj: dict[int, list[int]],
    rem_cap: list[int],
    arc_weights: list[float],
    max_weight: float | None = None,
) -> tuple[float, list[int]] | None:
    dist: dict[int, float] = {origin: 0.0}
    prev: dict[int, tuple[int, int]] = {}
    heap: list[tuple[float, int]] = [(0.0, origin)]
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist.get(u, float("inf")) + 1e-12:
            continue
        if max_weight is not None and d_u >= max_weight - 1e-12:
            return None
        if u == dest:
            path: list[int] = []
            cur = dest
            while cur != origin:
                p_node, a_idx = prev[cur]
                path.append(a_idx)
                cur = p_node
            path.reverse()
            return d_u, path
        for idx in out_adj.get(u, ()):
            if rem_cap[idx] < demand:
                continue
            w = arc_weights[idx]
            nd = d_u + w
            if max_weight is not None and nd >= max_weight - 1e-12:
                continue
            v = arcs[idx]["to_node"]
            if nd < dist.get(v, float("inf")) - 1e-12:
                dist[v] = nd
                prev[v] = (u, idx)
                heapq.heappush(heap, (nd, v))
    return None


def _eval_solution(commodities: list[dict], arcs: list[dict], paths: list[list[int] | None]) -> float:
    total = 0.0
    for comm, path in zip(commodities, paths, strict=False):
        dem = float(comm["demand"])
        if path is None:
            total += float(comm["artificial_arc_cost"]) * dem
        else:
            total += sum(float(arcs[idx]["cost"]) for idx in path) * dem
    return total


def _greedy_route(
    commodities: list[dict],
    arcs: list[dict],
    out_adj: dict[int, list[int]],
    order: list[int],
    arc_penalties: list[float],
) -> tuple[float, list[list[int] | None], list[int]]:
    rem_cap = [int(a["capacity"]) for a in arcs]
    paths: list[list[int] | None] = [None] * len(commodities)
    for k in order:
        comm = commodities[k]
        dem = int(comm["demand"])
        art_cost = float(comm["artificial_arc_cost"])
        if art_cost <= 0:
            continue
        weights = [float(arcs[i]["cost"]) + arc_penalties[i] / max(rem_cap[i], 1) for i in range(len(arcs))]
        res = _shortest_path(comm["origin"], comm["destination"], dem, arcs, out_adj, rem_cap, weights)
        if res is not None:
            _, p = res
            real_cost = sum(float(arcs[idx]["cost"]) for idx in p)
            if real_cost < art_cost - 1e-12:
                paths[k] = p
                for idx in p:
                    rem_cap[idx] -= dem
    return _eval_solution(commodities, arcs, paths), paths, rem_cap


def _extract_simple_path(origin: int, dest: int, used_arc_indices: list[int], arcs: list[dict]) -> list[int] | None:
    adj: dict[int, list[int]] = defaultdict(list)
    for idx in used_arc_indices:
        adj[arcs[idx]["from_node"]].append(idx)
    q = deque([origin])
    prev: dict[int, tuple[int, int]] = {}
    visited = {origin}
    while q:
        u = q.popleft()
        if u == dest:
            path = []
            cur = dest
            while cur != origin:
                p_node, a_idx = prev[cur]
                path.append(a_idx)
                cur = p_node
            path.reverse()
            return path
        for idx in adj.get(u, ()):
            v = arcs[idx]["to_node"]
            if v not in visited:
                visited.add(v)
                prev[v] = (u, idx)
                q.append(v)
    return None


def _polish_residual(
    commodities: list[dict],
    arcs: list[dict],
    out_adj: dict[int, list[int]],
    paths: list[list[int] | None],
) -> tuple[float, list[list[int] | None]]:
    rem_cap = [int(a["capacity"]) for a in arcs]
    for k, p in enumerate(paths):
        if p is not None:
            dem = int(commodities[k]["demand"])
            for idx in p:
                rem_cap[idx] -= dem

    rejected = [k for k, p in enumerate(paths) if p is None]
    rejected.sort(key=lambda k: float(commodities[k]["artificial_arc_cost"]) * commodities[k]["demand"], reverse=True)
    weights = [float(a["cost"]) + 1e-6 for a in arcs]
    new_paths = list(paths)
    for k in rejected:
        comm = commodities[k]
        dem = int(comm["demand"])
        art_cost = float(comm["artificial_arc_cost"])
        if art_cost <= 0:
            continue
        res = _shortest_path(comm["origin"], comm["destination"], dem, arcs, out_adj, rem_cap, weights)
        if res is not None:
            _, p = res
            if sum(float(arcs[idx]["cost"]) for idx in p) < art_cost - 1e-12:
                new_paths[k] = p
                for idx in p:
                    rem_cap[idx] -= dem
    return _eval_solution(commodities, arcs, new_paths), new_paths


def _solve_node_arc_mip(
    commodities: list[dict],
    arcs: list[dict],
    valid_arcs: list[list[int]],
    time_budget: float,
) -> list[list[int] | None] | None:
    if time_budget <= 0.5:
        return None
    num_comms = len(commodities)
    num_arcs = len(arcs)

    # Variable layout: for each routable commodity k, binary x_{k,a} for a in valid_arcs[k],
    # plus binary r_k (1 if rejected).
    col_costs: list[float] = []
    var_offsets: list[tuple[int, int]] = []  # (start_arc_var, reject_var_idx)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    row_lower: list[float] = [0.0] * num_arcs
    row_upper: list[float] = [float(a["capacity"]) for a in arcs]
    next_row = num_arcs

    routable = [k for k in range(num_comms) if valid_arcs[k]]
    for k in routable:
        comm = commodities[k]
        dem = float(comm["demand"])
        origin = comm["origin"]
        dest = comm["destination"]
        k_arcs = valid_arcs[k]

        nodes_k = {origin, dest}
        for idx in k_arcs:
            nodes_k.add(arcs[idx]["from_node"])
            nodes_k.add(arcs[idx]["to_node"])
        node_to_row = {}
        for nd in nodes_k:
            node_to_row[nd] = next_row
            b_val = 1.0 if nd == origin else (-1.0 if nd == dest else 0.0)
            row_lower.append(b_val)
            row_upper.append(b_val)
            next_row += 1

        start_var = len(col_costs)
        for idx in k_arcs:
            v_idx = len(col_costs)
            col_costs.append(float(arcs[idx]["cost"]) * dem)
            # Capacity constraint
            rows.append(idx)
            cols.append(v_idx)
            vals.append(dem)
            # Flow conservation (+1 at from_node, -1 at to_node)
            rows.append(node_to_row[arcs[idx]["from_node"]])
            cols.append(v_idx)
            vals.append(1.0)
            rows.append(node_to_row[arcs[idx]["to_node"]])
            cols.append(v_idx)
            vals.append(-1.0)

        rej_var = len(col_costs)
        col_costs.append(float(comm["artificial_arc_cost"]) * dem)
        # Artificial arc carries +1 at origin, -1 at dest
        rows.append(node_to_row[origin])
        cols.append(rej_var)
        vals.append(1.0)
        rows.append(node_to_row[dest])
        cols.append(rej_var)
        vals.append(-1.0)
        var_offsets.append((start_var, rej_var))

    num_vars = len(col_costs)
    if num_vars == 0:
        return [None] * num_comms

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", max(0.5, time_budget))
    h.setOptionValue("mip_rel_gap", 1e-6)

    mat = csc_matrix((vals, (rows, cols)), shape=(next_row, num_vars), dtype=np.float64)
    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = next_row
    lp.col_cost_ = np.asarray(col_costs, dtype=np.float64)
    lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
    lp.col_upper_ = np.ones(num_vars, dtype=np.float64)
    lp.row_lower_ = np.asarray(row_lower, dtype=np.float64)
    lp.row_upper_ = np.asarray(row_upper, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * num_vars
    h.passModel(lp)
    h.run()

    sol = h.getSolution()
    if len(sol.col_value) != num_vars:
        return None
    col_val = sol.col_value
    info = h.getInfo()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
        return None

    paths: list[list[int] | None] = [None] * num_comms
    for pos, k in enumerate(routable):
        start_var, rej_var = var_offsets[pos]
        if col_val[rej_var] > 0.5:
            paths[k] = None
            continue
        k_arcs = valid_arcs[k]
        used = [k_arcs[j] for j in range(len(k_arcs)) if col_val[start_var + j] > 0.5]
        simple = _extract_simple_path(commodities[k]["origin"], commodities[k]["destination"], used, arcs)
        if simple is None:
            return None
        paths[k] = simple
    return paths


def _solve_path_cg_mip(
    commodities: list[dict],
    arcs: list[dict],
    out_adj: dict[int, list[int]],
    seed_paths: list[list[list[int]]],
    deadline: float,
) -> list[list[int] | None] | None:
    num_comms = len(commodities)
    num_arcs = len(arcs)
    caps = [int(a["capacity"]) for a in arcs]
    base_costs = [float(a["cost"]) for a in arcs]

    # Deduplicate candidate paths per commodity
    cand_paths: list[list[tuple[int, ...]]] = []
    cand_sets: list[set[tuple[int, ...]]] = []
    for k in range(num_comms):
        pset: set[tuple[int, ...]] = set()
        plist: list[tuple[int, ...]] = []
        for p in seed_paths[k]:
            t = tuple(p)
            if t and t not in pset:
                pset.add(t)
                plist.append(t)
        cand_paths.append(plist)
        cand_sets.append(pset)

    # Seed each commodity with shortest physical hop/cost path if not present
    unit_w = [base_costs[i] + 1e-4 for i in range(num_arcs)]
    for k, comm in enumerate(commodities):
        res = _shortest_path(comm["origin"], comm["destination"], int(comm["demand"]), arcs, out_adj, caps, unit_w)
        if res is not None:
            t = tuple(res[1])
            if t not in cand_sets[k]:
                cand_sets[k].add(t)
                cand_paths[k].append(t)

    # LP Column Generation pricing rounds (up to 6 rounds or 40% of remaining time)
    cg_end = time.monotonic() + max(1.0, (deadline - time.monotonic()) * 0.35)
    for _ in range(6):
        if time.monotonic() >= cg_end:
            break
        # Build LP: maximize savings = sum_{k,p} (art_k - cost_p)*d_k * y_{k,p}
        # s.t. sum_{k,p: a in p} d_k * y_{k,p} <= cap_a  (rows 0..num_arcs-1)
        #      sum_p y_{k,p} <= 1                        (rows num_arcs..num_arcs+num_comms-1)
        col_costs: list[float] = []
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for k, plist in enumerate(cand_paths):
            comm = commodities[k]
            dem = float(comm["demand"])
            art = float(comm["artificial_arc_cost"])
            for p in plist:
                p_cost = sum(base_costs[a] for a in p)
                saving = (art - p_cost) * dem
                if saving <= 0:
                    continue
                v_idx = len(col_costs)
                col_costs.append(-saving)  # minimize negative saving
                rows.append(num_arcs + k)
                cols.append(v_idx)
                vals.append(1.0)
                for a in p:
                    rows.append(a)
                    cols.append(v_idx)
                    vals.append(dem)

        num_vars = len(col_costs)
        if num_vars == 0:
            break
        num_rows = num_arcs + num_comms
        mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

        h = highspy.Highs()
        h.silent()
        h.setOptionValue("threads", 2)
        h.setOptionValue("time_limit", max(0.5, cg_end - time.monotonic()))
        lp = highspy.HighsLp()
        lp.num_col_ = num_vars
        lp.num_row_ = num_rows
        lp.col_cost_ = np.asarray(col_costs, dtype=np.float64)
        lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
        lp.col_upper_ = np.ones(num_vars, dtype=np.float64)
        lp.row_lower_ = np.full(num_rows, -highspy.kHighsInf, dtype=np.float64)
        lp.row_upper_ = np.asarray([float(c) for c in caps] + [1.0] * num_comms, dtype=np.float64)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
        lp.a_matrix_.index_ = mat.indices.astype(np.int32)
        lp.a_matrix_.value_ = mat.data
        h.passModel(lp)
        h.run()

        sol = h.getSolution()
        if len(sol.row_dual) != num_rows:
            break
        # For <= constraints in minimization, row_dual <= 0, so shadow price pi = -row_dual >= 0
        arc_duals = [max(0.0, -float(sol.row_dual[a])) for a in range(num_arcs)]
        comm_duals = [max(0.0, -float(sol.row_dual[num_arcs + k])) for k in range(num_comms)]

        added = 0
        # Price in negative reduced cost paths:
        # rc = -(art - sum(base_costs[a]))*d_k + sum(arc_duals[a]*d_k) + comm_duals[k] < 0
        # <=> sum((base_costs[a] + arc_duals[a])) < art - comm_duals[k] / d_k
        price_w = [base_costs[a] + arc_duals[a] for a in range(num_arcs)]
        for k, comm in enumerate(commodities):
            if time.monotonic() >= cg_end:
                break
            dem = int(comm["demand"])
            thresh = float(comm["artificial_arc_cost"]) - comm_duals[k] / max(dem, 1) - 1e-6
            if thresh <= 0:
                continue
            res = _shortest_path(comm["origin"], comm["destination"], dem, arcs, out_adj, caps, price_w, max_weight=thresh)
            if res is not None:
                t = tuple(res[1])
                if t not in cand_sets[k]:
                    cand_sets[k].add(t)
                    cand_paths[k].append(t)
                    added += 1
        if added == 0:
            break

    # Solve restricted integer Path-MIP in HiGHS
    rem = deadline - time.monotonic()
    if rem <= 0.5:
        return None
    col_costs = []
    var_meta: list[tuple[int, tuple[int, ...]]] = []
    rows = []
    cols = []
    vals = []
    for k, plist in enumerate(cand_paths):
        comm = commodities[k]
        dem = float(comm["demand"])
        art = float(comm["artificial_arc_cost"])
        for p in plist:
            p_cost = sum(base_costs[a] for a in p)
            saving = (art - p_cost) * dem
            if saving <= 0:
                continue
            v_idx = len(col_costs)
            col_costs.append(-saving)
            var_meta.append((k, p))
            rows.append(num_arcs + k)
            cols.append(v_idx)
            vals.append(1.0)
            for a in p:
                rows.append(a)
                cols.append(v_idx)
                vals.append(dem)

    num_vars = len(col_costs)
    if num_vars == 0:
        return [None] * num_comms
    num_rows = num_arcs + num_comms
    mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", max(0.5, rem))
    h.setOptionValue("mip_rel_gap", 1e-5)
    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = num_rows
    lp.col_cost_ = np.asarray(col_costs, dtype=np.float64)
    lp.col_lower_ = np.zeros(num_vars, dtype=np.float64)
    lp.col_upper_ = np.ones(num_vars, dtype=np.float64)
    lp.row_lower_ = np.full(num_rows, -highspy.kHighsInf, dtype=np.float64)
    lp.row_upper_ = np.asarray([float(c) for c in caps] + [1.0] * num_comms, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * num_vars
    h.passModel(lp)
    h.run()

    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != num_vars:
        return None
    paths: list[list[int] | None] = [None] * num_comms
    for v_idx, val in enumerate(sol.col_value):
        if val > 0.5:
            k, p = var_meta[v_idx]
            paths[k] = list(p)
    return paths


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.0, float(time_limit_s) - 3.5)

    arcs = instance["network"]["arcs"]
    commodities = instance["commodities"]["commodity_list"]
    num_comms = len(commodities)
    num_arcs = len(arcs)
    out_adj, in_adj = _build_adj(arcs)

    # 1. Fast anytime feasible multi-order greedy baseline
    orders = [
        sorted(range(num_comms), key=lambda k: commodities[k]["artificial_arc_cost"] * commodities[k]["demand"], reverse=True),
        sorted(range(num_comms), key=lambda k: commodities[k]["artificial_arc_cost"], reverse=True),
        sorted(
            range(num_comms),
            key=lambda k: (commodities[k]["artificial_arc_cost"], -commodities[k]["demand"]),
            reverse=True,
        ),
        sorted(range(num_comms), key=lambda k: commodities[k]["demand"]),
    ]

    best_paths: list[list[int] | None] = [None] * num_comms
    best_obj = _eval_solution(commodities, arcs, best_paths)
    seed_paths: list[list[list[int]]] = [[] for _ in range(num_comms)]
    penalties = [1.0] * num_arcs

    for order in orders:
        if time.monotonic() >= deadline:
            break
        obj, paths, rem_cap = _greedy_route(commodities, arcs, out_adj, order, penalties)
        for k, p in enumerate(paths):
            if p is not None:
                seed_paths[k].append(p)
        if obj < best_obj - 1e-9:
            best_obj = obj
            best_paths = paths
        # Increase penalties on saturated arcs to diversify next pass
        for i in range(num_arcs):
            if rem_cap[i] < max(1, arcs[i]["capacity"] // 5):
                penalties[i] *= 1.5

    # 2. Prune graph per commodity to choose exact Node-Arc MIP vs CG Path-MIP
    valid_arcs: list[list[int]] = []
    total_arc_vars = 0
    for comm in commodities:
        va = _prune_arcs_for_commodity(comm["origin"], comm["destination"], int(comm["demand"]), arcs, out_adj, in_adj)
        valid_arcs.append(va)
        total_arc_vars += len(va)

    rem = deadline - time.monotonic()
    if rem > 1.0:
        if total_arc_vars <= 45_000:
            mip_paths = _solve_node_arc_mip(commodities, arcs, valid_arcs, rem)
        else:
            mip_paths = _solve_path_cg_mip(commodities, arcs, out_adj, seed_paths, deadline)
        if mip_paths is not None:
            mip_obj, mip_paths = _polish_residual(commodities, arcs, out_adj, mip_paths)
            if mip_obj < best_obj - 1e-9:
                best_obj = mip_obj
                best_paths = mip_paths

    # Format output strictly matching schema & checker
    out_comms = []
    for comm, p in zip(commodities, best_paths, strict=False):
        if p is None:
            out_comms.append({"commodity_id": int(comm["commodity_id"]), "rejected": True, "path_arcs": []})
        else:
            out_comms.append(
                {
                    "commodity_id": int(comm["commodity_id"]),
                    "rejected": False,
                    "path_arcs": [
                        {
                            "from": int(arcs[idx]["from_node"]),
                            "to": int(arcs[idx]["to_node"]),
                            "arc_id": int(arcs[idx]["arc_id"]),
                        }
                        for idx in p
                    ],
                }
            )
    exact_obj = _eval_solution(commodities, arcs, best_paths)
    return {"objective_value": float(exact_obj), "commodities": out_comms}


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
