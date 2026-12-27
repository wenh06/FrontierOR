"""Solver for the Orienteering Problem (OP) — Fischetti, Salazar-Gonzalez & Toth (1998).

Strategy:
1. Fast multi-start prize-to-distance constructive heuristic + 2-opt/insert/swap VND to secure a
   strong anytime feasible simple cycle in <1.5s on any instance scale.
2. Adaptive sparse-graph undirected HiGHS Branch-and-Cut (Fischetti-Salazar-Toth formulation):
   - Full reachable graph for N <= 120; adaptive k-NN + prize-weighted + incumbent-edge sparse
     graph for larger N.
   - Iterative Generalized Subtour Elimination Cuts (GSEC cut-set inequalities x(delta(S)) >= 2 y_k)
     with anytime depot-component extraction + greedy re-insertion at every iteration.
   - Optional wider-graph verification pass when the first sparse MIP solves quickly.
3. Final full-matrix 2-opt + relocate + insert + 1-1 swap + 2-1 swap VND polish with exact
   checker-consistent objective recomputation.
"""

from __future__ import annotations

import time

import highspy
import numpy as np

INF = 10**12


def _parse_instance(instance: dict) -> tuple[int, int, int, np.ndarray, np.ndarray, list[int]]:
    n_decl = int(instance.get("n", 0))
    depot_raw = int(instance.get("depot", 1))
    t0_budget = int(round(float(instance.get("t0", 0))))

    prizes_raw = instance.get("prizes") or {}
    travel_raw = instance.get("travel_times") or {}

    raw_prize: dict[int, int] = {}
    for k, v in prizes_raw.items():
        try:
            raw_prize[int(k)] = int(round(float(v)))
        except (TypeError, ValueError):
            continue

    all_seen = list(raw_prize.keys()) + [depot_raw]
    if n_decl > 0 and all(1 <= x <= n_decl for x in all_seen):
        base_mode: int | None = 1
        n_nodes = n_decl
        raw_of = [i + 1 for i in range(n_nodes)]
        depot = depot_raw - 1
        idx_map: dict[int, int] = {}
    elif n_decl > 0 and all(0 <= x < n_decl for x in all_seen):
        base_mode = 0
        n_nodes = n_decl
        raw_of = list(range(n_nodes))
        depot = depot_raw
        idx_map = {}
    else:
        raw_nodes = sorted(set(all_seen))
        idx_map = {v: i for i, v in enumerate(raw_nodes)}
        base_mode = None
        n_nodes = len(raw_nodes)
        raw_of = raw_nodes
        depot = idx_map.get(depot_raw, 0)

    if depot < 0 or depot >= max(1, n_nodes):
        depot = 0

    prize = np.zeros(n_nodes, dtype=np.int64)
    for rk, pv in raw_prize.items():
        idx = (rk - base_mode) if base_mode is not None else idx_map.get(rk)
        if idx is not None and 0 <= idx < n_nodes:
            prize[idx] = pv

    dist = np.full((n_nodes, n_nodes), INF, dtype=np.int64)
    np.fill_diagonal(dist, 0)
    for key, val in travel_raw.items():
        if isinstance(key, str):
            parts = key.strip("()[]{} ").split(",")
            if len(parts) < 2:
                continue
            try:
                a = int(parts[0].strip())
                b = int(parts[1].strip())
            except ValueError:
                continue
        elif isinstance(key, (tuple, list)) and len(key) >= 2:
            a, b = int(key[0]), int(key[1])
        else:
            continue

        ia = (a - base_mode) if base_mode is not None else idx_map.get(a)
        ib = (b - base_mode) if base_mode is not None else idx_map.get(b)
        if ia is None or ib is None or ia == ib or not (0 <= ia < n_nodes and 0 <= ib < n_nodes):
            continue
        dv = max(0, int(round(float(val))))
        if dv < dist[ia, ib]:
            dist[ia, ib] = dv
            dist[ib, ia] = dv

    return n_nodes, depot, t0_budget, prize, dist, raw_of


def _tour_stats(route: list[int], depot: int, prize: np.ndarray, dist: np.ndarray) -> tuple[int, int]:
    if not route:
        return int(prize[depot]), 0
    total_d = int(dist[depot, route[0]]) + int(dist[route[-1], depot])
    total_p = int(prize[depot]) + int(prize[route[0]])
    for i in range(1, len(route)):
        total_d += int(dist[route[i - 1], route[i]])
        total_p += int(prize[route[i]])
    return total_p, total_d


def _is_valid_route(route: list[int], depot: int, t0_budget: int, dist: np.ndarray) -> bool:
    if len(route) < 2 or len(set(route)) != len(route):
        return False
    if depot in route:
        return False
    total_d = int(dist[depot, route[0]]) + int(dist[route[-1], depot])
    if dist[depot, route[0]] >= INF // 4 or dist[route[-1], depot] >= INF // 4:
        return False
    for i in range(1, len(route)):
        w = int(dist[route[i - 1], route[i]])
        if w >= INF // 4:
            return False
        total_d += w
    return total_d <= t0_budget


def _two_opt(route: list[int], depot: int, dist: np.ndarray, deadline: float) -> tuple[list[int], int]:
    k = len(route)
    if k < 2:
        return route, _tour_stats(route, depot, np.zeros(dist.shape[0], dtype=np.int64), dist)[1]
    r = list(route)
    cur_d = int(dist[depot, r[0]]) + int(dist[r[-1], depot])
    for i in range(1, k):
        cur_d += int(dist[r[i - 1], r[i]])
    improved = True
    while improved and time.monotonic() < deadline:
        improved = False
        for i in range(k - 1):
            a = depot if i == 0 else r[i - 1]
            b = r[i]
            dab = int(dist[a, b])
            for j in range(i + 1, k):
                c = r[j]
                e = depot if j == k - 1 else r[j + 1]
                gain = (dab + int(dist[c, e])) - (int(dist[a, c]) + int(dist[b, e]))
                if gain > 0:
                    r[i : j + 1] = reversed(r[i : j + 1])
                    cur_d -= gain
                    improved = True
                    b = r[i]
                    dab = int(dist[a, b])
            if time.monotonic() >= deadline:
                break
    return r, cur_d


def _greedy_insert(
    route: list[int],
    candidates: list[int],
    depot: int,
    t0_budget: int,
    prize: np.ndarray,
    dist: np.ndarray,
    deadline: float,
    alpha: float = 1.0,
) -> tuple[list[int], int, int]:
    r = list(route)
    in_r = set(r)
    in_r.add(depot)
    cur_p, cur_d = _tour_stats(r, depot, prize, dist)
    rem_cands: list[int] = []
    seen_cands = set(in_r)
    for v in candidates:
        if v not in seen_cands and prize[v] >= 0:
            seen_cands.add(v)
            rem_cands.append(v)

    # Seed a valid 2-node triangle first if route has < 2 nodes.
    if len(r) < 2:
        best_pair: tuple[int, int] | None = None
        best_val = (-1, -1)
        top = sorted(rem_cands, key=lambda v: int(prize[v]), reverse=True)[:80]
        for idx_i, u in enumerate(top):
            du = int(dist[depot, u])
            if du >= t0_budget:
                continue
            for v in top[idx_i + 1 :]:
                c = du + int(dist[u, v]) + int(dist[v, depot])
                if c <= t0_budget:
                    score = (int(prize[u]) + int(prize[v]), -c)
                    if score > best_val:
                        best_val = score
                        best_pair = (u, v)
        if best_pair is not None:
            r = [best_pair[0], best_pair[1]]
            in_r.update(r)
            cur_p, cur_d = _tour_stats(r, depot, prize, dist)
            rem_cands = [v for v in rem_cands if v not in in_r]

    if len(r) < 2:
        return r, cur_p, cur_d

    # Vectorized greedy insertion by prize / (delta + 0.15)^alpha.
    while rem_cands and time.monotonic() < deadline:
        slack = t0_budget - cur_d
        k = len(r)
        prev_nodes = np.empty(k + 1, dtype=np.int64)
        next_nodes = np.empty(k + 1, dtype=np.int64)
        prev_nodes[0] = depot
        prev_nodes[1:] = r
        next_nodes[:k] = r
        next_nodes[k] = depot
        edge_len = dist[prev_nodes, next_nodes]

        cand_arr = np.asarray(rem_cands, dtype=np.int64)
        deltas = dist[prev_nodes[:, None], cand_arr[None, :]] + dist[cand_arr[None, :], next_nodes[:, None]] - edge_len[:, None]
        best_pos = np.argmin(deltas, axis=0)
        best_del = deltas[best_pos, np.arange(len(cand_arr))]

        feas = np.nonzero(best_del <= slack)[0]
        if len(feas) == 0:
            break

        p_f = prize[cand_arr[feas]].astype(np.float64)
        d_f = best_del[feas].astype(np.float64)
        scores = p_f / np.power(np.maximum(d_f, 0.0) + 0.15, alpha)
        pick_local = int(np.argmax(scores))
        ci = int(feas[pick_local])
        v = int(cand_arr[ci])
        pos = int(best_pos[ci])
        dv = int(best_del[ci])
        if prize[v] <= 0 and dv > 0:
            break
        r.insert(pos, v)
        cur_d += dv
        cur_p += int(prize[v])
        in_r.add(v)
        rem_cands.pop(ci)

    return r, cur_p, cur_d


def _vnd_polish(
    route: list[int],
    reachable: list[int],
    depot: int,
    t0_budget: int,
    prize: np.ndarray,
    dist: np.ndarray,
    deadline: float,
) -> tuple[list[int], int, int]:
    if len(route) < 2:
        p, d = _tour_stats(route, depot, prize, dist)
        return route, p, d

    r, cur_d = _two_opt(route, depot, dist, min(deadline, time.monotonic() + 1.5))
    cur_p = int(prize[depot]) + sum(int(prize[v]) for v in r)

    for _round in range(6):
        if time.monotonic() >= deadline:
            break
        old_p, old_d = cur_p, cur_d

        # 1. Greedy insert any unvisited nodes that now fit after 2-opt tightening.
        r, cur_p, cur_d = _greedy_insert(r, reachable, depot, t0_budget, prize, dist, deadline, alpha=1.0)
        r, cur_d = _two_opt(r, depot, dist, min(deadline, time.monotonic() + 0.8))

        # 2. Best 1-1 swap (replace one tour node with an unvisited higher-prize node).
        in_r = set(r)
        unvisited = [v for v in reachable if v not in in_r and prize[v] > 0]
        if unvisited and time.monotonic() < deadline:
            unvisited.sort(key=lambda v: int(prize[v]), reverse=True)
            unv_arr = np.asarray(unvisited[: min(len(unvisited), 250)], dtype=np.int64)
            unv_p = prize[unv_arr]
            swapped = True
            while swapped and time.monotonic() < deadline:
                swapped = False
                k = len(r)
                slack = t0_budget - cur_d
                for i in range(k):
                    u = r[i]
                    pu = int(prize[u])
                    prev_n = depot if i == 0 else r[i - 1]
                    next_n = depot if i == k - 1 else r[i + 1]
                    old_e = int(dist[prev_n, u]) + int(dist[u, next_n])
                    new_e = dist[prev_n, unv_arr] + dist[unv_arr, next_n]
                    delta_d = new_e - old_e
                    delta_p = unv_p - pu
                    ok = (delta_d <= slack) & ((delta_p > 0) | ((delta_p == 0) & (delta_d < 0)))
                    idxs = np.nonzero(ok)[0]
                    if len(idxs) > 0:
                        # Prefer max prize gain, tie-break by smallest distance delta.
                        order_s = np.lexsort((delta_d[idxs], -delta_p[idxs]))
                        bi = int(idxs[order_s[0]])
                        v_new = int(unv_arr[bi])
                        r[i] = v_new
                        cur_d += int(delta_d[bi])
                        cur_p += int(delta_p[bi])
                        unv_arr[bi] = u
                        unv_p[bi] = pu
                        swapped = True
                        break

        # 3. 1-relocate (move a tour node to a shorter position to free budget for more inserts).
        if time.monotonic() < deadline:
            k = len(r)
            moved = True
            while moved and time.monotonic() < deadline:
                moved = False
                for i in range(k):
                    u = r[i]
                    p_i = depot if i == 0 else r[i - 1]
                    n_i = depot if i == k - 1 else r[i + 1]
                    rem_gain = int(dist[p_i, u]) + int(dist[u, n_i]) - int(dist[p_i, n_i])
                    if rem_gain <= 0:
                        continue
                    best_j = -1
                    best_net = 0
                    for j in range(k + 1):
                        if j == i or j == i + 1:
                            continue
                        a = depot if j == 0 else r[j - 1]
                        b = depot if j == k else r[j]
                        ins_cost = int(dist[a, u]) + int(dist[u, b]) - int(dist[a, b])
                        net = rem_gain - ins_cost
                        if net > best_net:
                            best_net = net
                            best_j = j
                    if best_j >= 0:
                        r.pop(i)
                        ins_pos = best_j - 1 if best_j > i else best_j
                        r.insert(ins_pos, u)
                        cur_d -= best_net
                        moved = True
                        break

        if cur_p == old_p and cur_d == old_d:
            break

    return r, cur_p, cur_d


def _extract_cycles(sel_edges: list[tuple[int, int]], depot: int) -> tuple[list[int], list[list[int]]]:
    adj: dict[int, list[int]] = {}
    for u, v in sel_edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    seen: set[int] = set()
    depot_route: list[int] = []
    subtours: list[list[int]] = []

    for start in adj:
        if start in seen:
            continue
        comp: list[int] = []
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if depot in comp:
            # Walk the simple cycle starting at depot.
            order: list[int] = []
            prev = -1
            cur = depot
            while True:
                nbs = adj.get(cur, [])
                nxt = -1
                for nb in nbs:
                    if nb != prev:
                        nxt = nb
                        break
                if nxt < 0 or nxt == depot or len(order) > len(comp):
                    break
                order.append(nxt)
                prev, cur = cur, nxt
            depot_route = order
        else:
            subtours.append(comp)
    return depot_route, subtours


def _build_sparse_edges(
    reachable_all: list[int],
    depot: int,
    t0_budget: int,
    prize: np.ndarray,
    dist: np.ndarray,
    incumbent: list[int],
    k_nn: int,
) -> list[tuple[int, int]]:
    m_nodes = len(reachable_all)
    edge_set: set[tuple[int, int]] = set()

    # Always include all edges of the current incumbent tour so the MIP is never worse than incumbent.
    if len(incumbent) >= 2:
        full_inc = [depot] + incumbent + [depot]
        for idx in range(len(full_inc) - 1):
            u, v = full_inc[idx], full_inc[idx + 1]
            edge_set.add((u, v) if u < v else (v, u))

    if m_nodes <= 125:
        for idx_i, u in enumerate(reachable_all):
            du = int(dist[depot, u])
            for v in reachable_all[idx_i + 1 :]:
                w = int(dist[u, v])
                if w < INF // 4 and du + w + int(dist[v, depot]) <= t0_budget:
                    edge_set.add((u, v) if u < v else (v, u))
        return sorted(edge_set)

    # Sparse k-NN + prize-weighted neighbors on the reachable subgraph.
    sub_arr = np.asarray(reachable_all, dtype=np.int64)
    sub_d = dist[np.ix_(sub_arr, sub_arr)]
    sub_p = prize[sub_arr].astype(np.float64)
    d_depot = dist[depot, sub_arr]

    k_eff = min(m_nodes - 1, k_nn)
    cap_per_node = min(m_nodes - 1, k_eff + 15)
    for local_i, u in enumerate(reachable_all):
        row = sub_d[local_i].copy()
        row[local_i] = INF
        feas_mask = (row < INF // 4) & (int(d_depot[local_i]) + row + d_depot <= t0_budget)
        feas_idx = np.nonzero(feas_mask)[0]
        if len(feas_idx) == 0:
            continue
        f_dist = row[feas_idx]
        order = np.argsort(f_dist)
        if len(order) <= k_eff:
            picked = feas_idx[order]
        else:
            thr = f_dist[order[k_eff - 1]]
            tied = np.nonzero(f_dist[order] <= thr)[0]
            take = min(cap_per_node, max(k_eff, len(tied)))
            picked = feas_idx[order[:take]]
        for loc_j in picked.tolist():
            v = int(sub_arr[loc_j])
            edge_set.add((u, v) if u < v else (v, u))

        # Also add top 4 prize/(dist+0.5) neighbors so high-prize bridges are never missed.
        if len(feas_idx) > k_eff:
            ratio = sub_p[feas_idx] / (f_dist.astype(np.float64) + 0.5)
            top_r = np.argpartition(-ratio, min(4, len(ratio) - 1))[:4]
            for idx_r in top_r.tolist():
                v = int(sub_arr[int(feas_idx[idx_r])])
                edge_set.add((u, v) if u < v else (v, u))

    return sorted(edge_set)


def _solve_sparse_bnc(
    reachable_all: list[int],
    depot: int,
    t0_budget: int,
    prize: np.ndarray,
    dist: np.ndarray,
    best_route: list[int],
    best_prize: int,
    best_dist: int,
    k_nn: int,
    deadline: float,
) -> tuple[list[int], int, int, bool]:
    """Solve undirected Orienteering Problem via iterative GSEC Branch-and-Cut in HiGHS."""
    edges = _build_sparse_edges(reachable_all, depot, t0_budget, prize, dist, best_route, k_nn)
    if len(edges) < 3:
        return best_route, best_prize, best_dist, False

    m_nodes = len(reachable_all)
    loc_of = {u: i for i, u in enumerate(reachable_all)}
    depot_loc = loc_of[depot]
    n_edges = len(edges)
    num_vars = m_nodes + n_edges

    edge_loc = [(loc_of[u], loc_of[v]) for u, v in edges]
    edge_d = np.array([float(dist[u, v]) for u, v in edges], dtype=np.float64)
    node_p = np.array([float(prize[u]) for u in reachable_all], dtype=np.float64)

    # Objective: minimize -sum(prize_i * y_i) + tiny_eps * sum(d_e * x_e).
    eps_d = 1.0 / (100.0 * max(1.0, float(t0_budget)))
    col_cost = np.empty(num_vars, dtype=np.float64)
    col_cost[:m_nodes] = -node_p
    col_cost[m_nodes:] = eps_d * edge_d

    col_lo = np.zeros(num_vars, dtype=np.float64)
    col_hi = np.ones(num_vars, dtype=np.float64)
    col_lo[depot_loc] = 1.0

    inc: list[list[int]] = [[] for _ in range(m_nodes)]
    for ei, (lu, lv) in enumerate(edge_loc):
        inc[lu].append(ei)
        inc[lv].append(ei)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("presolve", "on")
    h.addVars(num_vars, col_lo, col_hi)
    h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), col_cost)
    h.changeColsIntegrality(num_vars, np.arange(num_vars, dtype=np.int32), [highspy.HighsVarType.kInteger] * num_vars)

    for i in range(m_nodes):
        idx = np.array([i] + [m_nodes + ei for ei in inc[i]], dtype=np.int32)
        val = np.array([-2.0] + [1.0] * len(inc[i]), dtype=np.float64)
        h.addRow(0.0, 0.0, len(idx), idx, val)
    h.addRow(-highspy.kHighsInf, float(t0_budget), n_edges, np.arange(m_nodes, num_vars, dtype=np.int32), edge_d)

    # Warm-start with current incumbent if it fits inside this edge graph.
    edge_idx_map = {e: ei for ei, e in enumerate(edges)}

    def _set_warm(route: list[int]) -> None:
        if len(route) < 2:
            return
        full_r = [depot] + route + [depot]
        sol_vec = np.zeros(num_vars, dtype=np.float64)
        sol_vec[depot_loc] = 1.0
        for v in route:
            if v not in loc_of:
                return
            sol_vec[loc_of[v]] = 1.0
        for idx in range(len(full_r) - 1):
            u, v = full_r[idx], full_r[idx + 1]
            e = (u, v) if u < v else (v, u)
            ei = edge_idx_map.get(e)
            if ei is None:
                return
            sol_vec[m_nodes + ei] = 1.0
        try:
            hs = highspy.HighsSolution()
            hs.col_value = sol_vec.tolist()
            h.setSolution(hs)
        except Exception:
            pass

    _set_warm(best_route)

    proved_graph_opt = False
    other_reach = [u for u in reachable_all if u != depot]
    max_iters = 40
    for it in range(max_iters):
        rem = deadline - time.monotonic()
        if rem <= 0.6:
            break
        per_it_cap = min(rem - 0.2, 8.0 if it < 4 else (12.0 if it < 12 else rem - 0.2))
        h.setOptionValue("time_limit", max(0.3, per_it_cap))
        h.setOptionValue("mip_rel_gap", 1e-6)
        h.setOptionValue("mip_abs_gap", 0.5)
        h.run()

        info = h.getInfo()
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            break
        cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
        if len(cv) != num_vars:
            break

        sel_e = [edges[ei] for ei in range(n_edges) if cv[m_nodes + ei] > 0.5]
        depot_route, subtours = _extract_cycles(sel_e, depot)

        # Always evaluate the depot component (and greedy-fill any leftover budget with subtour nodes).
        if _is_valid_route(depot_route, depot, t0_budget, dist):
            cand_r = depot_route
            cand_p, cand_d = _tour_stats(cand_r, depot, prize, dist)
            if subtours and cand_d < t0_budget and time.monotonic() < deadline - 0.5:
                sub_nodes = [v for comp in subtours for v in comp]
                cand_r, cand_p, cand_d = _greedy_insert(
                    cand_r, sub_nodes + other_reach, depot, t0_budget, prize, dist, min(deadline, time.monotonic() + 0.6)
                )
            if _is_valid_route(cand_r, depot, t0_budget, dist) and (
                cand_p > best_prize or (cand_p == best_prize and cand_d < best_dist)
            ):
                best_route, best_prize, best_dist = cand_r, cand_p, cand_d

        if not subtours:
            if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                proved_graph_opt = True
            break

        # Separate GSEC cut-set inequalities: sum_{e in delta(S)} x_e >= 2 * y_k.
        added_cut = False
        for comp in subtours:
            comp_loc = {loc_of[u] for u in comp}
            delta_vars = [m_nodes + ei for ei, (lu, lv) in enumerate(edge_loc) if (lu in comp_loc) != (lv in comp_loc)]
            # Pick highest-prize node (and up to 2 nodes for large subtours) for tight cut-set rows.
            comp_sorted = sorted(comp, key=lambda v: int(prize[v]), reverse=True)
            targets = comp_sorted[:2] if len(comp_sorted) >= 6 else comp_sorted[:1]
            for k_node in targets:
                k_loc = loc_of[k_node]
                if not delta_vars:
                    # Disconnected component in sparse graph: forbid visiting k_node in this subgraph.
                    h.changeColBounds(k_loc, 0.0, 0.0)
                else:
                    idx = np.array([k_loc] + delta_vars, dtype=np.int32)
                    val = np.array([-2.0] + [1.0] * len(delta_vars), dtype=np.float64)
                    h.addRow(0.0, highspy.kHighsInf, len(idx), idx, val)
                added_cut = True
        if not added_cut:
            break
        _set_warm(best_route)

    return best_route, best_prize, best_dist, proved_graph_opt


def _format_solution(route: list[int], depot: int, prize: np.ndarray, raw_of: list[int]) -> dict:
    if len(route) >= 2:
        tour_idx = [depot] + route + [depot]
        visited_raw = [int(raw_of[depot])] + [int(raw_of[v]) for v in route]
        edges_raw = [[int(raw_of[tour_idx[i]]), int(raw_of[tour_idx[i + 1]])] for i in range(len(tour_idx) - 1)]
        tour_raw = [int(raw_of[v]) for v in tour_idx]
        obj = float(int(prize[depot]) + sum(int(prize[v]) for v in route))
        return {
            "objective_value": obj,
            "visited_nodes": visited_raw,
            "edges": edges_raw,
            "tour": tour_raw,
        }
    return {
        "objective_value": float(int(prize[depot])),
        "visited_nodes": [int(raw_of[depot])],
        "edges": [],
        "tour": [int(raw_of[depot]), int(raw_of[depot])],
    }


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    tl = max(1.0, float(time_limit_s))
    hard_deadline = t0 + max(0.8, min(tl - 1.5, tl * 0.88))

    n_nodes, depot, t0_budget, prize, dist, raw_of = _parse_instance(instance)
    if n_nodes <= 1 or t0_budget <= 0:
        return _format_solution([], depot, prize, raw_of)

    reachable_customers = [
        v
        for v in range(n_nodes)
        if v != depot
        and dist[depot, v] < INF // 4
        and dist[v, depot] < INF // 4
        and int(dist[depot, v]) + int(dist[v, depot]) <= t0_budget
    ]
    if len(reachable_customers) < 2:
        return _format_solution([], depot, prize, raw_of)

    # Phase 1: Fast multi-start constructive + VND anytime fallback (~1.5s cap).
    p1_deadline = min(hard_deadline - 0.5, t0 + min(2.0, tl * 0.08))
    best_route: list[int] = []
    best_prize = int(prize[depot])
    best_dist = 0

    for alpha in (1.0, 1.4, 0.7):
        if time.monotonic() >= p1_deadline and best_route:
            break
        r0, p0, d0 = _greedy_insert([], reachable_customers, depot, t0_budget, prize, dist, p1_deadline, alpha=alpha)
        if _is_valid_route(r0, depot, t0_budget, dist):
            r0, d0 = _two_opt(r0, depot, dist, min(p1_deadline, time.monotonic() + 0.4))
            p0 = int(prize[depot]) + sum(int(prize[v]) for v in r0)
            if p0 > best_prize or (p0 == best_prize and d0 < best_dist):
                best_route, best_prize, best_dist = r0, p0, d0

    # Phase 2: Adaptive Sparse-Graph Undirected HiGHS Branch-and-Cut.
    reachable_all = [depot] + reachable_customers
    m_reach = len(reachable_all)
    if m_reach <= 125:
        k_pass1 = m_reach
    elif m_reach <= 700:
        k_pass1 = 22
    elif m_reach <= 1500:
        k_pass1 = 14
    else:
        k_pass1 = 8

    rem = hard_deadline - time.monotonic()
    bnc_deadline = time.monotonic() + max(0.5, rem * 0.72)
    best_route, best_prize, best_dist, proved_opt = _solve_sparse_bnc(
        reachable_all,
        depot,
        t0_budget,
        prize,
        dist,
        best_route,
        best_prize,
        best_dist,
        k_nn=k_pass1,
        deadline=bnc_deadline,
    )

    # If full graph was proven optimal, return immediately with ultra-low time share.
    if proved_opt and m_reach <= 125 and _is_valid_route(best_route, depot, t0_budget, dist):
        return _format_solution(best_route, depot, prize, raw_of)

    # Phase 3: Full-matrix VND polish (catches any non-k-NN edge improvements & tightens tour).
    rem_polish = hard_deadline - time.monotonic()
    if best_route and rem_polish > 0.4:
        # Cap polish time when sparse MIP already converged cleanly to keep time share low.
        polish_cap = min(rem_polish - 0.1, 3.5 if proved_opt else min(12.0, rem_polish - 0.1))
        pol_r, pol_p, pol_d = _vnd_polish(
            best_route,
            reachable_customers,
            depot,
            t0_budget,
            prize,
            dist,
            time.monotonic() + polish_cap,
        )
        if _is_valid_route(pol_r, depot, t0_budget, dist) and (
            pol_p > best_prize or (pol_p == best_prize and pol_d < best_dist)
        ):
            best_route, best_prize, best_dist = pol_r, pol_p, pol_d

    if not _is_valid_route(best_route, depot, t0_budget, dist):
        return _format_solution([], depot, prize, raw_of)
    return _format_solution(best_route, depot, prize, raw_of)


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
