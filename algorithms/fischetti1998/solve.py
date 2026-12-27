"""Solver for the Orienteering Problem (OP) — Fischetti, Salazar Gonzalez & Toth (1998).

Strategy:
1. Exact Branch-and-Cut MIP via HiGHS (iterative GSEC subtour elimination) for small instances (n <= 65).
2. High-speed Iterated Local Search (ILS) with multi-start ratio construction, 2-opt, Or-opt,
   greedy insertion, 1-1 swap/replace, 1-2 drop-add, and segment-removal perturbation for medium/large n.
"""

from __future__ import annotations

import random
import time
from collections import deque

import highspy
import numpy as np
from scipy.sparse import csc_matrix


def _parse_instance(instance: dict) -> tuple[int, int, int, list[int], list[list[int]]]:
    n = int(instance["n"])
    depot = int(instance["depot"])
    t0 = int(instance["t0"])
    prizes = [0] * (n + 1)
    for k, v in instance["prizes"].items():
        prizes[int(k)] = int(v)
    prizes[depot] = 0

    # Parse "(i,j)" edge keys quickly
    dist = [[0] * (n + 1) for _ in range(n + 1)]
    for key, val in instance["travel_times"].items():
        s = key.strip()
        if s[0] == "(":
            s = s[1:-1]
        a_str, b_str = s.split(",")
        i, j = int(a_str), int(b_str)
        c = int(val)
        dist[i][j] = c
        dist[j][i] = c
    return n, depot, t0, prizes, dist


def _tour_length(tour: list[int], dist: list[list[int]]) -> int:
    total = 0
    m = len(tour)
    for idx in range(m):
        total += dist[tour[idx]][tour[(idx + 1) % m]]
    return total


def _two_opt(tour: list[int], dist: list[list[int]], cur_len: int) -> int:
    """In-place 2-opt preserving tour[0] == depot."""
    m = len(tour)
    if m <= 3:
        return cur_len
    improved = True
    while improved:
        improved = False
        for i in range(m - 2):
            a = tour[i]
            b = tour[i + 1]
            dab = dist[a][b]
            da = dist[a]
            db = dist[b]
            for j in range(i + 2, m):
                c = tour[j]
                d = tour[j + 1] if j + 1 < m else tour[0]
                if i == 0 and j == m - 1:
                    continue
                delta = da[c] + db[d] - dab - dist[c][d]
                if delta < 0:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    cur_len += delta
                    improved = True
                    b = tour[i + 1]
                    dab = dist[a][b]
                    db = dist[b]
    return cur_len


def _or_opt(tour: list[int], dist: list[list[int]], cur_len: int) -> int:
    """In-place 1-node and 2-node relocation preserving tour[0] == depot."""
    m = len(tour)
    if m <= 4:
        return cur_len
    improved = True
    while improved:
        improved = False
        for seg_len in (1, 2):
            m = len(tour)
            if m <= seg_len + 2:
                continue
            i = 1
            while i <= m - seg_len:
                prev_i = tour[i - 1]
                first = tour[i]
                last = tour[i + seg_len - 1]
                next_i = tour[i + seg_len] if i + seg_len < m else tour[0]
                rem_gain = dist[prev_i][first] + dist[last][next_i] - dist[prev_i][next_i]
                best_delta = 0
                best_pos = -1
                dfirst = dist[first]
                dlast = dist[last]
                for pos in range(m):
                    if i - 1 <= pos <= i + seg_len - 1:
                        continue
                    u = tour[pos]
                    v = tour[pos + 1] if pos + 1 < m else tour[0]
                    ins_cost = dfirst[u] + dlast[v] - dist[u][v]
                    delta = ins_cost - rem_gain
                    if delta < best_delta:
                        best_delta = delta
                        best_pos = pos
                if best_pos != -1:
                    seg = tour[i : i + seg_len]
                    del tour[i : i + seg_len]
                    if best_pos > i:
                        best_pos -= seg_len
                    tour[best_pos + 1 : best_pos + 1] = seg
                    cur_len += best_delta
                    improved = True
                    break
                i += 1
    return cur_len


def _greedy_insert(
    tour: list[int],
    in_tour: list[bool],
    candidates: list[int],
    prizes: list[int],
    dist: list[list[int]],
    t0: int,
    cur_len: int,
    cur_prize: int,
    power: float = 1.0,
    rng: random.Random | None = None,
    noise: float = 0.0,
) -> tuple[int, int]:
    """Repeatedly insert best unvisited node maximizing p^power / (delta + 0.5)."""
    while True:
        best_score = -1.0
        best_v = -1
        best_pos = -1
        best_delta = 0
        m = len(tour)
        slack = t0 - cur_len
        if slack < 0:
            break
        # Pre-extract edge lengths for fast scan
        edge_costs = [dist[tour[i]][tour[(i + 1) % m]] for i in range(m)]

        for v in candidates:
            if in_tour[v]:
                continue
            pv = prizes[v]
            if pv <= 0 and m >= 3:
                continue
            dv = dist[v]
            min_d = slack + 1
            bpos = -1
            for i in range(m):
                u = tour[i]
                w = tour[i + 1] if i + 1 < m else tour[0]
                delta = dv[u] + dv[w] - edge_costs[i]
                if delta < min_d:
                    min_d = delta
                    bpos = i
            if bpos != -1:
                sc = (pv**power) / (max(min_d, 0) + 0.5)
                if noise > 0.0 and rng is not None:
                    sc *= 1.0 + rng.uniform(-noise, noise)
                if sc > best_score:
                    best_score = sc
                    best_v = v
                    best_pos = bpos
                    best_delta = min_d
        if best_v == -1:
            break
        tour.insert(best_pos + 1, best_v)
        in_tour[best_v] = True
        cur_len += best_delta
        cur_prize += prizes[best_v]
    return cur_len, cur_prize


def _replace_one_for_one(
    tour: list[int],
    in_tour: list[bool],
    candidates: list[int],
    prizes: list[int],
    dist: list[list[int]],
    t0: int,
    cur_len: int,
    cur_prize: int,
) -> tuple[int, int, bool]:
    """Try replacing one visited non-depot node with one unvisited node for higher prize or shorter length."""
    improved_any = False
    m = len(tour)
    if m <= 3:
        return cur_len, cur_prize, False
    for idx in range(1, m):
        u = tour[idx]
        pu = prizes[u]
        prev_u = tour[idx - 1]
        next_u = tour[idx + 1] if idx + 1 < m else tour[0]
        base_rem = cur_len - dist[prev_u][u] - dist[u][next_u] + dist[prev_u][next_u]
        # Try placing candidate v in the same slot (fast O(1))
        best_v = -1
        best_dp = 0
        best_new_len = cur_len
        for v in candidates:
            if in_tour[v]:
                continue
            pv = prizes[v]
            if pv < pu:
                continue
            new_len = base_rem - dist[prev_u][next_u] + dist[prev_u][v] + dist[v][next_u]
            if new_len <= t0:
                dp = pv - pu
                if dp > best_dp or (dp == best_dp and new_len < best_new_len):
                    best_dp = dp
                    best_new_len = new_len
                    best_v = v
        if best_v != -1 and (best_dp > 0 or best_new_len < cur_len):
            in_tour[u] = False
            in_tour[best_v] = True
            tour[idx] = best_v
            cur_len = best_new_len
            cur_prize += best_dp
            improved_any = True
    return cur_len, cur_prize, improved_any


def _drop_one_add_best(
    tour: list[int],
    in_tour: list[bool],
    candidates: list[int],
    prizes: list[int],
    dist: list[list[int]],
    t0: int,
    cur_len: int,
    cur_prize: int,
) -> tuple[int, int, bool]:
    """Drop the lowest prize-per-saving node and try inserting better node(s) anywhere in the tour."""
    m = len(tour)
    if m <= 3:
        return cur_len, cur_prize, False
    # Rank tour nodes by low prize / large removal saving
    node_scores = []
    for idx in range(1, m):
        u = tour[idx]
        prev_u = tour[idx - 1]
        next_u = tour[idx + 1] if idx + 1 < m else tour[0]
        saving = dist[prev_u][u] + dist[u][next_u] - dist[prev_u][next_u]
        node_scores.append((prizes[u] / (max(saving, 0) + 0.5), idx))
    node_scores.sort()

    for _, idx in node_scores[: min(15, len(node_scores))]:
        u = tour[idx]
        pu = prizes[u]
        prev_u = tour[idx - 1]
        next_u = tour[idx + 1] if idx + 1 < m else tour[0]
        new_len = cur_len - dist[prev_u][u] - dist[u][next_u] + dist[prev_u][next_u]
        if new_len > t0:
            continue
        trial_tour = tour[:idx] + tour[idx + 1 :]
        trial_in = list(in_tour)
        trial_in[u] = False
        trial_len, trial_prize = _greedy_insert(trial_tour, trial_in, candidates, prizes, dist, t0, new_len, cur_prize - pu)
        if len(trial_tour) >= 3 and (trial_prize > cur_prize or (trial_prize == cur_prize and trial_len < cur_len)):
            tour[:] = trial_tour
            in_tour[:] = trial_in
            return trial_len, trial_prize, True
    return cur_len, cur_prize, False


def _local_search(
    tour: list[int],
    in_tour: list[bool],
    candidates: list[int],
    prizes: list[int],
    dist: list[list[int]],
    t0: int,
    cur_len: int,
    cur_prize: int,
    deadline: float,
) -> tuple[int, int]:
    for _ in range(25):
        if time.monotonic() >= deadline:
            break
        old_p, old_l = cur_prize, cur_len
        cur_len = _two_opt(tour, dist, cur_len)
        cur_len = _or_opt(tour, dist, cur_len)
        cur_len, cur_prize = _greedy_insert(tour, in_tour, candidates, prizes, dist, t0, cur_len, cur_prize)
        cur_len, cur_prize, rep = _replace_one_for_one(tour, in_tour, candidates, prizes, dist, t0, cur_len, cur_prize)
        if rep:
            cur_len = _two_opt(tour, dist, cur_len)
            cur_len, cur_prize = _greedy_insert(tour, in_tour, candidates, prizes, dist, t0, cur_len, cur_prize)
        if cur_prize == old_p and cur_len == old_l:
            cur_len, cur_prize, swapped = _drop_one_add_best(tour, in_tour, candidates, prizes, dist, t0, cur_len, cur_prize)
            if not swapped:
                break
    return cur_len, cur_prize


def _initial_three_cycle(
    depot: int,
    candidates: list[int],
    prizes: list[int],
    dist: list[list[int]],
    t0: int,
    rng: random.Random,
    randomize: bool,
) -> tuple[list[int], int, int] | None:
    d0 = dist[depot]
    # Try top candidates by prize / distance
    ranked = sorted(candidates, key=lambda v: prizes[v] / (d0[v] + 0.5), reverse=True)
    pool = ranked[: min(len(ranked), 40)]
    best = None
    best_sc = -1.0
    for i_idx in range(len(pool)):
        u = pool[i_idx]
        du = dist[u]
        for j_idx in range(i_idx + 1, len(pool)):
            v = pool[j_idx]
            clen = d0[u] + du[v] + d0[v]
            if clen <= t0:
                sc = (prizes[u] + prizes[v]) / (clen + 0.5)
                if randomize:
                    sc *= rng.uniform(0.7, 1.3)
                if sc > best_sc:
                    best_sc = sc
                    best = ([depot, u, v], clen, prizes[u] + prizes[v])
    if best is not None:
        return best
    # Fallback: any feasible 3-node cycle
    for i_idx in range(len(candidates)):
        u = candidates[i_idx]
        for j_idx in range(i_idx + 1, len(candidates)):
            v = candidates[j_idx]
            clen = d0[u] + dist[u][v] + d0[v]
            if clen <= t0:
                return [depot, u, v], clen, prizes[u] + prizes[v]
    return None


def _solve_exact_branch_and_cut(
    n: int,
    depot: int,
    t0: int,
    prizes: list[int],
    dist: list[list[int]],
    deadline: float,
) -> tuple[list[int], int, int] | None:
    """Exact OP via iterative GSEC cutting planes in HiGHS for small instances."""
    nodes = list(range(1, n + 1))
    edges: list[tuple[int, int]] = []
    inc: list[list[int]] = [[] for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            e_idx = len(edges)
            edges.append((i, j))
            inc[i].append(e_idx)
            inc[j].append(e_idx)

    num_e = len(edges)
    num_vars = num_e + n  # 0..num_e-1: x_e; num_e..num_e+n-1: y_v (v=1..n)

    # Objective: maximize sum_v p_v y_v => minimize -sum_v p_v y_v
    col_cost = np.zeros(num_vars, dtype=np.float64)
    for v in nodes:
        col_cost[num_e + v - 1] = -float(prizes[v])

    col_lower = np.zeros(num_vars, dtype=np.float64)
    col_upper = np.ones(num_vars, dtype=np.float64)
    col_lower[num_e + depot - 1] = 1.0  # y_depot = 1

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    # Row 0: sum t_e x_e <= t0
    for e_idx, (i, j) in enumerate(edges):
        rows.append(0)
        cols.append(e_idx)
        vals.append(float(dist[i][j]))
    row_lower.append(-highspy.kHighsInf)
    row_upper.append(float(t0))

    # Rows 1..n: sum_{e in delta(v)} x_e - 2 y_v = 0
    for v in nodes:
        r_idx = v
        for e_idx in inc[v]:
            rows.append(r_idx)
            cols.append(e_idx)
            vals.append(1.0)
        rows.append(r_idx)
        cols.append(num_e + v - 1)
        vals.append(-2.0)
        row_lower.append(0.0)
        row_upper.append(0.0)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("mip_rel_gap", 1e-7)
    h.setOptionValue("mip_abs_gap", 0.5)

    mat = csc_matrix((vals, (rows, cols)), shape=(n + 1, num_vars), dtype=np.float64)
    lp = highspy.HighsLp()
    lp.num_col_ = num_vars
    lp.num_row_ = n + 1
    lp.col_cost_ = col_cost
    lp.col_lower_ = col_lower
    lp.col_upper_ = col_upper
    lp.row_lower_ = np.asarray(row_lower, dtype=np.float64)
    lp.row_upper_ = np.asarray(row_upper, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
    lp.a_matrix_.index_ = mat.indices.astype(np.int32)
    lp.a_matrix_.value_ = mat.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * num_vars
    h.passModel(lp)

    for _ in range(40):
        rem = deadline - time.monotonic()
        if rem <= 0.5:
            return None
        h.setOptionValue("time_limit", max(0.5, rem))
        h.run()
        info = h.getInfo()
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            return None
        sol = h.getSolution().col_value
        adj: dict[int, list[int]] = {v: [] for v in nodes}
        visited_set = {v for v in nodes if sol[num_e + v - 1] > 0.5}
        for e_idx, (i, j) in enumerate(edges):
            if sol[e_idx] > 0.5:
                adj[i].append(j)
                adj[j].append(i)

        # Find connected components among visited nodes
        comp_depot: set[int] = set()
        q = deque([depot])
        comp_depot.add(depot)
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in comp_depot:
                    comp_depot.add(w)
                    q.append(w)

        outside = visited_set - comp_depot
        if not outside:
            # Connected single cycle! Reconstruct ordered tour from depot
            tour = [depot]
            prev_n = -1
            cur = depot
            while True:
                nxt = adj[cur][0] if adj[cur][0] != prev_n else adj[cur][1]
                if nxt == depot:
                    break
                tour.append(nxt)
                prev_n = cur
                cur = nxt
            return tour, _tour_length(tour, dist), sum(prizes[v] for v in tour)

        # Add GSEC cuts for each disconnected subtour C (not containing depot)
        rem_nodes = set(outside)
        while rem_nodes:
            seed = next(iter(rem_nodes))
            comp: set[int] = {seed}
            q = deque([seed])
            while q:
                u = q.popleft()
                for w in adj[u]:
                    if w not in comp:
                        comp.add(w)
                        q.append(w)
            rem_nodes -= comp
            # Equivalent tight DFJ cut: sum_{e in E(comp)} x_e - sum_{v in comp\{u}} y_v <= 0
            # Adding for up to 4 highest-prize vertices in comp cuts off subtours far faster.
            in_e = [e_idx for e_idx, (i, j) in enumerate(edges) if i in comp and j in comp]
            comp_sorted = sorted(comp, key=lambda v: prizes[v], reverse=True)
            for u_keep in comp_sorted[: min(4, len(comp_sorted))]:
                other_v = [num_e + v - 1 for v in comp if v != u_keep]
                c_idx = np.asarray(in_e + other_v, dtype=np.int32)
                c_val = np.asarray([1.0] * len(in_e) + [-1.0] * len(other_v), dtype=np.float64)
                h.addRow(-highspy.kHighsInf, 0.0, len(c_idx), c_idx, c_val)
    return None


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.0, float(time_limit_s) - 3.5)

    n, depot, t0, prizes, dist = _parse_instance(instance)
    all_other = [v for v in range(1, n + 1) if v != depot]
    # Reachable candidates (must be able to go depot -> v -> depot within t0)
    candidates = [v for v in all_other if 2 * dist[depot][v] <= t0]
    if len(candidates) < 2:
        candidates = all_other

    best_tour: list[int] | None = None
    best_prize = -1
    best_len = t0 + 1

    # 1. Exact Branch-and-Cut for small instances
    if n <= 60:
        exact_deadline = min(deadline, start + min(25.0, (deadline - start) * 0.65))
        res = _solve_exact_branch_and_cut(n, depot, t0, prizes, dist, exact_deadline)
        if res is not None:
            best_tour, best_len, best_prize = res
            # Proven optimal if exact solver finished well before deadline
            if time.monotonic() < exact_deadline - 0.1:
                return _format_solution(best_tour, prizes)

    # 2. Fast Multi-start + ILS for all instances (anytime fallback & large-scale engine)
    rng = random.Random(42)
    # Sort positive-prize candidates first for speed
    pos_cands = [v for v in candidates if prizes[v] > 0]
    search_cands = pos_cands if len(pos_cands) >= 2 else candidates

    init_configs = [(1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (0.7, 0.0), (1.0, 0.15), (1.3, 0.20)]
    for power, noise in init_configs:
        if time.monotonic() >= deadline:
            break
        seed = _initial_three_cycle(depot, search_cands, prizes, dist, t0, rng, randomize=(noise > 0.0))
        if seed is None:
            continue
        tour, clen, cprize = seed
        in_tour = [False] * (n + 1)
        for v in tour:
            in_tour[v] = True
        clen, cprize = _greedy_insert(tour, in_tour, search_cands, prizes, dist, t0, clen, cprize, power, rng, noise)
        clen, cprize = _local_search(tour, in_tour, search_cands, prizes, dist, t0, clen, cprize, deadline)
        if cprize > best_prize or (cprize == best_prize and clen < best_len):
            best_tour = list(tour)
            best_prize = cprize
            best_len = clen

    # 3. Iterated Local Search (Segment Destroy + Repair + Local Search)
    if best_tour is not None:
        cur_tour = list(best_tour)
        cur_prize = best_prize
        stagnation = 0
        # Stop early if small/medium and stuck for many rounds to keep time share low
        max_stag = 40 if n <= 120 else 80
        ils_deadline = min(deadline, start + (12.0 if n <= 100 else min(42.0, float(time_limit_s) - 5.0)))

        while time.monotonic() < ils_deadline and stagnation < max_stag:
            # Restart from global best every few stagnant rounds
            base_tour = list(best_tour) if (stagnation % 6 == 0) else list(cur_tour)
            m = len(base_tour)
            if m <= 4:
                break
            frac = rng.uniform(0.12, 0.35)
            rem_cnt = max(1, min(m - 3, round((m - 1) * frac)))
            if rng.random() < 0.7:
                # Contiguous segment removal (keeps geographic cohesion)
                s_idx = rng.randint(1, m - rem_cnt)
                trial = base_tour[:s_idx] + base_tour[s_idx + rem_cnt :]
            else:
                # Random node removal
                drop_pos = set(rng.sample(range(1, m), rem_cnt))
                trial = [base_tour[i] for i in range(m) if i not in drop_pos]

            trial_in = [False] * (n + 1)
            for v in trial:
                trial_in[v] = True
            t_len = _tour_length(trial, dist)
            t_prize = sum(prizes[v] for v in trial)
            t_len = _two_opt(trial, dist, t_len)

            power = rng.choice((0.8, 1.0, 1.25, 1.6))
            t_len, t_prize = _greedy_insert(
                trial, trial_in, search_cands, prizes, dist, t0, t_len, t_prize, power=power, rng=rng, noise=0.12
            )
            t_len, t_prize = _local_search(trial, trial_in, search_cands, prizes, dist, t0, t_len, t_prize, ils_deadline)

            if t_prize > best_prize or (t_prize == best_prize and t_len < best_len):
                best_tour = list(trial)
                best_prize = t_prize
                best_len = t_len
                cur_tour = list(trial)
                cur_prize = t_prize
                stagnation = 0
            else:
                stagnation += 1
                if t_prize >= int(cur_prize * 0.985):
                    cur_tour = trial
                    cur_prize = t_prize

    if best_tour is None:
        # Emergency minimal 3-node tour
        best_tour = [depot, all_other[0], all_other[1]]

    return _format_solution(best_tour, prizes)


def _format_solution(tour: list[int], prizes: list[int]) -> dict:
    closed_tour = [*tour, tour[0]]
    edges = [[closed_tour[i], closed_tour[i + 1]] for i in range(len(tour))]
    visited_nodes = sorted(tour)
    obj = float(sum(prizes[v] for v in tour))
    return {
        "objective_value": obj,
        "visited_nodes": [int(v) for v in visited_nodes],
        "edges": [[int(u), int(v)] for u, v in edges],
        "tour": [int(v) for v in closed_tour],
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
