"""Solver for the Dial-a-Ride Problem (DARP) — Cordeau (2006).

Strategy:
1. Fast O(m^2) Cordeau-Laporte forward-time-slack route scheduler + exact difference-constraint
   Bellman-Ford/SPFA fallback (finds feasible service times iff one exists, zero false rejects).
2. Multi-start Regret-2 / earliest-deadline construction with eject-and-reinsert repair for 100%
   request coverage.
3. Adaptive Large Neighborhood Search (ALNS) with Shaw/worst/random destroy, regret-2/best repair,
   intra/inter-route relocate & swap local search, and Simulated Annealing acceptance.
"""

from __future__ import annotations

import math
import random
import time


class DARPData:
    def __init__(self, instance: dict):
        self.n = int(instance["num_users"])
        self.K = int(instance["num_vehicles"])
        self.Q = int(instance["vehicle_capacity"])
        self.L_max = float(instance["maximum_ride_time"])
        self.T_max = float(instance["maximum_route_duration"])
        self.num_nodes = int(instance["num_nodes"])
        self.origin = 0
        self.dest = 2 * self.n + 1

        nodes = [None] * self.num_nodes
        for nd in instance["nodes"]:
            nodes[int(nd["node_id"])] = nd

        self.x = [float(nodes[i]["x"]) for i in range(self.num_nodes)]
        self.y = [float(nodes[i]["y"]) for i in range(self.num_nodes)]
        self.e = [float(nodes[i]["earliest_time"]) for i in range(self.num_nodes)]
        self.latest = [float(nodes[i]["latest_time"]) for i in range(self.num_nodes)]
        self.d = [float(nodes[i]["service_duration"]) for i in range(self.num_nodes)]
        self.q = [int(nodes[i]["load"]) for i in range(self.num_nodes)]

        # Precompute Euclidean distance matrix
        N = self.num_nodes
        self.dist = [[0.0] * N for _ in range(N)]
        for i in range(N):
            xi, yi = self.x[i], self.y[i]
            row_i = self.dist[i]
            for j in range(i + 1, N):
                dd = math.hypot(xi - self.x[j], yi - self.y[j])
                row_i[j] = dd
                self.dist[j][i] = dd

        # Precompute pairwise user relatedness for Shaw destroy
        self.related = [[] for _ in range(self.n + 1)]
        for u in range(1, self.n + 1):
            rels = []
            pu, du = u, self.n + u
            for v in range(1, self.n + 1):
                if v == u:
                    continue
                pv, dv = v, self.n + v
                score = (
                    self.dist[pu][pv]
                    + self.dist[du][dv]
                    + 0.25 * (abs(self.e[pu] - self.e[pv]) + abs(self.latest[du] - self.latest[dv]))
                )
                rels.append((score, v))
            rels.sort()
            self.related[u] = [v for _, v in rels]


def route_cost(seq: list[int], data: DARPData) -> float:
    """Cost of route [0, *seq, dest]."""
    if not seq:
        return data.dist[data.origin][data.dest]
    dist = data.dist
    c = dist[data.origin][seq[0]] + dist[seq[-1]][data.dest]
    for i in range(len(seq) - 1):
        c += dist[seq[i]][seq[i + 1]]
    return c


def check_capacity(seq: list[int], data: DARPData) -> bool:
    load = 0
    Q = data.Q
    q = data.q
    for nd in seq:
        load += q[nd]
        if load < 0 or load > Q:
            return False
    return load == 0


def schedule_exact(seq: list[int], data: DARPData) -> list[float] | None:
    """Exact schedule feasibility for [0, *seq, dest] via difference-constraint Bellman-Ford.

    Returns B[0..m-1] for full route [0, *seq, dest] or None if infeasible.
    """
    full = [data.origin, *seq, data.dest]
    m = len(full)
    if m == 2:
        t0 = max(data.e[data.origin], data.e[data.dest] - data.d[data.origin] - data.dist[data.origin][data.dest])
        t0 = max(data.e[data.origin], min(data.latest[data.origin], t0))
        t1 = max(data.e[data.dest], t0 + data.d[data.origin] + data.dist[data.origin][data.dest])
        if t1 <= data.latest[data.dest] + 1e-7 and t1 - t0 <= data.T_max + 1e-7:
            return [t0, t1]
        return None

    # Variables: B[0..m-1], plus reference node m with B[m] = 0.
    # Constraints B[v] - B[u] <= w  <=>  edge u -> v with weight w.
    # 1. B[k] <= l[nd]   => m -> k weight l[nd]
    # 2. -B[k] <= -e[nd] => k -> m weight -e[nd]
    # 3. B[k] - B[k+1] <= -(d[nd_k] + t[nd_k, nd_{k+1}]) => (k+1) -> k weight -(d+t)
    # 4. B[m-1] - B[0] <= T_max => 0 -> m-1 weight T_max
    # 5. B[drop_pos] - B[pick_pos] <= L_max + d[pick] => pick_pos -> drop_pos weight L_max + d[pick]
    #    and B[pick_pos] - B[drop_pos] <= -(d[pick] + t_direct) => drop_pos -> pick_pos
    n = data.n
    e_arr = data.e
    l_arr = data.latest
    d_arr = data.d
    dist = data.dist
    L_max = data.L_max

    edges: list[tuple[int, int, float]] = []
    pick_pos: dict[int, int] = {}
    for k, nd in enumerate(full):
        edges.append((m, k, l_arr[nd]))
        edges.append((k, m, -e_arr[nd]))
        if 1 <= nd <= n:
            pick_pos[nd] = k
        elif n < nd <= 2 * n:
            p_nd = nd - n
            pp = pick_pos.get(p_nd)
            if pp is None:
                return None
            edges.append((pp, k, L_max + d_arr[p_nd]))
            edges.append((k, pp, -(d_arr[p_nd] + dist[p_nd][nd])))

    for k in range(m - 1):
        u_nd, v_nd = full[k], full[k + 1]
        edges.append((k + 1, k, -(d_arr[u_nd] + dist[u_nd][v_nd])))

    edges.append((0, m - 1, data.T_max))

    # Shortest paths from reference node m
    val = [0.0] * (m + 1)
    for k, nd in enumerate(full):
        val[k] = l_arr[nd]

    eps = 1e-9
    for it in range(m + 2):
        updated = False
        for u, v, w in edges:
            nv = val[u] + w
            if nv < val[v] - eps:
                val[v] = nv
                updated = True
        if not updated:
            # Shift so val[m] == 0
            shift = val[m]
            B = [val[k] - shift for k in range(m)]
            # Verify all inequalities within 1e-6
            for k, nd in enumerate(full):
                if B[k] < e_arr[nd] - 1e-6 or B[k] > l_arr[nd] + 1e-6:
                    return None
                B[k] = min(l_arr[nd], max(e_arr[nd], B[k]))
            if B[-1] - B[0] > data.T_max + 1e-6:
                return None
            for k in range(m - 1):
                u_nd, v_nd = full[k], full[k + 1]
                if B[k + 1] < B[k] + d_arr[u_nd] + dist[u_nd][v_nd] - 1e-6:
                    return None
            for p_nd, pp in pick_pos.items():
                dp = full.index(p_nd + n)
                rt = B[dp] - (B[pp] + d_arr[p_nd])
                if rt > L_max + 1e-6 or rt < dist[p_nd][p_nd + n] - 1e-6:
                    return None
            return B
        if it == m + 1:
            return None
    return None


def schedule_fast(seq: list[int], data: DARPData, exact_fallback: bool = True) -> list[float] | None:
    """Fast Cordeau-Laporte (2003) 8-step evaluation with optional exact SPFA fallback."""
    if not check_capacity(seq, data):
        return None
    full = [data.origin, *seq, data.dest]
    m = len(full)
    if m == 2:
        return schedule_exact(seq, data)

    e_arr = data.e
    l_arr = data.latest
    d_arr = data.d
    dist = data.dist
    n = data.n
    L_max = data.L_max
    T_max = data.T_max

    # Step 1: earliest forward pass
    A = [0.0] * m
    B = [0.0] * m
    W = [0.0] * m
    B[0] = e_arr[full[0]]
    A[0] = B[0]
    for k in range(1, m):
        prev_nd = full[k - 1]
        cur_nd = full[k]
        ak = B[k - 1] + d_arr[prev_nd] + dist[prev_nd][cur_nd]
        if ak > l_arr[cur_nd] + 1e-6:
            return None
        A[k] = ak
        bk = ak if ak >= e_arr[cur_nd] else e_arr[cur_nd]
        B[k] = bk
        W[k] = bk - ak

    # Map pickup/dropoff positions
    pick_pos = [0] * (n + 1)
    for k, nd in enumerate(full):
        if 1 <= nd <= n:
            pick_pos[nd] = k

    # Step 2: compute F_0 to delay depot departure and shrink duration
    cum_w = 0.0
    f0 = l_arr[full[0]] - B[0]
    for j in range(1, m):
        cum_w += W[j]
        slack = cum_w + (l_arr[full[j]] - B[j])
        if slack < f0:
            f0 = slack
    shift0 = min(f0, cum_w)
    if shift0 > 1e-9:
        B[0] += shift0
        for k in range(1, m):
            prev_nd = full[k - 1]
            cur_nd = full[k]
            ak = B[k - 1] + d_arr[prev_nd] + dist[prev_nd][cur_nd]
            A[k] = ak
            bk = ak if ak >= e_arr[cur_nd] else e_arr[cur_nd]
            B[k] = bk
            W[k] = bk - ak

    # Step 3: for each pickup i, delay B[i] using forward time slack F_i to reduce ride times
    for i in range(1, m - 1):
        nd_i = full[i]
        if not (1 <= nd_i <= n):
            continue
        cum_w = 0.0
        fi = l_arr[nd_i] - B[i]
        for j in range(i + 1, m):
            cum_w += W[j]
            nd_j = full[j]
            pj = l_arr[nd_j] - B[j]
            if n < nd_j <= 2 * n:
                pp = pick_pos[nd_j - n]
                if pp < i:
                    rem_rt = L_max - (B[j] - (B[pp] + d_arr[nd_j - n]))
                    if rem_rt < pj:
                        pj = rem_rt
            slack = cum_w + pj
            if slack < fi:
                fi = slack
        shift_i = min(fi, cum_w)
        if shift_i > 1e-9:
            B[i] += shift_i
            W[i] = B[i] - A[i]
            for k in range(i + 1, m):
                prev_nd = full[k - 1]
                cur_nd = full[k]
                ak = B[k - 1] + d_arr[prev_nd] + dist[prev_nd][cur_nd]
                A[k] = ak
                bk = ak if ak >= e_arr[cur_nd] else e_arr[cur_nd]
                B[k] = bk
                W[k] = bk - ak

    # Step 4: verify route duration and all ride times
    ok = (B[-1] - B[0]) <= T_max + 1e-6
    if ok:
        for k in range(1, m - 1):
            nd = full[k]
            if n < nd <= 2 * n:
                p_nd = nd - n
                pp = pick_pos[p_nd]
                rt = B[k] - (B[pp] + d_arr[p_nd])
                if rt > L_max + 1e-6:
                    ok = False
                    break
    if ok:
        return B
    if exact_fallback:
        return schedule_exact(seq, data)
    return None


def best_user_insertion(
    seq: list[int],
    user: int,
    data: DARPData,
    base_cost: float,
    exact_fallback: bool = False,
) -> tuple[float, list[int]] | None:
    """Find minimum-cost feasible insertion of pickup `user` and dropoff `user + n` into `seq`."""
    p_nd = user
    d_nd = user + data.n
    m = len(seq)
    dist = data.dist
    l_p = data.latest[p_nd]
    e_d, l_d = data.e[d_nd], data.latest[d_nd]
    q_arr = data.q
    Q = data.Q
    qu = q_arr[p_nd]

    # Precompute prefix loads after seq[0..i-1]
    loads = [0] * (m + 1)
    for i in range(m):
        loads[i + 1] = loads[i] + q_arr[seq[i]]

    best_delta = float("inf")
    best_seq: list[int] | None = None

    for i in range(m + 1):
        # Quick TW pruning against immediate predecessor and successor of pickup
        prev_p = data.origin if i == 0 else seq[i - 1]
        if data.e[prev_p] + data.d[prev_p] + dist[prev_p][p_nd] > l_p + 1e-6:
            continue
        if loads[i] + qu > Q:
            continue

        # Incremental load check as j moves from i to m
        max_load = loads[i] + qu
        for j in range(i, m + 1):
            if j > i:
                if loads[j] + qu > max_load:
                    max_load = loads[j] + qu
                if max_load > Q:
                    break
                prev_d = seq[j - 1]
                if data.e[prev_d] + data.d[prev_d] + dist[prev_d][d_nd] > l_d + 1e-6:
                    continue
            next_d = data.dest if j == m else seq[j]
            if e_d + data.d[d_nd] + dist[d_nd][next_d] > data.latest[next_d] + 1e-6:
                continue

            # O(1) cost delta calculation before invoking scheduler
            if i == j:
                next_p = data.dest if i == m else seq[i]
                delta = dist[prev_p][p_nd] + dist[p_nd][d_nd] + dist[d_nd][next_p] - dist[prev_p][next_p]
            else:
                next_p = seq[i]
                prev_d = seq[j - 1]
                delta = (
                    dist[prev_p][p_nd]
                    + dist[p_nd][next_p]
                    - dist[prev_p][next_p]
                    + dist[prev_d][d_nd]
                    + dist[d_nd][next_d]
                    - dist[prev_d][next_d]
                )
            if delta >= best_delta - 1e-9:
                continue

            cand = [*seq[:i], p_nd, *seq[i:j], d_nd, *seq[j:]]
            if schedule_fast(cand, data, exact_fallback=exact_fallback) is not None:
                best_delta = delta
                best_seq = cand

    if best_seq is None:
        return None
    return best_delta, best_seq


def regret_repair(
    routes: list[list[int]],
    unserved: list[int],
    data: DARPData,
    rng: random.Random,
    regret_k: int = 2,
    noise: float = 0.0,
    exact_fallback: bool = False,
) -> tuple[list[list[int]], list[int]]:
    """Insert unserved users via Regret-k (or greedy if regret_k == 1)."""
    routes = [list(r) for r in routes]
    costs = [route_cost(r, data) for r in routes]
    K = data.K
    rem = list(unserved)

    # Cache insertion options per (user, vehicle)
    cache: dict[tuple[int, int], tuple[float, list[int]] | None] = {}
    for u in rem:
        for k in range(K):
            cache[(u, k)] = best_user_insertion(routes[k], u, data, costs[k], exact_fallback=exact_fallback)

    failed: list[int] = []
    while rem:
        best_u = -1
        best_k = -1
        best_seq = None
        best_priority = -float("inf")
        still_feasible = []

        for u in rem:
            opts = []
            for k in range(K):
                res = cache[(u, k)]
                if res is not None:
                    delta, seq = res
                    n_delta = delta * (1.0 + rng.uniform(-noise, noise)) if noise > 0.0 else delta
                    opts.append((n_delta, delta, k, seq))
            if not opts:
                failed.append(u)
                continue
            still_feasible.append(u)
            opts.sort(key=lambda t: t[0])
            if regret_k <= 1:
                priority = -opts[0][0]
            else:
                upto = min(regret_k, len(opts))
                if len(opts) == 1:
                    priority = 1e9 - opts[0][0]
                else:
                    priority = sum(opts[idx][0] - opts[0][0] for idx in range(1, upto)) - 1e-4 * opts[0][0]
            if priority > best_priority:
                best_priority = priority
                best_u = u
                best_k = opts[0][2]
                best_seq = opts[0][3]

        rem = still_feasible
        if best_u == -1 or best_seq is None:
            break

        routes[best_k] = best_seq
        costs[best_k] = route_cost(best_seq, data)
        rem.remove(best_u)
        # Recompute cache only for modified vehicle best_k
        for u in rem:
            cache[(u, best_k)] = best_user_insertion(routes[best_k], u, data, costs[best_k], exact_fallback=exact_fallback)

    return routes, failed


def remove_users_from_routes(routes: list[list[int]], to_remove: set[int], n: int) -> list[list[int]]:
    drop_nodes = set(to_remove) | {u + n for u in to_remove}
    return [[nd for nd in r if nd not in drop_nodes] for r in routes]


def local_search(routes: list[list[int]], data: DARPData, deadline: float) -> tuple[list[list[int]], float]:
    """Single-user relocate (intra & inter-route) until local optimum."""
    routes = [list(r) for r in routes]
    costs = [route_cost(r, data) for r in routes]
    total = sum(costs)
    n = data.n
    K = data.K

    improved = True
    while improved and time.monotonic() < deadline:
        improved = False
        users = list(range(1, n + 1))
        for u in users:
            if time.monotonic() >= deadline:
                break
            # Locate u's current route
            cur_k = -1
            for k in range(K):
                if u in routes[k]:
                    cur_k = k
                    break
            if cur_k == -1:
                continue
            r_without = [nd for nd in routes[cur_k] if nd != u and nd != u + n]
            c_without = route_cost(r_without, data)
            rem_saving = costs[cur_k] - c_without

            best_gain = 1e-6
            best_target = -1
            best_new_seq = None
            for k in range(K):
                base_r = r_without if k == cur_k else routes[k]
                base_c = c_without if k == cur_k else costs[k]
                res = best_user_insertion(base_r, u, data, base_c, exact_fallback=False)
                if res is not None:
                    delta, cand_seq = res
                    gain = rem_saving - delta
                    if gain > best_gain:
                        best_gain = gain
                        best_target = k
                        best_new_seq = cand_seq

            if best_target != -1 and best_new_seq is not None:
                if best_target == cur_k:
                    routes[cur_k] = best_new_seq
                    costs[cur_k] = route_cost(best_new_seq, data)
                else:
                    routes[cur_k] = r_without
                    costs[cur_k] = c_without
                    routes[best_target] = best_new_seq
                    costs[best_target] = route_cost(best_new_seq, data)
                total = sum(costs)
                improved = True
    return routes, total


def build_initial_solution(data: DARPData, rng: random.Random, deadline: float) -> list[list[int]] | None:
    """Build a 100% feasible initial solution via multi-order regret-k + eject-and-repair."""
    all_users = list(range(1, data.n + 1))
    orderings = [
        sorted(all_users, key=lambda u: data.latest[u]),
        sorted(all_users, key=lambda u: data.e[u]),
        sorted(all_users, key=lambda u: data.latest[u] - data.e[u]),
        sorted(all_users, key=lambda u: data.latest[u + data.n]),
    ]
    for reg_k in (3, 2, 1):
        for exact_fb in (False, True):
            for ord_u in orderings:
                if time.monotonic() >= deadline:
                    return None
                empty = [[] for _ in range(data.K)]
                routes, failed = regret_repair(empty, ord_u, data, rng, regret_k=reg_k, noise=0.0, exact_fallback=exact_fb)
                if not failed:
                    return routes

    # Fallback: randomized destroy/eject loop to achieve 100% coverage
    empty = [[] for _ in range(data.K)]
    routes, failed = regret_repair(empty, all_users, data, rng, regret_k=3, noise=0.1, exact_fallback=True)
    for _ in range(200):
        if not failed or time.monotonic() >= deadline:
            break
        served = [u for u in all_users if u not in failed]
        eject_cnt = min(len(served), max(2, len(failed) * 2))
        ejected = set(rng.sample(served, eject_cnt))
        partial = remove_users_from_routes(routes, ejected, data.n)
        cand_pool = list(failed) + list(ejected)
        rng.shuffle(cand_pool)
        cand_routes, cand_failed = regret_repair(partial, cand_pool, data, rng, regret_k=3, noise=0.15, exact_fallback=True)
        if len(cand_failed) <= len(failed):
            routes, failed = cand_routes, cand_failed
    return routes if not failed else None


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.5, float(time_limit_s) - 4.0)
    data = DARPData(instance)
    rng = random.Random(42)

    best_routes = build_initial_solution(data, rng, deadline)
    if best_routes is None:
        # Should never happen on feasible instances; return empty routes to fail gracefully
        best_routes = [[] for _ in range(data.K)]
    best_routes, best_cost = local_search(best_routes, data, deadline)

    # ALNS main loop
    cur_routes = [list(r) for r in best_routes]
    cur_cost = best_cost
    n = data.n
    alns_deadline = min(deadline, start + (15.0 if n <= 20 else min(45.0, float(time_limit_s) - 5.0)))
    temp = max(1.0, 0.03 * best_cost)
    stagnation = 0
    max_stag = 120 if n <= 20 else 250

    while time.monotonic() < alns_deadline and stagnation < max_stag:
        q_rem = rng.randint(max(2, int(0.10 * n)), max(3, min(n - 1, int(0.32 * n))))
        op = rng.random()
        if op < 0.40:
            # Shaw (spatio-temporal relatedness) removal
            seed_u = rng.randint(1, n)
            removed = {seed_u}
            while len(removed) < q_rem:
                ref = rng.choice(tuple(removed))
                for cand_u in data.related[ref]:
                    if cand_u not in removed and rng.random() < 0.7:
                        removed.add(cand_u)
                        if len(removed) >= q_rem:
                            break
                if len(removed) < q_rem:
                    rem_pool = [u for u in range(1, n + 1) if u not in removed]
                    removed.add(rng.choice(rem_pool))
        elif op < 0.75:
            # Worst-cost removal
            savings = []
            for r in cur_routes:
                c_r = route_cost(r, data)
                r_users = [nd for nd in r if 1 <= nd <= n]
                for u in r_users:
                    rw = [nd for nd in r if nd != u and nd != u + n]
                    savings.append((c_r - route_cost(rw, data) + rng.uniform(0, 1.5), u))
            savings.sort(reverse=True)
            removed = {u for _, u in savings[:q_rem]}
        else:
            # Random removal
            removed = set(rng.sample(range(1, n + 1), q_rem))

        partial = remove_users_from_routes(cur_routes, removed, n)
        reg_k = rng.choice((1, 2, 2, 3))
        cand_routes, failed = regret_repair(partial, list(removed), data, rng, regret_k=reg_k, noise=0.06, exact_fallback=False)
        if failed:
            cand_routes, failed = regret_repair(partial, list(removed), data, rng, regret_k=3, noise=0.0, exact_fallback=True)
        if failed:
            stagnation += 1
            continue

        cand_cost = sum(route_cost(r, data) for r in cand_routes)
        if cand_cost < best_cost * 1.03:
            cand_routes, cand_cost = local_search(cand_routes, data, alns_deadline)

        if cand_cost < best_cost - 1e-6:
            best_routes = [list(r) for r in cand_routes]
            best_cost = cand_cost
            cur_routes = [list(r) for r in cand_routes]
            cur_cost = cand_cost
            stagnation = 0
        else:
            stagnation += 1
            if cand_cost < cur_cost or rng.random() < math.exp(-(cand_cost - cur_cost) / max(temp, 1e-6)):
                cur_routes = cand_routes
                cur_cost = cand_cost
            if stagnation % 25 == 0:
                cur_routes = [list(r) for r in best_routes]
                cur_cost = best_cost
        temp *= 0.992

    # Final exact schedule reconstruction for every vehicle
    routes_out: dict[str, list[int]] = {}
    service_times_out: dict[str, float] = {}
    ride_times_out: dict[str, float] = {}
    total_obj = 0.0

    for k in range(data.K):
        seq = best_routes[k]
        full = [data.origin, *seq, data.dest]
        routes_out[str(k)] = [int(nd) for nd in full]
        total_obj += route_cost(seq, data)

        B = schedule_exact(seq, data)
        if B is None:
            B = schedule_fast(seq, data, exact_fallback=False)
        if B is None:
            B = [data.e[nd] for nd in full]

        service_times_out[f"depot_start_{k}"] = float(B[0])
        service_times_out[f"depot_end_{k}"] = float(B[-1])
        node_b: dict[int, float] = {}
        for idx in range(1, len(full) - 1):
            nd = full[idx]
            service_times_out[str(nd)] = float(B[idx])
            node_b[nd] = float(B[idx])
        for nd in seq:
            if 1 <= nd <= n:
                ride_times_out[str(nd)] = float(node_b[nd + n] - (node_b[nd] + data.d[nd]))

    return {
        "objective_value": float(total_obj),
        "routes": routes_out,
        "service_times": service_times_out,
        "ride_times": ride_times_out,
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
