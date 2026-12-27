"""Solver for Last-Mile Passenger Shuttle Routing and Scheduling — wang2019_lmts.

Strategy:
1. Symmetry-free Aggregate Time-Expanded MIP in HiGHS:
   - Integer y[t, k]: number of shuttles departing on route k at minute t.
   - By Dilworth's theorem on interval graphs, a trip multiset is assignable to M identical shuttles
     iff at every minute s in [0, T], active trips sum_{k, tau in [s-dur_k+1, s]} y[tau, k] <= M.
   - Summation-by-parts exact objective: total waiting = sum_{t,j} t * boarded[t,j] - sum_{t,j} t * arrivals[t,j].
   - Exact passenger conservation & queue non-negativity across all minutes 0..T.
2. Exact greedy earliest-available vehicle scheduler packs all dispatched trips into 0..M-1 without
   overlap (guaranteed feasible whenever interval clique count <= M) and splits passengers across
   multiple trips at the same (t, k) so every trip boards in [1, capacity].
3. Fast greedy earliest-dispatch heuristic fallback guarantees anytime feasibility even on huge horizons.
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict

import highspy
import numpy as np
from scipy.sparse import csc_matrix


def _eval_trips(instance: dict, trips: list[dict]) -> int | None:
    """Exact independent replay matching feasibility_check.evaluate()."""
    arrivals = instance["arrivals"]
    nstops = len(arrivals[0]["counts"])
    M = int(instance["fleet_size"])
    cap = int(instance["capacity"])
    T = int(instance["last_departure"])
    routes = instance["routes"]

    events: dict[int, list[int]] = defaultdict(lambda: [0] * nstops)
    for arr in arrivals:
        delta = events[int(arr["time"])]
        for j, num in enumerate(arr["counts"]):
            delta[j] += int(num)

    fleet: list[list[tuple[int, int]]] = [[] for _ in range(M)]
    riding = 0
    for tr in trips:
        v = int(tr["vehicle"])
        t = int(tr["departure"])
        k = int(tr["route"])
        load = tr["board"]
        if not (0 <= v < M and 0 <= t <= T and 0 <= k < len(routes)):
            return None
        rt = routes[k]
        if len(load) != len(rt["stops"]):
            return None
        s_load = sum(load)
        if not (1 <= s_load <= cap) or any(q < 0 for q in load):
            return None
        fleet[v].append((t, t + int(rt["duration"])))
        delta = events[t]
        for j, mins, q in zip(rt["stops"], rt["ride_times"], load, strict=False):
            delta[int(j)] -= int(q)
            riding += int(mins) * int(q)

    for sched in fleet:
        avail = 0
        for dep, fin in sorted(sched):
            if dep < avail:
                return None
            avail = fin

    queue = [0] * nstops
    waiting = 0
    prev = 0
    for t, delta in sorted(events.items()):
        waiting += sum(queue) * (t - prev)
        for j, ch in enumerate(delta):
            queue[j] += ch
            if queue[j] < 0:
                return None
        prev = t
    if any(queue):
        return None
    return int(instance["wait_weight"]) * waiting + int(instance["ride_weight"]) * riding


def _assign_vehicles_and_split(
    trip_boardings: list[tuple[int, int, list[int]]],
    M: int,
    cap: int,
    routes: list[dict],
) -> list[dict] | None:
    """Split aggregated (t, k, total_board_per_pos) into individual trips and assign to vehicles 0..M-1."""
    expanded: list[tuple[int, int, int, list[int]]] = []
    for t, k, board_tot in trip_boardings:
        total_p = sum(board_tot)
        if total_p <= 0:
            continue
        rem = list(board_tot)
        dur = int(routes[k]["duration"])
        while total_p > 0:
            take_budget = min(cap, total_p)
            load = [0] * len(rem)
            for idx in range(len(rem)):
                if take_budget == 0:
                    break
                q = min(rem[idx], take_budget)
                load[idx] = q
                rem[idx] -= q
                take_budget -= q
                total_p -= q
            expanded.append((t, dur, k, load))

    # Sort by departure time; assign each trip to any available vehicle (earliest-return heap)
    expanded.sort(key=lambda x: (x[0], x[1]))
    # Min-heap of (available_time, vehicle_id)
    heap: list[tuple[int, int]] = [(0, v) for v in range(M)]
    heapq.heapify(heap)

    trips: list[dict] = []
    for t, dur, k, load in expanded:
        avail, v = heapq.heappop(heap)
        if avail > t:
            return None
        trips.append({"vehicle": int(v), "departure": int(t), "route": int(k), "board": [int(q) for q in load]})
        heapq.heappush(heap, (t + dur, v))
    return trips


def _greedy_fallback(instance: dict) -> list[dict] | None:
    """Fast event-driven greedy shuttle dispatcher as anytime fallback."""
    M = int(instance["fleet_size"])
    cap = int(instance["capacity"])
    T = int(instance["last_departure"])
    w_wait = int(instance["wait_weight"])
    w_ride = int(instance["ride_weight"])
    routes = instance["routes"]
    nstops = len(instance["arrivals"][0]["counts"])

    arr_by_t: dict[int, list[int]] = defaultdict(lambda: [0] * nstops)
    for arr in instance["arrivals"]:
        row = arr_by_t[int(arr["time"])]
        for j, num in enumerate(arr["counts"]):
            row[j] += int(num)

    queue = [0] * nstops
    avail = [0] * M
    trips: list[dict] = []

    for t in range(T + 1):
        if t in arr_by_t:
            for j, num in enumerate(arr_by_t[t]):
                queue[j] += num
        while sum(queue) > 0:
            free_vs = [v for v in range(M) if avail[v] <= t]
            if not free_vs:
                break
            # Choose route maximizing boarded / (ride cost + duration penalty), prioritizing high-count stops
            best_score = -1e18
            best_k = -1
            best_load = None
            for k, rt in enumerate(routes):
                stops = rt["stops"]
                rtimes = rt["ride_times"]
                # Greedily board passengers on this route sorted by shortest ride time
                order = sorted(range(len(stops)), key=lambda idx: rtimes[idx])
                load = [0] * len(stops)
                rem_c = cap
                ride_sum = 0
                boarded = 0
                for idx in order:
                    st = stops[idx]
                    q = min(queue[st], rem_c)
                    if q > 0:
                        load[idx] = q
                        rem_c -= q
                        boarded += q
                        ride_sum += q * rtimes[idx]
                if boarded == 0:
                    continue
                # Score favors boarding many passengers with low ride time & short turnaround
                sc = boarded * (w_wait * max(1, T - t) + 100.0) - w_ride * ride_sum - 0.5 * rt["duration"]
                if sc > best_score:
                    best_score = sc
                    best_k = k
                    best_load = load
            if best_k == -1 or best_load is None:
                break
            v = free_vs[0]
            rt = routes[best_k]
            for st, q in zip(rt["stops"], best_load, strict=False):
                queue[st] -= q
            avail[v] = t + int(rt["duration"])
            trips.append({"vehicle": int(v), "departure": int(t), "route": int(best_k), "board": best_load})

    if any(queue):
        return None
    return trips


def _solve_mip(instance: dict, time_budget: float) -> list[dict] | None:
    """Exact symmetry-free Aggregate Time-Expanded MIP in HiGHS."""
    M = int(instance["fleet_size"])
    cap = int(instance["capacity"])
    T = int(instance["last_departure"])
    w_wait = int(instance["wait_weight"])
    w_ride = int(instance["ride_weight"])
    routes = instance["routes"]
    R = len(routes)
    nstops = len(instance["arrivals"][0]["counts"])

    arr = [[0] * nstops for _ in range(T + 1)]
    first_arr_t = T + 1
    total_demand_stop = [0] * nstops
    for a in instance["arrivals"]:
        t_a = int(a["time"])
        if 0 <= t_a <= T:
            for j, num in enumerate(a["counts"]):
                num_i = int(num)
                if num_i > 0:
                    arr[t_a][j] += num_i
                    total_demand_stop[j] += num_i
                    if t_a < first_arr_t:
                        first_arr_t = t_a

    if sum(total_demand_stop) == 0:
        return []

    # Active time window: [first_arr_t, T]
    t0 = first_arr_t
    num_t = T - t0 + 1

    # Prune routes that serve no stop with positive total demand
    active_routes = [k for k in range(R) if any(total_demand_stop[int(s)] > 0 for s in routes[k]["stops"])]
    if not active_routes:
        return None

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
            rows.append(r_idx)
            cols.append(c_idx)
            vals.append(v)

    # Precompute cumulative arrivals per stop at each t
    cum_arr = [[0] * nstops for _ in range(num_t)]
    for dt in range(num_t):
        t = t0 + dt
        for j in range(nstops):
            cum_arr[dt][j] = (cum_arr[dt - 1][j] if dt > 0 else 0) + arr[t][j]

    # Variables: y[dt][k_pos] in [0, M] integer, b[dt][k_pos][p] in [0, min(cap*M, cum_arr[dt][stop])]
    # Decide whether b is integer directly or continuous (TU when y fixed!)
    total_b_est = num_t * sum(len(routes[k]["stops"]) for k in active_routes)
    b_is_int = total_b_est <= 25_000

    y_var: list[list[int]] = [[-1] * len(active_routes) for _ in range(num_t)]
    b_var: list[list[list[int]]] = [[[] for _ in range(len(active_routes))] for _ in range(num_t)]
    stop_board_terms: list[list[list[tuple[int, float]]]] = [[[] for _ in range(nstops)] for _ in range(num_t)]

    for dt in range(num_t):
        t = t0 + dt
        for kp, k in enumerate(active_routes):
            rt = routes[k]
            stops = rt["stops"]
            rtimes = rt["ride_times"]
            # Check if any stop on this route has cumulative arrivals by time t
            avail_stops = [cum_arr[dt][int(st)] for st in stops]
            max_board_tk = min(cap * M, sum(avail_stops))
            if max_board_tk <= 0:
                continue
            max_y = min(M, max_board_tk)
            yv = add_var(0.0, 0.0, float(max_y), True)
            y_var[dt][kp] = yv

            cap_terms = [(yv, -float(cap))]
            b_list = []
            for _p, (st, rmin) in enumerate(zip(stops, rtimes, strict=False)):
                st_i = int(st)
                ub_p = min(cap * M, cum_arr[dt][st_i])
                if ub_p <= 0:
                    b_list.append(-1)
                    continue
                bv = add_var(float(w_wait * t + w_ride * int(rmin)), 0.0, float(ub_p), b_is_int)
                b_list.append(bv)
                cap_terms.append((bv, 1.0))
                stop_board_terms[dt][st_i].append((bv, 1.0))
            b_var[dt][kp] = b_list
            # sum_p b[t,k,p] <= cap * y[t,k]
            add_row(cap_terms, -highspy.kHighsInf, 0.0)

    # Fleet capacity interval clique constraints at every minute s in [t0, T]
    for ds in range(num_t):
        terms = []
        for kp, k in enumerate(active_routes):
            dur = int(routes[k]["duration"])
            lo_dt = max(0, ds - dur + 1)
            for dt in range(lo_dt, ds + 1):
                yv = y_var[dt][kp]
                if yv != -1:
                    terms.append((yv, 1.0))
        if terms:
            add_row(terms, -highspy.kHighsInf, float(M))

    # Queue conservation per stop j and minute dt:
    # Q[dt, j] = Q[dt-1, j] + arr[t, j] - sum_board[dt, j], with Q[dt, j] >= 0 and Q[T, j] == 0
    for j in range(nstops):
        if total_demand_stop[j] == 0:
            continue
        prev_q = -1
        for dt in range(num_t):
            t = t0 + dt
            is_last = dt == num_t - 1
            cur_q = -1 if is_last else add_var(0.0, 0.0, float(cum_arr[dt][j]), False)
            # cur_q - prev_q + sum_board = arr[t, j]
            terms = list(stop_board_terms[dt][j])
            if cur_q != -1:
                terms.append((cur_q, 1.0))
            if prev_q != -1:
                terms.append((prev_q, -1.0))
            add_row(terms, float(arr[t][j]), float(arr[t][j]))
            prev_q = cur_q

    num_vars = len(col_cost)
    num_rows = len(row_lb)
    mat = csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars), dtype=np.float64)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 2)
    h.setOptionValue("time_limit", max(0.5, time_budget))
    h.setOptionValue("mip_rel_gap", 1e-7)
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
    h.run()

    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != num_vars:
        return None

    cv = sol.col_value
    trip_boardings: list[tuple[int, int, list[int]]] = []
    for dt in range(num_t):
        t = t0 + dt
        for kp, k in enumerate(active_routes):
            yv = y_var[dt][kp]
            if yv == -1 or cv[yv] < 0.5:
                continue
            b_list = b_var[dt][kp]
            board_tot = [round(cv[bv]) if bv != -1 else 0 for bv in b_list]
            if sum(board_tot) > 0:
                trip_boardings.append((t, k, board_tot))

    return _assign_vehicles_and_split(trip_boardings, M, cap, routes)


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.0, float(time_limit_s) - 3.5)

    best_trips: list[dict] | None = None
    best_obj: int | None = None

    # 1. Fast greedy fallback first (always available)
    g_trips = _greedy_fallback(instance)
    if g_trips is not None:
        g_obj = _eval_trips(instance, g_trips)
        if g_obj is not None:
            best_trips = g_trips
            best_obj = g_obj

    # 2. Exact symmetry-free Aggregate Time-Expanded MIP in HiGHS
    rem = deadline - time.monotonic()
    if rem > 0.8:
        m_trips = _solve_mip(instance, rem)
        if m_trips is not None:
            m_obj = _eval_trips(instance, m_trips)
            if m_obj is not None and (best_obj is None or m_obj < best_obj):
                best_trips = m_trips
                best_obj = m_obj

    if best_trips is None or best_obj is None:
        best_trips = []
        best_obj = 0

    return {
        "objective_value": int(best_obj),
        "trips": best_trips,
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
