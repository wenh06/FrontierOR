"""Aggregate time-expanded MIP for wang2019_lmts (the Sub #1 formulation), built to run in a killable subprocess.

Model (symmetry free, no vehicle index):
    y[t, k]  integer, number of shuttles leaving on route k at minute t.
    b[t,k,p] passengers boarding at minute t on route k for stop position p (cost w_wait*t + w_ride*ride_p).
    -cap*y + sum_p b <= 0                                 one trip carries at most `capacity` passengers
    sum_k sum_{tau in [s-dur_k+1, s]} y[tau,k] <= M        active shuttles: interval-graph cliques, one row per
                                                           minute s. A trip multiset fits in M identical shuttles
                                                           iff this holds at every minute.
  or, when the clique rows would have more than SPARSE_FROM_NNZ nonzeros, the same cliques as a flow balance with
  two nonzeros per y (the dense rows made HiGHS's presolve take 16-43 s on the benchmarks):
    a[t] - a[t-1] - sum_k y[t,k] + sum_k y[t-dur_k,k] = 0, 0 <= a[t] <= M
  Small models keep the clique rows: they presolve in about a second and HiGHS finds improvements with them that
  it does not find with the flow rows (benchmark S4 improves 8-11 % with the cliques, never with the flow rows).
    Q[t,j] = Q[t-1,j] + arr[t,j] - boarded[t,j] >= 0, Q[T,j] = 0   exact passenger conservation per destination

Routes that a dominating route covers (same demanded stops, no longer ride times, no longer duration) are left
out: any trip on them can run on the dominating route at no higher cost. The warm start's routes always stay.
Trips are handed back to the parent, which re-verifies them independently.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import time
from collections import defaultdict

import highspy
import numpy as np
from scipy.sparse import coo_matrix

# Above these sizes the time-expanded model is hopeless within the sandbox budget; the parent keeps its heuristic.
MAX_DENSE_CELLS = 40_000_000
MAX_PAIRS = 3_000_000
MAX_NONZEROS = 8_000_000
B_INTEGER_LIMIT = 25_000
SPARSE_FROM_NNZ = 600_000  # from this many nonzeros in the clique rows, they become the flow balance instead


def eval_trips(instance: dict, trips: list[dict]) -> int | None:
    """Exact replay of the checker: returns the cost, or None when the trips are infeasible."""
    arrivals = instance["arrivals"]
    nstops = len(arrivals[0]["counts"])
    fleet_size = int(instance["fleet_size"])
    cap = int(instance["capacity"])
    horizon = int(instance["last_departure"])
    routes = instance["routes"]

    events: dict[int, list[int]] = defaultdict(lambda: [0] * nstops)
    for arr in arrivals:
        delta = events[int(arr["time"])]
        for j, num in enumerate(arr["counts"]):
            delta[j] += int(num)

    fleet: list[list[tuple[int, int]]] = [[] for _ in range(fleet_size)]
    riding = 0
    for tr in trips:
        v = int(tr["vehicle"])
        t = int(tr["departure"])
        k = int(tr["route"])
        load = tr["board"]
        if not (0 <= v < fleet_size and 0 <= t <= horizon and 0 <= k < len(routes)):
            return None
        rt = routes[k]
        if len(load) != len(rt["stops"]):
            return None
        total = sum(load)
        if not (1 <= total <= cap) or any(q < 0 for q in load):
            return None
        fleet[v].append((t, t + int(rt["duration"])))
        delta = events[t]
        for j, mins, q in zip(rt["stops"], rt["ride_times"], load, strict=True):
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


def split_and_assign(
    trip_boardings: list[tuple[int, int, list[int]]], fleet_size: int, cap: int, routes: list[dict]
) -> list[dict] | None:
    """Splits aggregated boardings into trips of 1..cap passengers and packs them onto vehicles by earliest return."""
    expanded: list[tuple[int, int, int, list[int]]] = []
    for t, k, board_tot in trip_boardings:
        remaining = list(board_tot)
        total = sum(remaining)
        dur = int(routes[k]["duration"])
        while total > 0:
            take = min(cap, total)
            load = [0] * len(remaining)
            for idx in range(len(remaining)):
                if take == 0:
                    break
                q = min(remaining[idx], take)
                load[idx] = q
                remaining[idx] -= q
                take -= q
                total -= q
            expanded.append((t, dur, k, load))

    expanded.sort(key=lambda x: (x[0], x[1]))
    heap: list[tuple[int, int]] = [(0, v) for v in range(fleet_size)]
    heapq.heapify(heap)
    trips: list[dict] = []
    for t, dur, k, load in expanded:
        avail, v = heapq.heappop(heap)
        if avail > t:
            return None
        trips.append({"vehicle": int(v), "departure": int(t), "route": int(k), "board": [int(q) for q in load]})
        heapq.heappush(heap, (t + dur, v))
    return trips


def _arrivals_matrix(instance: dict) -> np.ndarray | None:
    """Dense (last_departure+1) x J matrix of passengers released per minute and destination."""
    arrivals = instance.get("arrivals", [])
    if not arrivals:
        return None
    horizon = int(instance["last_departure"])
    n_dest = len(arrivals[0]["counts"])
    if (horizon + 1) * n_dest > MAX_DENSE_CELLS:
        return None
    arr = np.zeros((horizon + 1, n_dest), dtype=np.int64)
    for rec in arrivals:
        t = int(rec["time"])
        if 0 <= t <= horizon:
            arr[t] += np.asarray(rec["counts"], dtype=np.int64)
    return arr


def _first_arrival(arr: np.ndarray) -> int:
    """First minute at which any passenger is released."""
    return int(np.nonzero(arr.any(axis=1))[0][0])


class _Model:
    """The assembled MIP plus the column bookkeeping needed to warm start it and read trips back."""

    def __init__(
        self,
        lp: highspy.HighsLp,
        first: int,
        y_cols: list[np.ndarray],
        b_cols: list[np.ndarray],
        sizes: tuple[int, int, int, int],
        durations: dict[int, int],
    ):
        self.lp = lp
        self.first = first
        self.y_cols = y_cols  # per route: (num_t,) y column or -1
        self.b_cols = b_cols  # per route: (num_t, P) b column or -1
        self.num_col = lp.num_col_
        self.sizes = sizes  # (ny, nb, nq, na)
        self.durations = durations  # route -> duration, for the active-shuttle columns of a warm start


def build_model(instance: dict, deadline: float | None = None, keep: tuple[int, ...] = ()) -> _Model | None:
    """Assembles the aggregate MIP; None when the instance is empty or too large for the time-expanded model.

    `keep`: routes that must stay in the model although another route dominates them (the warm start uses them).
    """
    arr = _arrivals_matrix(instance)
    if arr is None or not arr.any():
        return None
    fleet_size = int(instance["fleet_size"])
    cap = int(instance["capacity"])
    w_wait = int(instance["wait_weight"])
    w_ride = int(instance["ride_weight"])
    routes = instance["routes"]

    total = arr.sum(axis=0)
    first = _first_arrival(arr)
    num_t = arr.shape[0] - first
    cum = np.cumsum(arr[first:], axis=0)  # cum[dt, j]: passengers for j released by minute first + dt
    dem_stops = np.nonzero(total > 0)[0]
    n_dem = len(dem_stops)

    # Conservation row of (dt, j) for demanded stops, numbered rank(j) * num_t + dt; -1 elsewhere.
    cons_row = np.full((num_t, arr.shape[1]), -1, dtype=np.int64)
    cons_row[:, dem_stops] = np.arange(n_dem * num_t, dtype=np.int64).reshape(n_dem, num_t).T

    per_route = []
    allowed: set[int] | None = None
    try:  # the pipeline's own route pruning: exact, and only for catalogues of at most 1,500 distinct routes
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import solve as pipeline

        allowed = {int(k) for k in pipeline.build_routes(instance, total, arr.shape[1], cap)[1]} | set(keep)
    except Exception:
        allowed = {int(k) for k in keep}
    for k, rt in enumerate(routes):
        stops = np.asarray(rt["stops"], dtype=np.int64)
        if not np.any(total[stops] > 0):
            continue
        if k not in allowed:
            continue
        cum_stops = cum[:, stops]  # (num_t, P)
        max_board = np.minimum(cap * fleet_size, cum_stops.sum(axis=1))
        dt_pairs = np.nonzero(max_board > 0)[0]
        per_route.append(
            {
                "k": k,
                "stops": stops,
                "rides": np.asarray(rt["ride_times"], dtype=np.int64),
                "dur": int(rt["duration"]),
                "dt": dt_pairs,
                "max_board": max_board[dt_pairs],
            }
        )
        if deadline is not None and time.monotonic() > deadline:
            return None
    if not per_route:
        return None
    n_cap = sum(len(info["dt"]) for info in per_route)
    if n_cap > MAX_PAIRS:
        return None

    # Row blocks: capacity rows (one per active (t,k) pair), clique rows (one per minute), conservation rows.
    clique_base = n_cap
    cons_base = n_cap + num_t
    n_row = cons_base + n_dem * num_t

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    cost_parts: list[np.ndarray] = []
    ub_parts: list[np.ndarray] = []
    y_cols: list[np.ndarray | None] = [None] * len(routes)
    b_cols: list[np.ndarray | None] = [None] * len(routes)

    # Pass 1: y columns (all y first, so integrality is three contiguous blocks).
    clique_nnz = sum(len(info["dt"]) * (1 + info["dur"]) for info in per_route)
    sparse = clique_nnz > SPARSE_FROM_NNZ
    nnz_est = clique_nnz if not sparse else sum(2 * len(info["dt"]) for info in per_route)  # fleet rows
    if nnz_est > MAX_NONZEROS:
        return None
    ny = 0
    for info in per_route:
        dt_pairs = info["dt"]
        n_p = len(dt_pairs)
        y_ids = ny + np.arange(n_p, dtype=np.int64)
        info["y_ids"] = y_ids
        info["cap_rows"] = np.arange(ny, ny + n_p, dtype=np.int64)
        ny += n_p
        y_cols[info["k"]] = y_full = np.full(num_t, -1, dtype=np.int64)
        y_full[dt_pairs] = y_ids
        # -cap * y in its capacity row
        rows.append(info["cap_rows"])
        cols.append(y_ids)
        vals.append(np.full(n_p, -float(cap)))
        if sparse:
            # -y[t, k] leaves at t; +y[t, k] in row t + dur, where the shuttle is back (clipped to the horizon)
            rows.append(clique_base + dt_pairs)
            cols.append(y_ids)
            vals.append(np.full(n_p, -1.0))
            fwd = dt_pairs + info["dur"]
            inside = fwd < num_t
            rows.append(clique_base + fwd[inside])
            cols.append(y_ids[inside])
            vals.append(np.ones(int(inside.sum())))
        else:
            # +y in clique rows dt .. dt+dur-1 (clipped to the horizon)
            offsets = np.arange(info["dur"], dtype=np.int64)
            clique = dt_pairs[:, None] + offsets[None, :]
            inside = clique < num_t
            rows.append(clique_base + clique[inside])
            cols.append(np.repeat(y_ids, info["dur"])[inside.ravel()])
            vals.append(np.ones(int(inside.sum())))
        cost_parts.append(np.zeros(n_p))
        ub_parts.append(np.minimum(fleet_size, info["max_board"]).astype(np.float64))

    # Pass 2: b columns.
    nb = 0
    for info in per_route:
        dt_pairs = info["dt"]
        n_p, n_pos = len(dt_pairs), len(info["stops"])
        grid = np.broadcast_to(np.arange(n_pos), (n_p, n_pos))
        dt_idx = np.repeat(dt_pairs, n_pos).reshape(n_p, n_pos)
        stop_idx = np.broadcast_to(info["stops"], (n_p, n_pos))
        ub = np.minimum(cap * fleet_size, cum[dt_idx, stop_idx])
        mask = ub > 0
        sel = np.nonzero(mask.ravel())[0]
        b_ids = ny + nb + np.arange(len(sel), dtype=np.int64)
        nb += len(sel)
        b_full = np.full((num_t, n_pos), -1, dtype=np.int64)
        b_full[dt_idx.ravel()[sel], grid.ravel()[sel]] = b_ids
        b_cols[info["k"]] = b_full
        # +b in the capacity row of its pair
        rows.append(np.repeat(info["cap_rows"], n_pos)[mask.ravel()])
        cols.append(b_ids)
        vals.append(np.ones(len(sel)))
        # +b in the conservation row of (dt, stop)
        rows.append(cons_base + cons_row[dt_idx, stop_idx][mask])
        cols.append(b_ids)
        vals.append(np.ones(len(sel)))
        cost_parts.append((w_wait * (first + dt_pairs)[:, None] + w_ride * info["rides"][None, :])[mask].astype(np.float64))
        ub_parts.append(ub[mask].astype(np.float64))

    # Pass 3: queue variables Q[dt, j] for dt < num_t - 1 (nothing may still be waiting at the last departure).
    nq = n_dem * (num_t - 1)
    if nq:
        q_ids = ny + nb + np.arange(nq, dtype=np.int64).reshape(n_dem, num_t - 1)
        q_rows = cons_base + np.arange(n_dem * num_t, dtype=np.int64).reshape(n_dem, num_t)
        rows.append(q_rows[:, :-1].ravel())
        cols.append(q_ids.ravel())
        vals.append(np.ones(nq))
        rows.append(q_rows[:, 1:].ravel())
        cols.append(q_ids.ravel())
        vals.append(-np.ones(nq))
        cost_parts.append(np.zeros(nq))
        ub_parts.append(cum[:-1, dem_stops].T.ravel().astype(np.float64))

    # Pass 4: active shuttles a[t] in [0, M] for every minute (a[-1] = 0); only with the flow balance rows.
    na = num_t if sparse else 0
    if na:
        a_ids = ny + nb + nq + np.arange(na, dtype=np.int64)
        rows.append(clique_base + np.arange(na))
        cols.append(a_ids)
        vals.append(np.ones(na))
        rows.append(clique_base + np.arange(1, na))
        cols.append(a_ids[:-1])
        vals.append(-np.ones(na - 1))
        cost_parts.append(np.zeros(na))
        ub_parts.append(np.full(na, float(fleet_size)))

    n_col = ny + nb + nq + na
    if nnz_est + 2 * nb + 2 * nq > MAX_NONZEROS:
        return None
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_row, n_col)).tocsc()

    lp = highspy.HighsLp()
    lp.num_col_ = n_col
    lp.num_row_ = n_row
    lp.col_cost_ = np.concatenate(cost_parts)
    lp.col_lower_ = np.zeros(n_col)
    lp.col_upper_ = np.concatenate(ub_parts)
    rhs = arr[first:, dem_stops].T.ravel().astype(np.float64)
    if sparse:  # flow balance rows are equalities; the shuttles in flight are bounded by their columns
        fleet_lower, fleet_upper = np.zeros(num_t), np.zeros(num_t)
    else:
        fleet_lower, fleet_upper = np.full(num_t, -highspy.kHighsInf), np.full(num_t, float(fleet_size))
    lp.row_lower_ = np.concatenate([np.full(n_cap, -highspy.kHighsInf), fleet_lower, rhs])
    lp.row_upper_ = np.concatenate([np.zeros(n_cap), fleet_upper, rhs])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matrix.indptr.astype(np.int32)
    lp.a_matrix_.index_ = matrix.indices.astype(np.int32)
    lp.a_matrix_.value_ = matrix.data
    b_type = highspy.HighsVarType.kInteger if nb <= B_INTEGER_LIMIT else highspy.HighsVarType.kContinuous
    lp.integrality_ = [highspy.HighsVarType.kInteger] * ny + [b_type] * nb + [highspy.HighsVarType.kContinuous] * (nq + na)
    durations = {info["k"]: info["dur"] for info in per_route}
    return _Model(lp, first, y_cols, b_cols, (ny, nb, nq, na), durations)  # type: ignore[arg-type]


def _column_of(model: _Model, route: int, dt: int, pos: int | None) -> int:
    """Column index of y[dt, route] (pos None) or b[dt, route, pos]; -1 when the model has no such column."""
    table = model.y_cols if pos is None else model.b_cols
    if route < 0 or route >= len(table) or table[route] is None:
        return -1
    return int(table[route][dt] if pos is None else table[route][dt, pos])


def warm_start_vector(model: _Model, instance: dict, trips: list[dict]) -> list[float] | None:
    """Aggregates incumbent trips into the y/b columns; None when the incumbent does not fit the model."""
    vec = [0.0] * model.num_col
    for tr in trips:
        k = int(tr["route"])
        dt = int(tr["departure"]) - model.first
        y_col = _column_of(model, k, dt, None)
        if y_col < 0:
            return None
        vec[y_col] += 1.0
        for pos, q in enumerate(tr["board"]):
            if q <= 0:
                continue
            b_col = _column_of(model, k, dt, pos)
            if b_col < 0:
                return None
            vec[b_col] += float(q)
    ny, nb, nq, na = model.sizes
    if na:
        # active shuttles after each minute: a[t] is the sum of y over the trips in flight at t
        active = np.zeros(na)
        for k, dur in model.durations.items():
            y_row = model.y_cols[k]
            for dt in np.nonzero(y_row >= 0)[0]:
                y_t = vec[int(y_row[dt])]
                if y_t > 0:
                    active[dt : min(na, dt + dur)] += y_t
        vec[ny + nb + nq :] = active.tolist()
    return vec


def extract_trips(model: _Model, col_value: list[float], instance: dict) -> list[dict] | None:
    routes = instance["routes"]
    trip_boardings: list[tuple[int, int, list[int]]] = []
    for k, y_row in enumerate(model.y_cols):
        if y_row is None:
            continue
        b_row = model.b_cols[k]
        for dt in np.nonzero(y_row >= 0)[0]:
            if col_value[int(y_row[dt])] < 0.5:
                continue
            board = [round(col_value[int(b_row[dt, pos])]) if b_row[dt, pos] >= 0 else 0 for pos in range(b_row.shape[1])]
            if sum(board) > 0:
                trip_boardings.append((model.first + int(dt), k, board))
    if not trip_boardings:
        return None
    return split_and_assign(trip_boardings, int(instance["fleet_size"]), int(instance["capacity"]), routes)


class _IncumbentWriter:
    """Writes each improving MIP solution to `path` the moment it is found.

    The parent kills this process at its deadline, and HiGHS does not always stop in time to write its final
    result; this way the best plan found so far is always on disk. The file is written to a temporary name and
    renamed, so the parent never reads a half-written file.
    """

    def __init__(self, path: str, model: _Model, instance: dict, best: int | None):
        self.path = path
        self.model = model
        self.instance = instance
        self.best = best

    def __call__(self, event):
        sol = event.data_out.mip_solution
        if sol is None or len(sol) != self.model.num_col:
            return
        trips = extract_trips(self.model, list(sol), self.instance)
        obj = eval_trips(self.instance, trips) if trips is not None else None
        if obj is None or (self.best is not None and obj >= self.best):
            return
        self.best = int(obj)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as file:
            json.dump({"objective_value": int(obj), "trips": trips, "optimal": False}, file)
        os.replace(tmp, self.path)


def solve(
    instance: dict,
    budget_s: float,
    warm_trips: list[dict] | None = None,
    heuristic_effort: float = 0.25,
    threads: int = 2,
    incumbent_path: str | None = None,
) -> dict | None:
    """Runs the MIP within `budget_s` seconds of wall clock.

    Returns verified trips at least as good as the warm start, or None. With `incumbent_path`, every improving
    solution is written there as soon as it is found (see _IncumbentWriter).
    """
    start = time.monotonic()
    model = build_model(instance, deadline=start + 0.35 * budget_s, keep=tuple({int(tr["route"]) for tr in warm_trips or []}))
    if model is None:
        return None
    rem = budget_s - (time.monotonic() - start)
    if rem < 0.4:
        return None

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", max(0.2, rem - 0.6))
    h.setOptionValue("mip_heuristic_effort", float(heuristic_effort))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.99)
    h.setOptionValue("random_seed", 1)
    h.passModel(model.lp)

    warm_obj = None
    if warm_trips:
        vec = warm_start_vector(model, instance, warm_trips)
        if vec is not None:
            hs = highspy.HighsSolution()
            hs.col_value = vec
            h.setSolution(hs)
            warm_obj = eval_trips(instance, warm_trips)

    writer = None
    if incumbent_path:
        writer = _IncumbentWriter(incumbent_path, model, instance, warm_obj)
        h.enableCallbacks()
        h.cbMipImprovingSolution.subscribe(writer)

    h.run()
    info = h.getInfo()
    sol = h.getSolution()
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible or len(sol.col_value) != model.num_col:
        return None
    trips = extract_trips(model, list(sol.col_value), instance)
    obj = eval_trips(instance, trips) if trips is not None else None
    if obj is None or (warm_obj is not None and obj > warm_obj):
        return None
    bound = float(info.mip_dual_bound)
    return {
        "objective_value": int(obj),
        "trips": trips,
        "optimal": h.getModelStatus() == highspy.HighsModelStatus.kOptimal,
        "dual_bound": bound if np.isfinite(bound) else None,
        "wall_s": round(time.monotonic() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--warm", default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory-gb", type=float, default=0.0, help="Cap the address space; 0 leaves it unlimited.")
    args = parser.parse_args()
    if args.memory_gb > 0:
        import resource

        cap = int(args.memory_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    with open(args.instance) as file:
        inst = json.load(file)
    warm = None
    if args.warm:
        with open(args.warm) as file:
            warm = json.load(file).get("trips")
    result = solve(inst, args.time_limit, warm, threads=args.threads, incumbent_path=args.output)
    if result is not None:
        with open(args.output, "w") as file:
            json.dump(result, file)
