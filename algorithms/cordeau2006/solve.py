import math
import random
import time
from collections import deque


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    tl = float(time_limit_s)

    if tl >= 2.0:
        hard_deadline = t0 + max(0.8, min(tl - 1.5, tl * 0.88))
    else:
        hard_deadline = t0 + max(0.05, tl * 0.60)

    # ------------------------------------------------------------------
    # Parse instance
    # ------------------------------------------------------------------
    raw_nodes = instance.get("nodes", []) or []
    num_nodes = int(instance.get("num_nodes", len(raw_nodes)) or len(raw_nodes))

    max_nid = -1
    for nd in raw_nodes:
        try:
            v = int(nd.get("node_id", -1))
            if v > max_nid:
                max_nid = v
        except Exception:
            pass
    if max_nid >= num_nodes:
        num_nodes = max_nid + 1
    if num_nodes <= 0:
        num_nodes = len(raw_nodes)

    N = num_nodes
    K = int(instance.get("num_vehicles", 1))
    Q = int(instance.get("vehicle_capacity", 1))
    max_ride = float(instance.get("maximum_ride_time", 1.0e9))
    max_route_duration = float(
        instance.get(
            "maximum_route_duration",
            instance.get("planning_horizon", 1.0e9),
        )
    )

    xs = [0.0] * N
    ys = [0.0] * N
    earliest = [0.0] * N
    latest = [1.0e9] * N
    service = [0.0] * N
    qload = [0] * N
    node_type_arr = [""] * N
    user_id_raw = [None] * N
    paired_raw = [-1] * N
    present = bytearray(N)

    for nd in raw_nodes:
        try:
            nid = int(nd.get("node_id", -1))
        except Exception:
            continue
        if nid < 0 or nid >= N:
            continue
        present[nid] = 1
        xs[nid] = float(nd.get("x", 0.0) or 0.0)
        ys[nid] = float(nd.get("y", 0.0) or 0.0)
        earliest[nid] = float(nd.get("earliest_time", 0.0) or 0.0)
        latest[nid] = float(nd.get("latest_time", 1.0e9) or 1.0e9)
        service[nid] = float(nd.get("service_duration", 0.0) or 0.0)
        try:
            qload[nid] = int(round(float(nd.get("load", 0) or 0)))
        except Exception:
            qload[nid] = 0
        node_type_arr[nid] = str(nd.get("node_type", "")).lower()
        user_id_raw[nid] = nd.get("user_id", None)
        try:
            if nd.get("paired_node") is not None:
                paired_raw[nid] = int(nd.get("paired_node"))
        except Exception:
            paired_raw[nid] = -1

    origin = 0
    dest = N - 1 if N > 0 else 0

    for nid in range(N):
        if not present[nid]:
            continue
        nt = node_type_arr[nid]
        if "origin" in nt and "depot" in nt:
            origin = nid
        elif "origin" == nt:
            origin = nid
        elif "dest" in nt and "depot" in nt:
            dest = nid
        elif nt == "destination":
            dest = nid

    pickups = []
    dropoffs = []
    for nid in range(N):
        if not present[nid] or nid == origin or nid == dest:
            continue
        nt = node_type_arr[nid]
        if "pickup" in nt or nt in ("pick", "p"):
            pickups.append(nid)
        elif "drop" in nt or nt in ("delivery", "dropoff"):
            dropoffs.append(nid)
        else:
            if qload[nid] > 0:
                pickups.append(nid)
            elif qload[nid] < 0:
                dropoffs.append(nid)

    pickups.sort()
    dropoffs.sort()

    def uid_norm(v):
        if v is None:
            return None
        try:
            return int(v)
        except Exception:
            return str(v)

    drop_set = set(dropoffs)
    drops_by_uid = {}
    drops_by_paired = {}

    for dnode in dropoffs:
        key = uid_norm(user_id_raw[dnode])
        if key is not None:
            drops_by_uid.setdefault(key, []).append(dnode)
        pr = paired_raw[dnode]
        if pr >= 0:
            drops_by_paired.setdefault(pr, []).append(dnode)

    pair_node = [-1] * N
    is_pickup_node = [False] * N
    is_drop_node = [False] * N

    for p in pickups:
        is_pickup_node[p] = True
    for dnode in dropoffs:
        is_drop_node[dnode] = True

    used_drops = set()
    pnodes = []
    dnodes = []
    ruids = []

    for pnode in pickups:
        dnode = -1

        pr = paired_raw[pnode]
        if pr in drop_set and pr not in used_drops:
            dnode = pr

        if dnode < 0:
            for cand in drops_by_paired.get(pnode, []):
                if cand not in used_drops:
                    dnode = cand
                    break

        if dnode < 0:
            key = uid_norm(user_id_raw[pnode])
            for cand in drops_by_uid.get(key, []):
                if cand not in used_drops:
                    dnode = cand
                    break

        if dnode < 0:
            for cand in dropoffs:
                if cand not in used_drops:
                    dnode = cand
                    break

        if dnode < 0:
            continue

        used_drops.add(dnode)
        pair_node[pnode] = dnode
        pair_node[dnode] = pnode
        is_pickup_node[pnode] = True
        is_drop_node[dnode] = True

        pnodes.append(pnode)
        dnodes.append(dnode)

        uid = user_id_raw[pnode]
        if uid is None:
            uid = user_id_raw[dnode]
        if uid is None:
            uid = len(ruids) + 1
        try:
            ruids.append(int(uid))
        except Exception:
            ruids.append(str(uid))

    n = len(pnodes)
    full_mask = (1 << n) - 1 if n > 0 else 0

    req_of_node = [-1] * N
    pickup_req = [-1] * N

    for u in range(n):
        p = pnodes[u]
        dn = dnodes[u]
        req_of_node[p] = u
        req_of_node[dn] = u
        pickup_req[p] = u

    # ------------------------------------------------------------------
    # Precompute distances and feasibility tables
    # ------------------------------------------------------------------
    dist = [[0.0] * N for _ in range(N)]
    for i in range(N):
        xi = xs[i]
        yi = ys[i]
        row = dist[i]
        for j in range(i + 1, N):
            val = math.hypot(xi - xs[j], yi - ys[j])
            row[j] = val
            dist[j][i] = val

    rng = random.Random(20240517 + 1009 * n + 97 * K + 13 * N)

    def route_cost(seq):
        if not seq:
            return dist[origin][dest]
        prev = origin
        total = 0.0
        for nd in seq:
            total += dist[prev][nd]
            prev = nd
        total += dist[prev][dest]
        return total

    def total_cost(routes):
        s = 0.0
        for seq in routes:
            s += route_cost(seq)
        return s

    def seq_mask(seq):
        m = 0
        for nd in seq:
            rr = req_of_node[nd]
            if rr >= 0:
                m |= 1 << rr
        return m

    # ------------------------------------------------------------------
    # Route pool for set partitioning recombination
    # ------------------------------------------------------------------
    pool = {}
    POOL_CAP = 30000 if n > 120 else 35000

    def pool_add_seq(seq):
        if not seq:
            return
        mask = seq_mask(seq)
        if mask == 0:
            return
        c = route_cost(seq)
        old = pool.get(mask)
        if old is not None and c >= old[0] - 1.0e-9:
            return
        if old is None and len(pool) >= POOL_CAP:
            try:
                pool.pop(next(iter(pool)))
            except Exception:
                pass
        pool[mask] = (c, tuple(seq))

    # ------------------------------------------------------------------
    # Exact fixed-route temporal feasibility
    # ------------------------------------------------------------------
    FEAS_TOL = 1.0e-8
    RELAX_EPS = 1.0e-11

    def compute_schedule(seq):
        full = [origin]
        full.extend(seq)
        full.append(dest)
        m = len(full)
        if m < 2:
            return None

        load = 0
        open_pos = {}
        seen = set()
        pairs = []

        for i in range(1, m - 1):
            node = full[i]
            if node in seen:
                return None
            seen.add(node)

            if is_pickup_node[node]:
                if node in open_pos:
                    return None
                open_pos[node] = i
                load += qload[node]
            elif is_drop_node[node]:
                pnode = pair_node[node]
                a = open_pos.pop(pnode, None)
                if a is None:
                    return None
                pairs.append((a, i, pnode))
                load += qload[node]
            else:
                return None

            if load < 0 or load > Q:
                return None

        if open_pos or load != 0:
            return None

        pref = [0.0] * m
        for i in range(1, m):
            a = full[i - 1]
            b = full[i]
            pref[i] = pref[i - 1] + service[a] + dist[a][b]

        if pref[m - 1] > max_route_duration + FEAS_TOL:
            return None

        for a, b, pnode in pairs:
            low = pref[b] - pref[a] - service[pnode]
            if low > max_ride + FEAS_TOL:
                return None

        d = [latest[full[i]] for i in range(m)]
        for i in range(m):
            if d[i] < earliest[full[i]] - FEAS_TOL:
                return None

        for i in range(m - 2, -1, -1):
            a = full[i]
            b = full[i + 1]
            cand = d[i + 1] - service[a] - dist[a][b]
            if cand < d[i]:
                d[i] = cand
            if d[i] < earliest[a] - FEAS_TOL:
                return None

        ride_to = [-1] * m
        for a, b, pnode in pairs:
            ride_to[a] = b

        dq = deque()
        inq = [False] * m

        for a, b, pnode in pairs:
            nd = d[a] + service[pnode] + max_ride
            if nd < d[b] - RELAX_EPS:
                if nd < earliest[full[b]] - FEAS_TOL:
                    return None
                d[b] = nd
                if not inq[b]:
                    dq.append(b)
                    inq[b] = True

        if d[m - 1] > d[0] + max_route_duration + RELAX_EPS:
            nd = d[0] + max_route_duration
            if nd < earliest[full[m - 1]] - FEAS_TOL:
                return None
            d[m - 1] = nd
            if not inq[m - 1]:
                dq.append(m - 1)
                inq[m - 1] = True

        relax_total = 0
        relax_cap = m * m + 10 * m + 200

        while dq:
            u = dq.popleft()
            inq[u] = False
            du = d[u]

            if u > 0:
                v = u - 1
                nd = du - service[full[v]] - dist[full[v]][full[u]]
                if nd < d[v] - RELAX_EPS:
                    if nd < earliest[full[v]] - FEAS_TOL:
                        return None
                    d[v] = nd
                    relax_total += 1
                    if not inq[v]:
                        dq.append(v)
                        inq[v] = True

            rv = ride_to[u]
            if rv >= 0:
                pnode = full[u]
                nd = du + service[pnode] + max_ride
                if nd < d[rv] - RELAX_EPS:
                    if nd < earliest[full[rv]] - FEAS_TOL:
                        return None
                    d[rv] = nd
                    relax_total += 1
                    if not inq[rv]:
                        dq.append(rv)
                        inq[rv] = True

            if u == 0:
                v = m - 1
                nd = du + max_route_duration
                if nd < d[v] - RELAX_EPS:
                    if nd < earliest[full[v]] - FEAS_TOL:
                        return None
                    d[v] = nd
                    relax_total += 1
                    if not inq[v]:
                        dq.append(v)
                        inq[v] = True

            if relax_total > relax_cap:
                return None

        return d

    feas_cache = {}
    FEAS_CACHE_LIMIT = 60000 if n > 100 else 110000

    def route_feasible(seq):
        key = seq if isinstance(seq, tuple) else tuple(seq)
        got = feas_cache.get(key)
        if got is not None:
            return got
        ok = compute_schedule(key) is not None
        if len(feas_cache) >= FEAS_CACHE_LIMIT:
            feas_cache.clear()
        feas_cache[key] = ok
        return ok

    empty_ok = route_feasible(())

    arc_ok = [[False] * N for _ in range(N)]
    for i in range(N):
        base = earliest[i] + service[i]
        di = dist[i]
        row = arc_ok[i]
        for j in range(N):
            row[j] = base + di[j] <= latest[j] + FEAS_TOL

    # Relatedness ordering for destroy / swap operators.
    neighbors = [[] for _ in range(n)]
    for u in range(n):
        pu = pnodes[u]
        du = dnodes[u]
        arr = []
        for v in range(n):
            if v == u:
                continue
            pv = pnodes[v]
            dv = dnodes[v]
            score = (
                dist[pu][pv]
                + dist[du][dv]
                + 0.25 * (dist[pu][dv] + dist[du][pv])
                + 0.15 * (abs(earliest[pu] - earliest[pv]) + abs(earliest[du] - earliest[dv]))
            )
            arr.append((score, v))
        arr.sort(key=lambda z: z[0])
        neighbors[u] = [v for _, v in arr]

    if n > 0:
        avg_req_dist = sum(dist[pnodes[u]][dnodes[u]] for u in range(n)) / float(n)
    else:
        avg_req_dist = 1.0
    noise_amp = max(1.0, 0.15 * avg_req_dist)

    # ------------------------------------------------------------------
    # Insertion evaluation with strong safe pruning
    # ------------------------------------------------------------------
    def insertion_options(seq, u, limit=1):
        p = pnodes[u]
        dn = dnodes[u]
        qp = qload[p]

        if dist[p][dn] > max_ride + FEAS_TOL:
            return []

        s = seq if isinstance(seq, list) else list(seq)
        m = len(s)

        cum = [0] * (m + 1)
        for k in range(m):
            cum[k + 1] = cum[k] + qload[s[k]]

        seg = [0.0] * (m + 1)
        for k in range(m):
            nd = s[k]
            nxt = s[k + 1] if k + 1 < m else dest
            seg[k + 1] = seg[k] + service[nd] + dist[nd][nxt]

        # Forward earliest lower bounds on current route positions.
        E = [0.0] * m
        prev_node = origin
        tprev = earliest[origin]
        for k in range(m):
            nd = s[k]
            arr = tprev + service[prev_node] + dist[prev_node][nd]
            if arr < earliest[nd]:
                arr = earliest[nd]
            E[k] = arr
            tprev = arr
            prev_node = nd

        # Backward latest upper bounds on current route positions.
        B = [0.0] * m
        nxt_node = dest
        bn = latest[dest]
        for k in range(m - 1, -1, -1):
            nd = s[k]
            cand = bn - service[nd] - dist[nd][nxt_node]
            bk = latest[nd]
            if cand < bk:
                bk = cand
            B[k] = bk
            bn = bk
            nxt_node = nd

        cands = []

        for i in range(m + 1):
            prev = origin if i == 0 else s[i - 1]
            if not arc_ok[prev][p]:
                continue
            if cum[i] + qp > Q:
                continue

            if i == 0:
                dep_lb = earliest[origin] + service[origin] + dist[origin][p]
            else:
                dep_lb = E[i - 1] + service[s[i - 1]] + dist[s[i - 1]][p]

            p_low = earliest[p] if earliest[p] > dep_lb else dep_lb

            if i == m:
                # Only immediate pickup-drop insertion after the last node.
                if not (arc_ok[p][dn] and arc_ok[dn][dest]):
                    continue
                if dist[p][dn] > max_ride + FEAS_TOL:
                    continue
                bnext = latest[dest]
                pmax = latest[p]
                tlim = bnext - service[p] - dist[p][dn] - service[dn] - dist[dn][dest]
                if tlim < pmax:
                    pmax = tlim
                if p_low > pmax + FEAS_TOL:
                    continue

                dmax = latest[dn]
                tlim2 = bnext - service[dn] - dist[dn][dest]
                if tlim2 < dmax:
                    dmax = tlim2
                dmin = p_low + service[p] + dist[p][dn]
                if earliest[dn] > dmin:
                    dmin = earliest[dn]
                if dmin > dmax + FEAS_TOL:
                    continue

                delta = dist[prev][p] + dist[p][dn] + dist[dn][dest] - dist[prev][dest]
                cands.append((delta, i, i))
                continue

            next_i = s[i]
            bnext = B[i]

            # Immediate p,dn before s[i].
            if arc_ok[p][dn] and arc_ok[dn][next_i] and dist[p][dn] <= max_ride + FEAS_TOL:
                pmax = latest[p]
                tlim = bnext - service[p] - dist[p][dn] - service[dn] - dist[dn][next_i]
                if tlim < pmax:
                    pmax = tlim
                if p_low <= pmax + FEAS_TOL:
                    dmax = latest[dn]
                    tlim2 = bnext - service[dn] - dist[dn][next_i]
                    if tlim2 < dmax:
                        dmax = tlim2
                    dmin = p_low + service[p] + dist[p][dn]
                    if earliest[dn] > dmin:
                        dmin = earliest[dn]
                    if dmin <= dmax + FEAS_TOL:
                        delta = dist[prev][p] + dist[p][dn] + dist[dn][next_i] - dist[prev][next_i]
                        cands.append((delta, i, i))

            # Non-immediate: pickup before s[i], drop before some s[j], j > i.
            if not arc_ok[p][next_i]:
                continue

            pmax = latest[p]
            tlim = B[i] - service[p] - dist[p][next_i]
            if tlim < pmax:
                pmax = tlim
            if p_low > pmax + FEAS_TOL:
                continue

            segmax = cum[i]
            for j in range(i + 1, m + 1):
                cj = cum[j]
                if cj > segmax:
                    segmax = cj
                if segmax + qp > Q:
                    break

                prev_d = s[j - 1]
                next_j = dest if j == m else s[j]

                if not arc_ok[prev_d][dn] or not arc_ok[dn][next_j]:
                    continue

                ride_low = dist[p][next_i] + (seg[j] - seg[i]) - dist[prev_d][next_j] + dist[prev_d][dn]
                if ride_low > max_ride + FEAS_TOL:
                    continue

                bnextj = latest[dest] if j == m else B[j]
                dmax = latest[dn]
                tlim2 = bnextj - service[dn] - dist[dn][next_j]
                if tlim2 < dmax:
                    dmax = tlim2

                dmin = p_low + service[p] + ride_low
                if earliest[dn] > dmin:
                    dmin = earliest[dn]
                if dmin > dmax + FEAS_TOL:
                    continue

                delta = (
                    dist[prev][p]
                    + dist[p][next_i]
                    - dist[prev][next_i]
                    + dist[prev_d][dn]
                    + dist[dn][next_j]
                    - dist[prev_d][next_j]
                )
                cands.append((delta, i, j))

        if not cands:
            return []

        cands.sort(key=lambda z: z[0])

        res = []
        for delta, i, j in cands:
            if i == j:
                nr = s[:i] + [p, dn] + s[i:]
            else:
                nr = s[:i] + [p] + s[i:j] + [dn] + s[j:]
            if route_feasible(nr):
                res.append((delta, nr))
                if len(res) >= limit:
                    break

        return res

    def insertion_on_route(seq, u):
        opts = insertion_options(seq, u, 1)
        return opts[0] if opts else None

    # ------------------------------------------------------------------
    # Repair operators
    # ------------------------------------------------------------------
    def sorted_users(users, mode, rgen):
        arr = list(users)

        if mode in ("greedy", "noisy"):
            rgen.shuffle(arr)
        elif mode == "greedy_tw":
            arr.sort(
                key=lambda u: (
                    latest[pnodes[u]] + latest[dnodes[u]],
                    (latest[pnodes[u]] - earliest[pnodes[u]]) + (latest[dnodes[u]] - earliest[dnodes[u]]),
                )
            )
        elif mode == "greedy_early":
            rgen.shuffle(arr)
            arr.sort(
                key=lambda u: (
                    earliest[pnodes[u]] + earliest[dnodes[u]],
                    latest[dnodes[u]],
                )
            )
        elif mode == "greedy_tight":
            rgen.shuffle(arr)
            arr.sort(
                key=lambda u: (
                    (latest[pnodes[u]] - earliest[pnodes[u]]) + (latest[dnodes[u]] - earliest[dnodes[u]]),
                    latest[pnodes[u]],
                )
            )
        elif mode == "greedy_long":
            rgen.shuffle(arr)
            arr.sort(key=lambda u: -dist[pnodes[u]][dnodes[u]])
        elif mode == "greedy_platest":
            arr.sort(key=lambda u: (latest[pnodes[u]], latest[dnodes[u]]))
        elif mode == "greedy_dlatest":
            arr.sort(key=lambda u: (latest[dnodes[u]], latest[pnodes[u]]))
        else:
            rgen.shuffle(arr)

        return arr

    def repair_routes(routes, unassigned, mode, rgen, stop_t):
        if not unassigned:
            return True

        remaining = list(unassigned)
        num_r = len(routes)
        is_regret = mode.startswith("regret")

        if not is_regret:
            ordered = sorted_users(remaining, mode, rgen)
            for u in ordered:
                if time.monotonic() > stop_t:
                    return False

                best_score = None
                best_r = -1
                best_seq = None

                for r in range(num_r):
                    opts = insertion_options(routes[r], u, 1)
                    if not opts:
                        continue
                    delta, new_seq = opts[0]
                    score = delta
                    if mode == "noisy":
                        score += rgen.uniform(0.0, noise_amp)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_r = r
                        best_seq = new_seq

                if best_r < 0:
                    return False

                routes[best_r] = best_seq

            return True

        try:
            kreg = int(mode[6:])
        except Exception:
            kreg = 2
        if kreg < 2:
            kreg = 2

        caches = [{} for _ in range(num_r)]

        def get_ins(u, r):
            c = caches[r]
            if u in c:
                return c[u]
            vals = insertion_options(routes[r], u, 1)
            val = vals[0] if vals else None
            c[u] = val
            return val

        BIG = 1.0e9

        while remaining:
            if time.monotonic() > stop_t:
                return False

            chosen_u = -1
            chosen_r = -1
            chosen_seq = None
            chosen_score = -1.0e300

            for u in remaining:
                opts = []
                for r in range(num_r):
                    res = get_ins(u, r)
                    if res is not None:
                        delta, new_seq = res
                        opts.append((delta, r, new_seq))

                if not opts:
                    return False

                opts.sort(key=lambda z: z[0])
                base = opts[0][0]

                if len(opts) >= kreg:
                    reg = 0.0
                    for t in range(1, kreg):
                        reg += opts[t][0] - base
                    score = reg + rgen.random() * 1.0e-6
                else:
                    reg = (kreg - len(opts)) * BIG
                    if len(opts) > 1:
                        reg += opts[1][0] - base
                    score = reg - 1.0e-4 * latest[pnodes[u]] + rgen.random() * 1.0e-3

                if score > chosen_score:
                    chosen_score = score
                    chosen_u = u
                    chosen_r = opts[0][1]
                    chosen_seq = opts[0][2]

            if chosen_u < 0 or chosen_seq is None:
                return False

            routes[chosen_r] = chosen_seq
            caches[chosen_r].clear()
            remaining.remove(chosen_u)

        return True

    def partial_insert(routes, users, mode, rgen, stop_t):
        arr = sorted_users(list(users), mode, rgen)
        failed = []
        num_r = len(routes)

        for idx, u in enumerate(arr):
            if time.monotonic() > stop_t:
                failed.extend(arr[idx:])
                break

            best_score = None
            best_r = -1
            best_seq = None

            for r in range(num_r):
                opts = insertion_options(routes[r], u, 1)
                if not opts:
                    continue
                delta, new_seq = opts[0]
                score = delta
                if mode == "noisy":
                    score += rgen.uniform(0.0, noise_amp)
                if best_score is None or score < best_score:
                    best_score = score
                    best_r = r
                    best_seq = new_seq

            if best_r < 0:
                failed.append(u)
            else:
                routes[best_r] = best_seq

        return failed

    def remove_users(base_routes, selected):
        flags = bytearray(n)
        for u in selected:
            if 0 <= u < n:
                flags[u] = 1

        out = []
        for seq in base_routes:
            out.append([nd for nd in seq if not flags[req_of_node[nd]]])
        return out

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    all_users = list(range(n))

    def construct_initial(stop_t, rgen):
        if n == 0:
            return [[] for _ in range(K)]

        if n <= 60:
            modes = [
                "greedy_tw",
                "regret2",
                "regret3",
                "greedy_early",
                "greedy_tight",
                "greedy_platest",
                "greedy_dlatest",
                "greedy_long",
                "greedy",
                "noisy",
            ]
        else:
            modes = [
                "greedy_tw",
                "greedy_early",
                "greedy_tight",
                "regret2",
                "greedy_platest",
                "regret3",
                "greedy_long",
                "greedy",
                "noisy",
            ]

        if n <= 24:
            target_success = 5
        elif n <= 60:
            target_success = 4
        else:
            target_success = 3

        max_attempts = 28
        best_routes = None
        best_c = float("inf")
        successes = 0
        attempts = 0

        while attempts < max_attempts and time.monotonic() < stop_t:
            mode = modes[attempts % len(modes)]
            routes = [[] for _ in range(K)]

            if repair_routes(routes, all_users, mode, rgen, stop_t):
                successes += 1
                c = total_cost(routes)
                for seq in routes:
                    pool_add_seq(seq)
                if c < best_c - 1.0e-9:
                    best_c = c
                    best_routes = [list(r) for r in routes]
                if successes >= target_success:
                    break
            attempts += 1

        return best_routes

    def dfs_construct(order, stop_t, max_nodes=2500):
        routes = [[] for _ in range(K)]
        counter = [0]
        max_branch = min(5, max(3, K))

        def dfs(idx):
            if idx >= len(order):
                return True
            if counter[0] >= max_nodes or time.monotonic() > stop_t:
                return False

            counter[0] += 1
            u = order[idx]
            opts = []

            for k in range(K):
                cand_list = insertion_options(routes[k], u, 2)
                for delta, nr in cand_list:
                    opts.append((delta, k, nr))

            if not opts:
                return False

            opts.sort(key=lambda z: z[0])
            tried = 0

            for delta, k, nr in opts:
                if tried >= max_branch:
                    break
                if counter[0] >= max_nodes or time.monotonic() > stop_t:
                    return False
                tried += 1
                old = routes[k]
                routes[k] = nr
                if dfs(idx + 1):
                    return True
                routes[k] = old

            return False

        if dfs(0):
            return routes
        return None

    def construct_robust(stop_t, rgen):
        if n == 0:
            return [[] for _ in range(K)]

        start = time.monotonic()
        total = max(0.05, stop_t - start)

        # DFS construction for moderate sizes.
        if n <= 100:
            dfs_end = start + total * 0.35
            orders = [
                sorted(
                    all_users,
                    key=lambda u: (
                        (latest[pnodes[u]] - earliest[pnodes[u]]) + (latest[dnodes[u]] - earliest[dnodes[u]]),
                        latest[dnodes[u]],
                    ),
                ),
                sorted(
                    all_users,
                    key=lambda u: (earliest[pnodes[u]], earliest[dnodes[u]]),
                ),
                sorted(
                    all_users,
                    key=lambda u: (latest[pnodes[u]], latest[dnodes[u]]),
                ),
            ]
            rgen.shuffle(orders[1])

            for idx, order in enumerate(orders):
                now = time.monotonic()
                if now >= dfs_end:
                    break
                per_deadline = min(
                    dfs_end,
                    now + max(0.20, (dfs_end - now) / max(1, len(orders) - idx)),
                )
                mn = 2500 if n <= 50 else 1200
                res = dfs_construct(order, per_deadline, mn)
                if res is not None:
                    return res

        # Randomized repair attempts.
        repair_end = start + total * (0.65 if n <= 100 else 0.50)
        attempt = 0
        while time.monotonic() < repair_end:
            now = time.monotonic()
            mode = rgen.choice(
                [
                    "greedy_tw",
                    "greedy_early",
                    "greedy_tight",
                    "greedy",
                    "noisy",
                    "regret2",
                ]
            )
            routes = [[] for _ in range(K)]
            call_end = min(
                repair_end,
                now + max(0.25, (repair_end - now) * 0.5),
            )
            if repair_routes(routes, all_users, mode, rgen, call_end):
                return routes
            attempt += 1
            if attempt > 80:
                break

        # Iterative ejection fallback.
        if time.monotonic() < stop_t:
            routes = [[] for _ in range(K)]
            failed = partial_insert(routes, all_users, "greedy_tw", rgen, min(stop_t, time.monotonic() + 0.6))
            if not failed:
                return routes

            it = 0
            while failed and time.monotonic() < stop_t and it < 320:
                served = []
                for seq in routes:
                    for nd in seq:
                        if is_pickup_node[nd]:
                            served.append(req_of_node[nd])
                if not served:
                    break

                served_set = set(served)
                eject_n = min(
                    len(served),
                    max(2, min(n, len(failed) * 2 + it // 12)),
                )

                cand_e = []
                cand_set = set()
                if failed:
                    seed_f = failed[rng.randrange(len(failed))]
                    for v in neighbors[seed_f]:
                        if v in served_set and v not in cand_set:
                            cand_e.append(v)
                            cand_set.add(v)
                            if len(cand_e) >= eject_n:
                                break
                tries = 0
                while len(cand_e) < eject_n and tries < 8 * eject_n + 20:
                    v = served[rng.randrange(len(served))]
                    if v not in cand_set:
                        cand_e.append(v)
                        cand_set.add(v)
                    tries += 1

                ejected = cand_e
                base = remove_users(routes, ejected)
                cand_pool = list(failed) + list(ejected)
                rgen.shuffle(cand_pool)

                trial = [list(r) for r in base]
                call_end = min(stop_t, time.monotonic() + 0.7)
                mode = ("noisy", "greedy_tw", "greedy_early")[it % 3]
                new_failed = partial_insert(trial, cand_pool, mode, rgen, call_end)

                if len(new_failed) <= len(failed) or rgen.random() < 0.10:
                    routes = trial
                    failed = new_failed

                it += 1

            if not failed:
                return routes

        return None

    # ------------------------------------------------------------------
    # Local search operators
    # ------------------------------------------------------------------
    def intra_route_improve(
        seq,
        stop_t,
        allow_block=True,
        allow_swap=True,
        allow_reverse=False,
        max_rounds=5,
    ):
        cur = list(seq)
        if len(cur) < 2:
            return cur

        for _ in range(max_rounds):
            if time.monotonic() > stop_t:
                break

            basec = route_cost(cur)
            bestc = basec
            bestseq = None
            m = len(cur)

            block_lens = [1]
            if allow_block:
                block_lens.append(2)
                if m <= 28:
                    block_lens.append(3)
                if m <= 16:
                    block_lens.append(4)

            for blen in block_lens:
                if blen > m:
                    continue
                for a in range(0, m - blen + 1):
                    if time.monotonic() > stop_t:
                        break
                    block = cur[a : a + blen]
                    rem = cur[:a] + cur[a + blen :]
                    Lr = len(rem)
                    for b in range(Lr + 1):
                        if b == a:
                            continue
                        cand = rem[:b] + block + rem[b:]
                        cc = route_cost(cand)
                        if cc < bestc - 1.0e-9 and route_feasible(cand):
                            bestc = cc
                            bestseq = cand

            if allow_swap and m >= 2 and time.monotonic() <= stop_t:
                for a in range(m - 1):
                    if time.monotonic() > stop_t:
                        break
                    for b in range(a + 1, m):
                        cand = cur.copy()
                        cand[a], cand[b] = cand[b], cand[a]
                        cc = route_cost(cand)
                        if cc < bestc - 1.0e-9 and route_feasible(cand):
                            bestc = cc
                            bestseq = cand

            rev_limit = 24 if n <= 80 else 16
            if allow_reverse and m >= 3 and m <= rev_limit and time.monotonic() <= stop_t:
                for a in range(m - 1):
                    if time.monotonic() > stop_t:
                        break
                    for b in range(a + 3, m + 1):
                        cand = cur[:a] + cur[a:b][::-1] + cur[b:]
                        cc = route_cost(cand)
                        if cc < bestc - 1.0e-9 and route_feasible(cand):
                            bestc = cc
                            bestseq = cand

            if bestseq is None:
                break

            cur = bestseq
            pool_add_seq(cur)

        return cur

    def vnd_relocate(routes, stop_t, max_passes=2):
        moves = 0

        for _ in range(max_passes):
            if time.monotonic() > stop_t:
                break

            owner = [-1] * n
            for r, seq in enumerate(routes):
                for nd in seq:
                    if is_pickup_node[nd]:
                        owner[req_of_node[nd]] = r

            improved = False

            for u in range(n):
                if time.monotonic() > stop_t:
                    return moves

                r = owner[u]
                if r < 0:
                    continue

                p = pnodes[u]
                dn = dnodes[u]
                old_seq = routes[r]
                old_c = route_cost(old_seq)
                without = [nd for nd in old_seq if nd != p and nd != dn]
                c_without = route_cost(without)
                save = old_c - c_without

                best_delta = None
                best_r = -1
                best_new = None

                res = insertion_on_route(without, u)
                if res is not None:
                    delta, new_seq = res
                    if save - delta > 1.0e-7:
                        best_delta = delta
                        best_r = r
                        best_new = new_seq

                can_leave = empty_ok or len(without) > 0
                if can_leave:
                    for r2 in range(K):
                        if r2 == r:
                            continue
                        res2 = insertion_on_route(routes[r2], u)
                        if res2 is None:
                            continue
                        delta2, new_seq2 = res2
                        if save - delta2 > 1.0e-7:
                            if best_delta is None or delta2 < best_delta - 1.0e-9:
                                best_delta = delta2
                                best_r = r2
                                best_new = new_seq2

                if best_r >= 0 and best_new is not None:
                    if best_r == r:
                        routes[r] = best_new
                    else:
                        routes[r] = without
                        routes[best_r] = best_new
                        owner[u] = best_r
                    pool_add_seq(routes[r])
                    if best_r != r:
                        pool_add_seq(routes[best_r])
                    improved = True
                    moves += 1

            if not improved:
                break

        return moves

    def vnd_swap(routes, stop_t, max_neigh=10, full=False):
        if n < 2:
            return 0

        owner = [-1] * n
        for r, seq in enumerate(routes):
            for nd in seq:
                if is_pickup_node[nd]:
                    owner[req_of_node[nd]] = r

        moves = 0

        for u in range(n):
            if time.monotonic() > stop_t:
                return moves

            if full:
                iter_vs = range(u + 1, n)
            else:
                iter_vs = [v for v in neighbors[u][:max_neigh] if v > u]

            for v in iter_vs:
                if time.monotonic() > stop_t:
                    return moves

                r1 = owner[u]
                r2 = owner[v]
                if r1 < 0 or r2 < 0 or r1 == r2:
                    continue

                pu = pnodes[u]
                du = dnodes[u]
                pv = pnodes[v]
                dv = dnodes[v]

                old_pair = route_cost(routes[r1]) + route_cost(routes[r2])

                a_without = [nd for nd in routes[r1] if nd != pu and nd != du]
                b_without = [nd for nd in routes[r2] if nd != pv and nd != dv]

                rv = insertion_on_route(a_without, v)
                if rv is None:
                    continue
                ru = insertion_on_route(b_without, u)
                if ru is None:
                    continue

                new_pair = route_cost(rv[1]) + route_cost(ru[1])
                if new_pair < old_pair - 1.0e-7:
                    routes[r1] = rv[1]
                    routes[r2] = ru[1]
                    owner[u] = r2
                    owner[v] = r1
                    pool_add_seq(routes[r1])
                    pool_add_seq(routes[r2])
                    moves += 1

        return moves

    def closed_cuts(seq):
        cuts = [0]
        load = 0
        for idx, nd in enumerate(seq, start=1):
            load += qload[nd]
            if load == 0:
                cuts.append(idx)
        if not cuts or cuts[-1] != len(seq):
            cuts.append(len(seq))
        return cuts

    def vnd_cross(routes, stop_t, max_rounds=1):
        moves = 0

        for _ in range(max_rounds):
            if time.monotonic() > stop_t:
                break

            any_move = False

            for a in range(K):
                for b in range(a + 1, K):
                    if time.monotonic() > stop_t:
                        return moves

                    A = routes[a]
                    B = routes[b]
                    if not A and not B:
                        continue

                    cutsA = closed_cuts(A)
                    cutsB = closed_cuts(B)
                    lenA = len(A)
                    lenB = len(B)

                    best_delta = -1.0e-7
                    bestA = None
                    bestB = None

                    for i in cutsA:
                        A_prev = origin if i == 0 else A[i - 1]
                        A_next = dest if i == lenA else A[i]
                        origA = dist[A_prev][A_next]

                        for j in cutsB:
                            B_prev = origin if j == 0 else B[j - 1]
                            B_next = dest if j == lenB else B[j]

                            delta = dist[A_prev][B_next] + dist[B_prev][A_next] - origA - dist[B_prev][B_next]
                            if delta >= best_delta - 1.0e-12:
                                continue

                            newA = A[:i] + B[j:]
                            newB = B[:j] + A[i:]

                            if route_feasible(newA) and route_feasible(newB):
                                best_delta = delta
                                bestA = newA
                                bestB = newB

                    if bestA is not None and bestB is not None:
                        routes[a] = bestA
                        routes[b] = bestB
                        pool_add_seq(bestA)
                        pool_add_seq(bestB)
                        moves += 1
                        any_move = True

            if not any_move:
                break

        return moves

    def rebuild_single_route(seq, stop_t):
        if len(seq) < 4:
            return seq

        users = []
        for nd in seq:
            if is_pickup_node[nd] and req_of_node[nd] >= 0:
                users.append(req_of_node[nd])

        if len(users) < 2:
            return seq

        oldc = route_cost(seq)
        bestc = oldc
        best_seq = list(seq)

        orders = [
            sorted(
                users,
                key=lambda u: (
                    latest[pnodes[u]] + latest[dnodes[u]],
                    (latest[pnodes[u]] - earliest[pnodes[u]]) + (latest[dnodes[u]] - earliest[dnodes[u]]),
                ),
            ),
            sorted(
                users,
                key=lambda u: (
                    earliest[pnodes[u]] + earliest[dnodes[u]],
                    latest[dnodes[u]],
                ),
            ),
            sorted(
                users,
                key=lambda u: (
                    (latest[pnodes[u]] - earliest[pnodes[u]]) + (latest[dnodes[u]] - earliest[dnodes[u]]),
                    latest[pnodes[u]],
                ),
            ),
        ]

        for order in orders:
            if time.monotonic() > stop_t:
                break
            cur = []
            ok = True
            for u in order:
                if time.monotonic() > stop_t:
                    ok = False
                    break
                res = insertion_on_route(cur, u)
                if res is None:
                    ok = False
                    break
                cur = res[1]
            if ok and route_feasible(cur):
                c = route_cost(cur)
                if c < bestc - 1.0e-7:
                    bestc = c
                    best_seq = cur

        return best_seq

    def two_route_rebuild(routes, stop_t):
        if K < 2:
            return 0

        moves = 0

        for a in range(K):
            if time.monotonic() > stop_t:
                break
            for b in range(a + 1, K):
                if time.monotonic() > stop_t:
                    break

                A = routes[a]
                B = routes[b]
                if not A and not B:
                    continue

                users = []
                for nd in A:
                    if is_pickup_node[nd] and req_of_node[nd] >= 0:
                        users.append(req_of_node[nd])
                for nd in B:
                    if is_pickup_node[nd] and req_of_node[nd] >= 0:
                        users.append(req_of_node[nd])

                if not users or len(users) > 28:
                    continue

                old = route_cost(A) + route_cost(B)
                sub = [[], []]
                now = time.monotonic()
                local_deadline = min(
                    stop_t,
                    now + max(0.06, min(0.45, (stop_t - now) * 0.30)),
                )

                if repair_routes(sub, users, "regret2", rng, local_deadline):
                    if (not empty_ok) and (not sub[0] or not sub[1]):
                        continue
                    if not route_feasible(sub[0]) or not route_feasible(sub[1]):
                        continue
                    newc = route_cost(sub[0]) + route_cost(sub[1])
                    if newc < old - 1.0e-7:
                        routes[a] = sub[0]
                        routes[b] = sub[1]
                        pool_add_seq(sub[0])
                        pool_add_seq(sub[1])
                        moves += 1

        return moves

    def polish(routes, stop_t, level=2):
        rts = [list(r) for r in routes]
        if time.monotonic() >= stop_t:
            return rts, total_cost(rts)

        max_loops = 4 if level >= 2 else 2

        for loop_no in range(max_loops):
            if time.monotonic() >= stop_t:
                break

            c_before = total_cost(rts)

            for k in range(K):
                if time.monotonic() >= stop_t:
                    break
                rts[k] = intra_route_improve(
                    rts[k],
                    stop_t,
                    allow_block=(level >= 2),
                    allow_swap=True,
                    allow_reverse=(level >= 2),
                    max_rounds=(5 if level >= 2 else 3),
                )

            vnd_relocate(
                rts,
                stop_t,
                max_passes=(2 if level >= 2 else 1),
            )

            if level >= 2 and time.monotonic() < stop_t:
                max_neigh = 12 if n <= 80 else (8 if n <= 140 else 6)
                vnd_swap(
                    rts,
                    stop_t,
                    max_neigh=max_neigh,
                    full=(n <= 40),
                )

            if level >= 2 and time.monotonic() < stop_t:
                vnd_cross(rts, stop_t, max_rounds=1)

            if level >= 3 and loop_no <= 1 and n <= 120 and time.monotonic() < stop_t - 0.05:
                for k in range(K):
                    if time.monotonic() >= stop_t - 0.03:
                        break
                    rts[k] = rebuild_single_route(rts[k], stop_t)

                if n <= 60 and time.monotonic() < stop_t - 0.05:
                    two_route_rebuild(rts, stop_t)

            if time.monotonic() < stop_t:
                vnd_relocate(rts, stop_t, max_passes=1)

            c_after = total_cost(rts)
            if c_after >= c_before - 1.0e-7:
                break

        for seq in rts:
            pool_add_seq(seq)

        return rts, total_cost(rts)

    # ------------------------------------------------------------------
    # HiGHS set-partitioning master
    # ------------------------------------------------------------------
    def run_highs_mip(
        ncols,
        costs,
        lbs,
        ubs,
        int_indices,
        row_lbs,
        row_ubs,
        starts,
        indices,
        values,
        tlim,
        gap=0.0003,
        initial_solution=None,
    ):
        if ncols <= 0 or tlim <= 0.01:
            return None

        try:
            import highspy
            import numpy as np
        except Exception:
            return None

        nrows = len(row_lbs)
        nnz = len(indices)

        for mode in range(3):
            try:
                h = highspy.Highs()
                try:
                    h.setOptionValue("output_flag", False)
                except Exception:
                    pass
                try:
                    h.setOptionValue("threads", 2)
                except Exception:
                    pass
                try:
                    h.setOptionValue("time_limit", float(max(0.02, tlim)))
                except Exception:
                    pass
                try:
                    h.setOptionValue("mip_rel_gap", float(gap))
                except Exception:
                    pass

                if mode == 0:
                    c = np.asarray(costs, dtype=np.float64)
                    clb = np.asarray(lbs, dtype=np.float64)
                    cub = np.asarray(ubs, dtype=np.float64)
                    h.addCols(
                        ncols,
                        c,
                        clb,
                        cub,
                        0,
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.float64),
                    )
                    if nrows > 0:
                        rlb = np.asarray(row_lbs, dtype=np.float64)
                        rub = np.asarray(row_ubs, dtype=np.float64)
                        st = np.asarray(starts, dtype=np.int32)
                        ix = np.asarray(indices, dtype=np.int32) if nnz > 0 else np.empty(0, dtype=np.int32)
                        vv = np.asarray(values, dtype=np.float64) if nnz > 0 else np.empty(0, dtype=np.float64)
                        h.addRows(nrows, rlb, rub, nnz, st, ix, vv)

                elif mode == 1:
                    h.addCols(
                        ncols,
                        [float(x) for x in costs],
                        [float(x) for x in lbs],
                        [float(x) for x in ubs],
                        0,
                        [],
                        [],
                        [],
                    )
                    if nrows > 0:
                        h.addRows(
                            nrows,
                            [float(x) for x in row_lbs],
                            [float(x) for x in row_ubs],
                            int(nnz),
                            [int(x) for x in starts],
                            [int(x) for x in indices],
                            [float(x) for x in values],
                        )

                else:
                    lp = highspy.HighsLp()
                    lp.num_col_ = int(ncols)
                    lp.num_row_ = int(nrows)
                    lp.col_cost_ = np.asarray(costs, dtype=np.float64)
                    lp.col_lower_ = np.asarray(lbs, dtype=np.float64)
                    lp.col_upper_ = np.asarray(ubs, dtype=np.float64)
                    lp.row_lower_ = np.asarray(row_lbs, dtype=np.float64)
                    lp.row_upper_ = np.asarray(row_ubs, dtype=np.float64)
                    try:
                        fmt = getattr(highspy, "MatrixFormat", None)
                        lp.a_matrix_.format_ = fmt.kRowwise if fmt is not None else 1
                    except Exception:
                        pass
                    lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
                    lp.a_matrix_.index_ = np.asarray(indices, dtype=np.int32) if nnz > 0 else np.empty(0, dtype=np.int32)
                    lp.a_matrix_.value_ = np.asarray(values, dtype=np.float64) if nnz > 0 else np.empty(0, dtype=np.float64)
                    try:
                        lp.a_matrix_.num_col_ = int(ncols)
                        lp.a_matrix_.num_row_ = int(nrows)
                    except Exception:
                        pass
                    h.passModel(lp)

                if len(int_indices) > 0:
                    ii = [int(x) for x in int_indices]
                    try:
                        h.changeColsIntegrality(
                            len(ii),
                            ii,
                            [highspy.HighsVarType.kInteger] * len(ii),
                        )
                    except Exception:
                        try:
                            for jj in ii:
                                h.changeColIntegrality(
                                    jj,
                                    highspy.HighsVarType.kInteger,
                                )
                        except Exception:
                            pass

                if initial_solution is not None:
                    try:
                        hs = highspy.HighsSolution()
                        hs.col_value = np.asarray(initial_solution, dtype=np.float64)
                        h.setSolution(hs)
                    except Exception:
                        try:
                            h.setSolution([float(x) for x in initial_solution])
                        except Exception:
                            pass

                h.run()
                sol = h.getSolution()
                vals = list(sol.col_value)
                if len(vals) != ncols:
                    continue

                ok = True
                for v in vals:
                    if not math.isfinite(float(v)):
                        ok = False
                        break
                if not ok:
                    continue

                return vals

            except Exception:
                continue

        return None

    def solve_master(tlim, incumbent_routes):
        if n <= 0 or tlim <= 0.02 or not pool:
            return None

        for seq in incumbent_routes:
            pool_add_seq(seq)

        forced_masks = set()
        for seq in incumbent_routes:
            if seq:
                forced_masks.add(seq_mask(seq))

        items_all = [(mask, cost, seq) for mask, (cost, seq) in pool.items()]
        if not items_all:
            return None

        if n <= 20:
            max_cols = 8000
        elif n <= 60:
            max_cols = 6000
        elif n <= 120:
            max_cols = 4500
        else:
            max_cols = 3000

        empty_cost = dist[origin][dest]

        if len(items_all) > max_cols:
            eff_sorted = sorted(
                items_all,
                key=lambda it: (it[1] - empty_cost) / max(1, it[0].bit_count()),
            )

            selected = []
            sel_masks = set()

            def add_raw(it):
                if len(selected) >= max_cols:
                    return False
                mm = it[0]
                if mm in sel_masks:
                    return False
                sel_masks.add(mm)
                selected.append(it)
                return True

            for mask in forced_masks:
                got = pool.get(mask)
                if got is not None:
                    add_raw((mask, got[0], got[1]))

            reserve_alt = min(2 * n, max(0, max_cols - len(selected)))
            top_limit = max(len(selected), max_cols - reserve_alt)

            for it in eff_sorted:
                if len(selected) >= top_limit:
                    break
                add_raw(it)

            # Best few route columns for each user.
            best_by_user = [[] for _ in range(n)]
            for it in eff_sorted:
                mm = it[0]
                while mm:
                    lsb = mm & -mm
                    u = lsb.bit_length() - 1
                    if 0 <= u < n and len(best_by_user[u]) < 3:
                        best_by_user[u].append(it)
                    mm ^= lsb

            cnt = [0] * n
            for it in selected:
                mm = it[0]
                while mm:
                    lsb = mm & -mm
                    u = lsb.bit_length() - 1
                    if 0 <= u < n:
                        cnt[u] += 1
                    mm ^= lsb

            for u in range(n):
                need = 2 - cnt[u]
                if need <= 0:
                    continue
                for it in best_by_user[u]:
                    if need <= 0 or len(selected) >= max_cols:
                        break
                    if it[0] in sel_masks:
                        continue
                    if add_raw(it):
                        mm = it[0]
                        while mm:
                            lsb = mm & -mm
                            v = lsb.bit_length() - 1
                            if 0 <= v < n:
                                cnt[v] += 1
                            mm ^= lsb
                        need -= 1

            rem_slots = max_cols - len(selected)
            if rem_slots > 0:
                rest = [it for it in items_all if it[0] not in sel_masks]
                if rest:
                    take = min(rem_slots, len(rest))
                    if take >= len(rest):
                        chosen_rest = rest
                    else:
                        rest_sorted = sorted(
                            rest,
                            key=lambda it: (it[1] - empty_cost) / max(1, it[0].bit_count()),
                        )
                        nt = int(take * 0.35)
                        chosen_rest = rest_sorted[:nt]
                        rem_rest = rest_sorted[nt:]
                        need2 = take - len(chosen_rest)
                        if need2 > 0 and rem_rest:
                            if need2 >= len(rem_rest):
                                chosen_rest.extend(rem_rest)
                            else:
                                rr = random.Random(987654 + 31 * n + len(rem_rest))
                                chosen_rest.extend(rr.sample(rem_rest, need2))
                    for it in chosen_rest:
                        add_raw(it)

            items = selected
        else:
            items = items_all

        mcols = len(items)
        if mcols == 0:
            return None

        col_cost = [it[1] - empty_cost for it in items]
        col_lb = [0.0] * mcols
        col_ub = [1.0] * mcols

        user_cols = [[] for _ in range(n)]
        for j, (mask, cost, seq) in enumerate(items):
            mm = mask
            while mm:
                lsb = mm & -mm
                u = lsb.bit_length() - 1
                if 0 <= u < n:
                    user_cols[u].append(j)
                mm ^= lsb

        for u in range(n):
            if not user_cols[u]:
                return None

        NEG = -1.0e20
        row_lbs = [1.0] * n
        row_ubs = [1.0] * n

        if empty_ok:
            row_lbs.append(NEG)
            row_ubs.append(float(K))
        else:
            row_lbs.append(float(K))
            row_ubs.append(float(K))

        starts = [0]
        indices = []
        vals = []

        for u in range(n):
            for j in user_cols[u]:
                indices.append(j)
                vals.append(1.0)
            starts.append(len(indices))

        for j in range(mcols):
            indices.append(j)
            vals.append(1.0)
        starts.append(len(indices))

        init_sol = [1.0 if items[j][0] in forced_masks else 0.0 for j in range(mcols)]

        sol = run_highs_mip(
            mcols,
            col_cost,
            col_lb,
            col_ub,
            list(range(mcols)),
            row_lbs,
            row_ubs,
            starts,
            indices,
            vals,
            tlim,
            gap=0.00025,
            initial_solution=init_sol,
        )

        if sol is None:
            return None

        selected_routes = []
        cover = 0
        count = 0

        for j, v in enumerate(sol):
            if v > 0.5:
                mask, cost, seq = items[j]
                if cover & mask:
                    return None
                cover |= mask
                selected_routes.append(list(seq))
                count += 1
                if count > K:
                    return None

        if cover != full_mask or count == 0:
            return None
        if not empty_ok and count != K:
            return None

        for seq in selected_routes:
            if not route_feasible(seq):
                return None

        new_routes = [list(seq) for seq in selected_routes]
        while len(new_routes) < K:
            new_routes.append([])

        return new_routes, total_cost(new_routes)

    # ------------------------------------------------------------------
    # ALNS destroy operators
    # ------------------------------------------------------------------
    def random_remove(q, routes, owner):
        q = min(q, n)
        if q <= 0:
            return []
        return rng.sample(range(n), q)

    def related_remove(q, routes, owner):
        q = min(q, n)
        if q <= 0:
            return []

        seed = rng.randrange(n)
        selected = [seed]
        rem = set(range(n))
        rem.remove(seed)

        while len(selected) < q and rem:
            ref = selected[rng.randrange(len(selected))]
            cand = [v for v in neighbors[ref] if v in rem]
            if not cand:
                cand = list(rem)
            idx = int((rng.random() ** 3.0) * len(cand))
            if idx >= len(cand):
                idx = len(cand) - 1
            chosen = cand[idx]
            selected.append(chosen)
            rem.remove(chosen)

        return selected

    def worst_remove(q, routes, owner):
        q = min(q, n)
        if q <= 0:
            return []

        cands = []
        for u in range(n):
            r = owner[u] if owner is not None else -1
            if r < 0:
                continue
            seq = routes[r]
            p = pnodes[u]
            dn = dnodes[u]
            if p not in seq or dn not in seq:
                continue
            without = [x for x in seq if x != p and x != dn]
            saving = route_cost(seq) - route_cost(without)
            cands.append((saving, u))

        cands.sort(key=lambda z: z[0], reverse=True)
        selected = []

        while cands and len(selected) < q:
            idx = int((rng.random() ** 3.0) * len(cands))
            if idx >= len(cands):
                idx = len(cands) - 1
            _, u = cands.pop(idx)
            selected.append(u)

        return selected

    def route_remove(q, routes, owner):
        q = min(q, n)
        nonempty = [r for r in range(K) if routes[r]]
        if not nonempty:
            return random_remove(q, routes, owner)

        r = nonempty[rng.randrange(len(nonempty))]
        users = []
        for nd in routes[r]:
            if is_pickup_node[nd]:
                users.append(req_of_node[nd])

        if len(users) > q:
            selected = rng.sample(users, q)
        else:
            selected = list(users)

        if len(selected) < q:
            used = set(selected)
            rest = [u for u in range(n) if u not in used]
            rng.shuffle(rest)
            selected.extend(rest[: q - len(selected)])

        return selected

    def route_pair_remove(q, routes, owner):
        q = min(q, n)
        nonempty = [r for r in range(K) if routes[r]]
        if len(nonempty) < 2:
            return route_remove(q, routes, owner)

        r1, r2 = rng.sample(nonempty, 2)
        users = []
        for r in (r1, r2):
            for nd in routes[r]:
                if is_pickup_node[nd]:
                    users.append(req_of_node[nd])

        if len(users) > q:
            selected = rng.sample(users, q)
        else:
            selected = list(users)

        if len(selected) < q:
            used = set(selected)
            rest = [u for u in range(n) if u not in used]
            rng.shuffle(rest)
            selected.extend(rest[: q - len(selected)])

        return selected

    def cluster_remove(q, routes, owner):
        q = min(q, n)
        if q <= 0:
            return []

        seed = rng.randrange(n)
        selected = [seed]
        rem = set(range(n))
        rem.remove(seed)

        ps = pnodes[seed]
        ds = dnodes[seed]
        cps = 0.5 * (earliest[ps] + latest[ps])
        cds = 0.5 * (earliest[ds] + latest[ds])

        while len(selected) < q and rem:
            scored = []
            for v in rem:
                pv = pnodes[v]
                dv = dnodes[v]
                cpv = 0.5 * (earliest[pv] + latest[pv])
                cdv = 0.5 * (earliest[dv] + latest[dv])
                sc = abs(cps - cpv) + abs(cds - cdv) + 0.15 * dist[ps][pv] + 0.10 * dist[ds][dv]
                scored.append((sc, v))

            scored.sort(key=lambda z: z[0])
            idx = int((rng.random() ** 2.5) * len(scored))
            if idx >= len(scored):
                idx = len(scored) - 1
            chosen = scored[idx][1]
            selected.append(chosen)
            rem.remove(chosen)

        return selected

    def sequence_remove(q, routes, owner):
        q = min(q, n)
        if q <= 0:
            return []

        seed = rng.randrange(n)
        r = owner[seed] if owner is not None else -1
        if r < 0:
            return random_remove(q, routes, owner)

        seq = routes[r]
        seq_users = []
        seed_pos = 0

        for pos, nd in enumerate(seq):
            if is_pickup_node[nd]:
                u = req_of_node[nd]
                seq_users.append((pos, u))
                if u == seed:
                    seed_pos = pos

        if not seq_users:
            return random_remove(q, routes, owner)

        seq_users.sort(key=lambda z: abs(z[0] - seed_pos))
        selected = [u for _, u in seq_users[: min(q, len(seq_users))]]

        if len(selected) < q:
            used = set(selected)
            rest = [u for u in range(n) if u not in used]
            rng.shuffle(rest)
            selected.extend(rest[: q - len(selected)])

        return selected

    def choose_weighted(weights):
        total_w = sum(weights)
        if total_w <= 0.0:
            return rng.randrange(len(weights))
        x = rng.random() * total_w
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if x <= acc:
                return i
        return len(weights) - 1

    # ------------------------------------------------------------------
    # Validation / output
    # ------------------------------------------------------------------
    def routes_valid(routes):
        if routes is None or len(routes) != K:
            return False

        cover = 0
        for seq in routes:
            if not route_feasible(seq):
                return False
            m = seq_mask(seq)
            if m == 0:
                if seq:
                    return False
                continue
            if cover & m:
                return False
            cover |= m

        return cover == full_mask

    def build_output(routes):
        if not routes_valid(routes):
            return None

        routes_out = {}
        service_times = {}
        node_time = [None] * N
        obj = 0.0

        for k in range(K):
            seq = routes[k]
            full = [origin] + list(seq) + [dest]
            times = compute_schedule(seq)
            if times is None:
                return None

            routes_out[str(k)] = [int(nd) for nd in full]
            service_times[f"depot_start_{k}"] = float(times[0])
            service_times[f"depot_end_{k}"] = float(times[-1])

            for idx, nd in enumerate(seq, start=1):
                tv = float(times[idx])
                service_times[str(int(nd))] = tv
                node_time[nd] = tv

            for z in range(len(full) - 1):
                obj += dist[full[z]][full[z + 1]]

        ride_times = {}
        for u in range(n):
            p = pnodes[u]
            dn = dnodes[u]
            tp = node_time[p]
            td = node_time[dn]
            if tp is None or td is None:
                return None
            rt = float(td - (tp + service[p]))
            ride_times[str(ruids[u])] = rt

        if not math.isfinite(obj):
            return None
        for v in service_times.values():
            if not math.isfinite(v):
                return None
        for v in ride_times.values():
            if not math.isfinite(v):
                return None

        return {
            "objective_value": float(obj),
            "routes": routes_out,
            "service_times": service_times,
            "ride_times": ride_times,
        }

    def last_resort_dict():
        routes_out = {}
        st = {}
        rt = {}

        for k in range(K):
            routes_out[str(k)] = [int(origin), int(dest)]
            st[f"depot_start_{k}"] = float(earliest[origin])
            st[f"depot_end_{k}"] = float(latest[dest])

        for u in range(n):
            p = pnodes[u]
            dn = dnodes[u]
            st[str(int(p))] = float(earliest[p])
            st[str(int(dn))] = float(earliest[dn])
            rt[str(ruids[u])] = float(dist[p][dn])

        obj = K * dist[origin][dest]
        return {
            "objective_value": float(obj),
            "routes": routes_out,
            "service_times": st,
            "ride_times": rt,
        }

    if n == 0:
        out0 = {
            "objective_value": float(K * dist[origin][dest]),
            "routes": {str(k): [int(origin), int(dest)] for k in range(K)},
            "service_times": {
                **{f"depot_start_{k}": float(earliest[origin]) for k in range(K)},
                **{f"depot_end_{k}": float(latest[dest]) for k in range(K)},
            },
            "ride_times": {"0": 0.0},
        }
        return out0

    # ------------------------------------------------------------------
    # Construct initial solution
    # ------------------------------------------------------------------
    avail_total = max(0.05, hard_deadline - time.monotonic())
    construct_deadline = min(
        hard_deadline - 0.35,
        time.monotonic() + max(0.35, min(2.5, avail_total * 0.08)),
    )

    best_routes = construct_initial(construct_deadline, rng)

    if best_routes is None:
        robust_deadline = min(
            hard_deadline - 0.25,
            time.monotonic() + max(0.8, avail_total * 0.30),
        )
        best_routes = construct_robust(robust_deadline, rng)

    if best_routes is None:
        final_construct_deadline = max(
            time.monotonic() + 0.05,
            hard_deadline - 0.15,
        )
        best_routes = construct_robust(final_construct_deadline, rng)

    if best_routes is None:
        return last_resort_dict()

    fallback_snapshot = [list(r) for r in best_routes]

    for seq in best_routes:
        pool_add_seq(seq)

    best_cost = total_cost(best_routes)

    now = time.monotonic()
    init_polish_end = min(
        hard_deadline - 0.40,
        now + max(0.20, min(1.35, (hard_deadline - now) * 0.05)),
    )
    pol_routes, pol_cost = polish(best_routes, init_polish_end, level=2)
    if pol_cost < best_cost - 1.0e-7:
        best_routes = pol_routes
        best_cost = pol_cost

    if not routes_valid(best_routes):
        best_routes = [list(r) for r in fallback_snapshot]
        best_cost = total_cost(best_routes)

    cur_routes = [list(r) for r in best_routes]
    cur_cost = best_cost

    # ------------------------------------------------------------------
    # ALNS main loop
    # ------------------------------------------------------------------
    search_start = time.monotonic()
    avail = max(0.5, hard_deadline - search_start)

    reserve_final = min(
        2.6,
        max(0.35, avail * 0.055),
    )
    main_deadline = max(search_start + 0.1, hard_deadline - reserve_final)

    mip_budget_total = max(0.0, (hard_deadline - search_start) * 0.18)
    solver_spent = 0.0

    if n == 1:
        qmin = 1
        qmax = 1
    elif n <= 20:
        qmin = 2
        qmax = min(n, max(2, n // 3))
    elif n <= 60:
        qmin = 2
        qmax = min(n, max(3, n // 3))
    elif n <= 150:
        qmin = 2
        qmax = min(n, max(4, n // 5))
    else:
        qmin = 3
        qmax = min(n, max(5, n // 6))

    phase_len = max(40, min(140, 3 * n))
    phase_iter = 0

    removal_weights = [1.0] * 7

    if n <= 60:
        repair_modes = [
            "regret2",
            "regret3",
            "regret4",
            "greedy_tw",
            "greedy_early",
            "greedy",
            "noisy",
        ]
    else:
        repair_modes = [
            "regret2",
            "regret3",
            "greedy_tw",
            "greedy_early",
            "greedy_tight",
            "greedy",
            "noisy",
        ]

    repair_weights = [1.0] * len(repair_modes)
    removal_scores = [0.0] * 7
    removal_counts = [0] * 7
    repair_scores = [0.0] * len(repair_modes)
    repair_counts = [0] * len(repair_modes)

    avg_per_req = best_cost / max(1, n)
    temp0 = max(0.1, 0.11 * avg_per_req)
    temp_end = max(1.0e-3, temp0 * 0.01)

    if n <= 20:
        min_run = min(avail * 0.25, max(0.55, 0.35 + 0.015 * n))
        stag_limit = min(avail * 0.40, max(1.8, 1.0 + 0.055 * n))
        min_restarts = 2
    elif n <= 60:
        min_run = min(avail * 0.25, max(1.0, 0.55 + 0.02 * n))
        stag_limit = min(avail * 0.40, max(3.2, 2.0 + 0.08 * n))
        min_restarts = 2
    elif n <= 150:
        min_run = min(avail * 0.30, max(1.4, 0.9 + 0.015 * n))
        stag_limit = min(avail * 0.45, max(6.0, 4.0 + 0.08 * n))
        min_restarts = 2
    else:
        min_run = min(avail * 0.30, max(1.8, 1.2 + 0.012 * n))
        stag_limit = min(avail * 0.48, max(8.0, 5.0 + 0.07 * n))
        min_restarts = 1

    if n <= 20:
        min_iters = max(50, min(140, 3 * n))
    elif n <= 60:
        min_iters = max(60, min(180, 3 * n))
    else:
        min_iters = max(70, min(190, 2 * n))

    restart_interval = max(0.8, min(4.5, stag_limit * 0.42))

    last_improve_time = time.monotonic()
    last_restart_time = last_improve_time
    last_polish_time = last_improve_time

    vnd_count = 2
    restarts = 0
    iter_no = 0

    next_master = time.monotonic() + max(1.4, min(3.0, avail * 0.07))

    while True:
        now = time.monotonic()
        if now >= main_deadline:
            break

        if qmax > qmin:
            frac_phase = min(1.0, phase_iter / float(phase_len))
            q = int(round(qmin * ((qmax / float(qmin)) ** frac_phase)))
        else:
            q = qmin

        if q < qmin:
            q = qmin
        if q > qmax:
            q = qmax
        if q > n:
            q = n

        phase_iter += 1
        if phase_iter >= phase_len:
            phase_iter = 0

        iter_no += 1

        owner = [-1] * n
        for r, seq in enumerate(cur_routes):
            for nd in seq:
                if is_pickup_node[nd]:
                    owner[req_of_node[nd]] = r

        ri = choose_weighted(removal_weights)
        ci = choose_weighted(repair_weights)
        repair_mode = repair_modes[ci]

        if ri == 0:
            selected = random_remove(q, cur_routes, owner)
        elif ri == 1:
            selected = related_remove(q, cur_routes, owner)
        elif ri == 2:
            selected = worst_remove(q, cur_routes, owner)
        elif ri == 3:
            selected = route_remove(q, cur_routes, owner)
        elif ri == 4:
            selected = cluster_remove(q, cur_routes, owner)
        elif ri == 5:
            selected = sequence_remove(q, cur_routes, owner)
        else:
            selected = route_pair_remove(q, cur_routes, owner)

        reward = 0.0
        new_best = False

        if selected:
            trial_routes = remove_users(cur_routes, selected)
            repair_cap = max(0.35, min(2.0, 0.55 + 0.012 * n))
            repair_end = min(
                main_deadline,
                time.monotonic() + repair_cap,
            )
            ok = repair_routes(
                trial_routes,
                selected,
                repair_mode,
                rng,
                repair_end,
            )

            do_retry = 0
            while not ok and do_retry < 2 and time.monotonic() < main_deadline - 0.03:
                do_retry += 1
                alt_mode = (
                    "greedy_tw"
                    if (do_retry == 1 and repair_mode != "greedy_tw")
                    else ("regret2" if repair_mode != "regret2" else "greedy")
                )
                alt_routes = remove_users(cur_routes, selected)
                alt_end = min(
                    main_deadline,
                    time.monotonic() + min(0.9, max(0.2, repair_cap * 0.65)),
                )
                if repair_routes(
                    alt_routes,
                    selected,
                    alt_mode,
                    rng,
                    alt_end,
                ):
                    trial_routes = alt_routes
                    ok = True
                    break

            if not ok and len(selected) > 2 and time.monotonic() < main_deadline:
                smaller = selected[: max(2, len(selected) // 2)]
                trial_routes = remove_users(cur_routes, smaller)
                repair_end = min(
                    main_deadline,
                    time.monotonic() + min(0.9, max(0.2, repair_cap * 0.65)),
                )
                ok = repair_routes(
                    trial_routes,
                    smaller,
                    "greedy_tw" if repair_mode != "greedy_tw" else "regret2",
                    rng,
                    repair_end,
                )
                if ok:
                    selected = smaller

            accepted = False
            improved_cur = False

            if ok:
                new_cost = total_cost(trial_routes)

                for seq in trial_routes:
                    pool_add_seq(seq)

                if new_cost < best_cost - 1.0e-7:
                    best_cost = new_cost
                    best_routes = [list(r) for r in trial_routes]
                    new_best = True
                    last_improve_time = time.monotonic()

                now_a = time.monotonic()
                progress = (now_a - search_start) / max(1.0e-9, main_deadline - search_start)
                if progress < 0.0:
                    progress = 0.0
                elif progress > 1.0:
                    progress = 1.0
                temp = temp0 * ((temp_end / temp0) ** progress)

                if new_cost < cur_cost - 1.0e-7:
                    accepted = True
                    improved_cur = True
                elif new_cost <= cur_cost + 1.0e-9:
                    accepted = True
                else:
                    diff = (cur_cost - new_cost) / max(temp, 1.0e-12)
                    if diff > -50.0 and rng.random() < math.exp(diff):
                        accepted = True

                if accepted:
                    cur_routes = [list(r) for r in trial_routes]
                    cur_cost = new_cost

                if new_best:
                    reward = 10.0
                elif accepted and improved_cur:
                    reward = 5.0
                elif accepted:
                    reward = 1.0

            removal_scores[ri] += reward
            removal_counts[ri] += 1
            repair_scores[ci] += reward
            repair_counts[ci] += 1

        if iter_no % 45 == 0:
            for i in range(7):
                if removal_counts[i] > 0:
                    avgr = removal_scores[i] / removal_counts[i]
                    w = 0.68 * removal_weights[i] + 0.32 * avgr
                    removal_weights[i] = min(18.0, max(0.05, w))
                removal_scores[i] = 0.0
                removal_counts[i] = 0

            for i in range(len(repair_modes)):
                if repair_counts[i] > 0:
                    avgr = repair_scores[i] / repair_counts[i]
                    w = 0.68 * repair_weights[i] + 0.32 * avgr
                    repair_weights[i] = min(18.0, max(0.05, w))
                repair_scores[i] = 0.0
                repair_counts[i] = 0

        now2 = time.monotonic()

        # Quick polish after a new best.
        quick_cooldown = 0.20 + 0.0015 * n
        if new_best and now2 < main_deadline - 0.18 and now2 - last_polish_time > quick_cooldown:
            pol_end = min(
                main_deadline,
                now2 + min(0.34, max(0.05, main_deadline - now2 - 0.05)),
            )
            pr, pc = polish(best_routes, pol_end, level=1)
            vnd_count += 1
            last_polish_time = time.monotonic()

            if pc < best_cost - 1.0e-7:
                best_routes = pr
                best_cost = pc
                cur_routes = [list(r) for r in pr]
                cur_cost = pc
                last_improve_time = time.monotonic()

        # Periodic thorough polish.
        now2 = time.monotonic()
        thorough_interval = max(2.4, min(5.0, stag_limit * 0.52))
        if now2 - last_polish_time > thorough_interval and now2 < main_deadline - 0.35:
            pol_end = min(
                main_deadline,
                now2 + min(0.85, max(0.10, main_deadline - now2 - 0.10)),
            )
            pr, pc = polish(best_routes, pol_end, level=2)
            vnd_count += 1
            last_polish_time = time.monotonic()

            if pc < best_cost - 1.0e-7:
                best_routes = pr
                best_cost = pc
                cur_routes = [list(r) for r in pr]
                cur_cost = pc
                last_improve_time = time.monotonic()

        # Periodic set-partitioning master.
        now2 = time.monotonic()
        if (
            n >= 22
            and now2 >= next_master
            and now2 < main_deadline - 0.25
            and len(pool) >= max(8, 2 * K)
            and solver_spent < mip_budget_total - 0.05
        ):
            allowed = mip_budget_total - solver_spent
            mtl = min(
                0.55,
                max(0.08, (main_deadline - now2) * 0.10),
                allowed,
                max(0.05, hard_deadline - now2 - 0.45),
            )

            if mtl > 0.04:
                st_call = time.monotonic()
                try:
                    res = solve_master(mtl, best_routes)
                except Exception:
                    res = None
                solver_spent += time.monotonic() - st_call

                if res is not None:
                    mr, mc = res
                    if mc < best_cost - 1.0e-7:
                        best_routes = [list(r) for r in mr]
                        best_cost = mc
                        cur_routes = [list(r) for r in mr]
                        cur_cost = mc
                        last_improve_time = time.monotonic()
                        for seq in mr:
                            pool_add_seq(seq)

            next_master = time.monotonic() + max(
                1.6,
                min(4.0, (main_deadline - time.monotonic()) * 0.10),
            )

        # Restart / diversification.
        now3 = time.monotonic()
        if (
            now3 - last_restart_time > restart_interval
            and now3 - last_improve_time > 0.55 * restart_interval
            and now3 < main_deadline - 0.25
        ):
            restarts += 1
            last_restart_time = now3
            phase_iter = 0

            did_perturb = False

            if restarts % 2 == 0 and n >= 4:
                owner_b = [-1] * n
                for r, seq in enumerate(best_routes):
                    for nd in seq:
                        if is_pickup_node[nd]:
                            owner_b[req_of_node[nd]] = r

                qbig = min(n, max(3, min(36, int(0.28 * n))))
                sel_big = related_remove(qbig, best_routes, owner_b)

                if sel_big:
                    tb = remove_users(best_routes, sel_big)
                    rep_end = min(
                        main_deadline,
                        time.monotonic() + 0.90,
                    )
                    if repair_routes(
                        tb,
                        sel_big,
                        "regret2",
                        rng,
                        rep_end,
                    ):
                        nc = total_cost(tb)
                        for seq in tb:
                            pool_add_seq(seq)

                        if nc < best_cost - 1.0e-7:
                            best_cost = nc
                            best_routes = [list(r) for r in tb]
                            last_improve_time = time.monotonic()

                        cur_routes = [list(r) for r in tb]
                        cur_cost = nc
                        did_perturb = True

            if not did_perturb:
                cur_routes = [list(r) for r in best_routes]
                cur_cost = best_cost

        # Early convergence termination.
        now4 = time.monotonic()
        elapsed = now4 - search_start
        stagnant = now4 - last_improve_time

        if (
            elapsed >= min_run
            and stagnant >= stag_limit
            and iter_no >= min_iters
            and vnd_count >= 2
            and restarts >= min_restarts
        ):
            break

    # ------------------------------------------------------------------
    # Final polish, final master, and output
    # ------------------------------------------------------------------
    now = time.monotonic()
    if now < hard_deadline - 0.25:
        rem = hard_deadline - now
        pol_budget = min(
            1.5 if n <= 80 else 2.0,
            max(0.15, rem * 0.22),
        )
        pr, pc = polish(best_routes, now + pol_budget, level=3)
        if pc < best_cost - 1.0e-7:
            best_routes = pr
            best_cost = pc

    now = time.monotonic()
    if n > 0 and now < hard_deadline - 0.30 and len(pool) >= max(2, K):
        rem = hard_deadline - now
        remaining_mip_budget = max(0.0, mip_budget_total - solver_spent)
        if n <= 20:
            mtl = min(0.40, max(0.08, rem * 0.25))
        else:
            mtl = min(
                1.30,
                max(0.10, rem * 0.42),
                max(0.12, remaining_mip_budget + 0.30),
            )

        if mtl > 0.04:
            st_call = time.monotonic()
            try:
                res = solve_master(mtl, best_routes)
            except Exception:
                res = None
            solver_spent += time.monotonic() - st_call

            if res is not None:
                mr, mc = res
                if mc < best_cost - 1.0e-7:
                    best_routes = [list(r) for r in mr]
                    best_cost = mc

                    now2 = time.monotonic()
                    if now2 < hard_deadline - 0.14:
                        pr, pc = polish(
                            best_routes,
                            now2
                            + min(
                                0.50,
                                max(0.05, hard_deadline - now2 - 0.08),
                            ),
                            level=2,
                        )
                        if pc < best_cost - 1.0e-7:
                            best_routes = pr
                            best_cost = pc

    out = build_output(best_routes)
    if out is None:
        out = build_output(fallback_snapshot)
    if out is None:
        out = last_resort_dict()

    return out


if __name__ == "__main__":
    import argparse
    import json

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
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
