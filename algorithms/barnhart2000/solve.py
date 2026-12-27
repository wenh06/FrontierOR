import bisect
import heapq
import math
import random
import time
from collections import deque

try:
    import highspy
    import numpy as np

    _HAS_HIGHS = True
except Exception:
    _HAS_HIGHS = False


def _run_highs(
    ncol,
    nrow,
    col_cost,
    col_lb,
    col_ub,
    row_lb,
    row_ub,
    starts,
    indices,
    values,
    integrality,
    time_limit,
    mip_rel_gap=1e-7,
    mip_abs_gap=None,
):
    if not _HAS_HIGHS or ncol <= 0:
        return None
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
            h.setOptionValue("time_limit", float(max(0.01, time_limit)))
        except Exception:
            pass
        try:
            h.setOptionValue("presolve", "on")
        except Exception:
            pass

        any_integer = False
        if integrality is not None:
            any_integer = any(bool(v) for v in integrality)

        if any_integer:
            try:
                h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
            except Exception:
                pass
            if mip_abs_gap is not None:
                try:
                    h.setOptionValue("mip_abs_gap", float(mip_abs_gap))
                except Exception:
                    pass

        lp = highspy.HighsLp()
        lp.num_col_ = int(ncol)
        lp.num_row_ = int(nrow)
        lp.col_cost_ = np.asarray(col_cost, dtype=np.float64)
        lp.col_lower_ = np.asarray(col_lb, dtype=np.float64)
        lp.col_upper_ = np.asarray(col_ub, dtype=np.float64)
        lp.row_lower_ = np.asarray(row_lb, dtype=np.float64)
        lp.row_upper_ = np.asarray(row_ub, dtype=np.float64)

        try:
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        except Exception:
            pass
        lp.a_matrix_.start_ = np.asarray(starts, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(indices, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(values, dtype=np.float64)

        integ_in_lp = False
        types = None
        if any_integer:
            try:
                types = [highspy.HighsVarType.kInteger if bool(v) else highspy.HighsVarType.kContinuous for v in integrality]
                lp.integrality_ = types
                integ_in_lp = True
            except Exception:
                integ_in_lp = False

        try:
            h.passModel(lp)
        except Exception:
            try:
                model = highspy.HighsModel()
                model.lp_ = lp
                h.passModel(model)
            except Exception:
                return None

        if any_integer and not integ_in_lp:
            try:
                idx = np.arange(ncol, dtype=np.int32)
                h.changeColsIntegrality(int(ncol), idx, types)
            except Exception:
                try:
                    h.changeColsIntegrality(int(ncol), list(range(ncol)), types)
                except Exception:
                    pass

        h.run()
        status = h.getModelStatus()

        try:
            if status == highspy.HighsModelStatus.kInfeasible:
                return None
        except Exception:
            pass

        sol = h.getSolution()
        cv_raw = getattr(sol, "col_value", None)
        if cv_raw is None:
            return None
        cv = np.asarray(cv_raw, dtype=np.float64)
        if len(cv) != ncol or not np.all(np.isfinite(cv)):
            return None

        rd_raw = getattr(sol, "row_dual", None)
        if rd_raw is None:
            rd = np.zeros(0, dtype=np.float64)
        else:
            try:
                rd = np.asarray(rd_raw, dtype=np.float64)
            except Exception:
                rd = np.zeros(0, dtype=np.float64)

        obj = None
        try:
            info = h.getInfo()
            obj = float(info.objective_function_value)
        except Exception:
            obj = None
        if obj is None or not math.isfinite(obj):
            try:
                obj = float(np.dot(np.asarray(col_cost, dtype=np.float64), cv))
            except Exception:
                obj = 0.0

        optimal = False
        try:
            optimal = status == highspy.HighsModelStatus.kOptimal
        except Exception:
            optimal = False

        dual_valid = True
        try:
            dv = getattr(sol, "dual_valid", None)
            if dv is not None:
                dual_valid = bool(dv)
        except Exception:
            pass

        return {
            "col_value": cv,
            "row_dual": rd,
            "obj": obj,
            "optimal": optimal,
            "dual_valid": dual_valid,
        }
    except Exception:
        return None


def solve(instance: dict, time_limit_s: int) -> dict:
    t_start = time.monotonic()
    monotonic = time.monotonic
    heappush = heapq.heappush
    heappop = heapq.heappop

    try:
        T = float(time_limit_s)
    except Exception:
        T = 60.0
    if not math.isfinite(T) or T <= 0.0:
        T = 1.0

    if T <= 2.0:
        work_budget = max(0.05, T * 0.60)
    else:
        work_budget = min(T - 0.8, T * 0.86)
        if work_budget < 0.15:
            work_budget = max(0.05, T * 0.55)
    deadline = t_start + work_budget

    CAP_TOL = 1e-9
    GAIN_TOL = 1e-9
    INF_NUM = 1e30
    INF_DIST = float("inf")

    def is_intlike(x):
        if isinstance(x, bool):
            return False
        if isinstance(x, int):
            return True
        if isinstance(x, float) and math.isfinite(x) and x.is_integer():
            return True
        return False

    # ------------------------------------------------------------------
    # Parse instance.
    # ------------------------------------------------------------------
    net = instance.get("network", {}) if isinstance(instance, dict) else {}
    arcs_data = net.get("arcs", []) or []
    nodes_data = net.get("nodes", []) or []
    comm_container = instance.get("commodities", {}) if isinstance(instance, dict) else {}
    comm_data = comm_container.get("commodity_list", []) or []

    node_map = {}

    def intern_node(nid):
        idx = node_map.get(nid)
        if idx is None:
            idx = len(node_map)
            node_map[nid] = idx
        return idx

    if isinstance(nodes_data, list):
        for nd in nodes_data:
            intern_node(nd)

    arc_ids = []
    from_out = []
    to_out = []
    from_i = []
    to_i = []
    caps = []
    costs = []
    integer_objective = True

    for e, ar in enumerate(arcs_data):
        if not isinstance(ar, dict):
            ar = {}
        fu = ar.get("from_node", 0)
        tv = ar.get("to_node", 0)
        u = intern_node(fu)
        v = intern_node(tv)

        capv = ar.get("capacity", 0)
        costv = ar.get("cost", 0)
        if capv is None:
            capv = 0
        if costv is None:
            costv = 0

        aid = ar.get("arc_id", e)
        if aid is None:
            aid = e

        arc_ids.append(int(aid) if is_intlike(aid) else aid)
        from_out.append(int(fu) if is_intlike(fu) else fu)
        to_out.append(int(tv) if is_intlike(tv) else tv)
        from_i.append(u)
        to_i.append(v)
        caps.append(float(capv))
        costs.append(float(costv))

        if not is_intlike(costv):
            integer_objective = False

    K = len(comm_data)
    cids = []
    orig_idx = []
    dest_idx = []
    dem = []
    art = []
    pen = []

    for k, c in enumerate(comm_data):
        if not isinstance(c, dict):
            c = {}
        cid = c.get("commodity_id", k)
        if cid is None:
            cid = k
        cids.append(int(cid) if is_intlike(cid) else cid)

        ov = c.get("origin")
        dv_node = c.get("destination")
        oidx = node_map.get(ov)
        if oidx is None and ov is not None:
            oidx = intern_node(ov)
        didx = node_map.get(dv_node)
        if didx is None and dv_node is not None:
            didx = intern_node(dv_node)
        orig_idx.append(oidx)
        dest_idx.append(didx)

        qv = c.get("demand", 0)
        if qv is None:
            qv = 0
        av = c.get("artificial_arc_cost")
        if av is None:
            av = c.get("revenue", 0)
        if av is None:
            av = 0

        qf = float(qv)
        af = float(av)
        dem.append(qf)
        art.append(af)
        pen.append(qf * af)

        if not is_intlike(qv) or not is_intlike(av):
            integer_objective = False

    n = len(node_map)
    m = len(caps)

    out_adj = [[] for _ in range(n)]
    in_adj = [[] for _ in range(n)]
    routable_arcs = []
    inv_cap = [0.0] * m

    for e in range(m):
        if caps[e] > 0.0:
            inv_cap[e] = 1.0 / caps[e]
        if caps[e] > 0.0 and from_i[e] != to_i[e]:
            u = from_i[e]
            v = to_i[e]
            out_adj[u].append(e)
            in_adj[v].append(e)
            routable_arcs.append(e)

    for u in range(n):
        if len(out_adj[u]) > 1:
            out_adj[u].sort(key=lambda e: (-caps[e], e))
        if len(in_adj[u]) > 1:
            in_adj[u].sort(key=lambda e: (-caps[e], e))

    costs_zero = True
    neg_cost_flag = False
    for e in routable_arcs:
        if costs[e] < -1e-12:
            neg_cost_flag = True
            integer_objective = False
        if abs(costs[e]) > 1e-12:
            costs_zero = False
        if not is_intlike(costs[e]):
            integer_objective = False

    search_cost = [costs[e] if not neg_cost_flag else max(0.0, costs[e]) for e in range(m)]

    maxout = [0.0] * n
    maxin = [0.0] * n
    maxcap = 0.0
    for e in routable_arcs:
        cp = caps[e]
        if cp > maxcap:
            maxcap = cp
        u = from_i[e]
        v = to_i[e]
        if cp > maxout[u]:
            maxout[u] = cp
        if cp > maxin[v]:
            maxin[v] = cp

    sorted_unique_caps = sorted(set(caps[e] for e in routable_arcs))

    valid = [False] * K
    active = []
    cap_class = [-1] * K

    if sorted_unique_caps:
        for k in range(K):
            q = dem[k]
            oi = orig_idx[k]
            di = dest_idx[k]
            if (
                q > 0.0
                and pen[k] > GAIN_TOL
                and oi is not None
                and di is not None
                and oi != di
                and q <= maxcap + CAP_TOL
                and q <= maxout[oi] + CAP_TOL
                and q <= maxin[di] + CAP_TOL
            ):
                pos = bisect.bisect_left(sorted_unique_caps, q)
                if pos < len(sorted_unique_caps):
                    valid[k] = True
                    cap_class[k] = pos
                    active.append(k)

    def make_groups(ks, forward):
        groups = {}
        for k in ks:
            c = cap_class[k]
            if c < 0:
                continue
            key = ((orig_idx[k] if forward else dest_idx[k]), c)
            lst = groups.get(key)
            if lst is None:
                groups[key] = [k]
            else:
                lst.append(k)
        return groups

    # ------------------------------------------------------------------
    # Path pool and gain helpers.
    # ------------------------------------------------------------------
    def path_cost_sum(path):
        s = 0.0
        for e in path:
            s += costs[e]
        return s

    def gain_for_path(k, path):
        if path is None or len(path) == 0:
            return 0.0
        if costs_zero:
            return pen[k]
        return pen[k] - dem[k] * path_cost_sum(path)

    MAX_CACHE_ENTRIES = max(600000, min(3000000, 12 * max(1, K)))
    if K <= 500:
        cache_per_k = 8
    elif K <= 3000:
        cache_per_k = 6
    elif K <= 15000:
        cache_per_k = 4
    else:
        cache_per_k = 3

    path_pool = [None] * K
    cache_entries = 0
    hops_est = [0] * K

    def cache_add(k, path):
        nonlocal cache_entries
        if path is None or len(path) == 0:
            return False
        t = path if isinstance(path, tuple) else tuple(path)
        lt = len(t)
        if lt > 400:
            return False
        if gain_for_path(k, t) <= GAIN_TOL:
            return False
        lst = path_pool[k]
        if lst is not None:
            for q in lst:
                if q == t:
                    return False
        if cache_entries + lt > MAX_CACHE_ENTRIES:
            return False
        if lst is None:
            path_pool[k] = [t]
            cache_entries += lt
        elif len(lst) < cache_per_k:
            lst.append(t)
            cache_entries += lt
        else:
            old = lst.pop(0)
            cache_entries -= len(old)
            lst.append(t)
            cache_entries += lt
        if hops_est[k] == 0 or lt < hops_est[k]:
            hops_est[k] = lt
        return True

    # ------------------------------------------------------------------
    # Reusable Dijkstra / BFS workspace.
    # ------------------------------------------------------------------
    stamp = [0] * n
    dist = [0.0] * n
    prev_arc = [-1] * n
    hop_count = [0] * n
    generation = 0

    def build_tree(
        start,
        threshold,
        weights,
        rev,
        cutoff,
        targets=None,
        max_dist=None,
        zero_weights=False,
    ):
        nonlocal generation
        if start is None or start < 0 or start >= n:
            return -1
        if monotonic() >= cutoff:
            return -1

        generation += 1
        g = generation
        adj = in_adj if rev else out_adj
        target_set = set(targets) if targets is not None else None

        if zero_weights:
            stamp[start] = g
            prev_arc[start] = -1
            dist[start] = 0.0
            hop_count[start] = 0
            queue = [start]
            head = 0
            work = 0
            aborted = False

            while head < len(queue):
                x = queue[head]
                head += 1
                if target_set is not None and x in target_set:
                    target_set.remove(x)
                    if not target_set:
                        break
                if (head & 2047) == 0 and monotonic() >= cutoff:
                    aborted = True
                    break

                nh = hop_count[x] + 1
                for e in adj[x]:
                    work += 1
                    if (work & 4095) == 0 and monotonic() >= cutoff:
                        aborted = True
                        break
                    if caps[e] + CAP_TOL < threshold:
                        continue
                    y = from_i[e] if rev else to_i[e]
                    if stamp[y] != g:
                        stamp[y] = g
                        prev_arc[y] = e
                        dist[y] = 0.0
                        hop_count[y] = nh
                        queue.append(y)
                if aborted:
                    break
            if aborted:
                return -1
            return g

        stamp[start] = g
        dist[start] = 0.0
        prev_arc[start] = -1
        hop_count[start] = 0
        heap = [(0.0, start)]
        pops = 0

        while heap:
            dcur, x = heappop(heap)
            if stamp[x] != g or dcur != dist[x]:
                continue
            if max_dist is not None and dcur >= max_dist:
                break
            if target_set is not None and x in target_set:
                target_set.remove(x)
                if not target_set:
                    break

            pops += 1
            if (pops & 1023) == 0 and monotonic() >= cutoff:
                return -1

            for e in adj[x]:
                if caps[e] + CAP_TOL < threshold:
                    continue
                y = from_i[e] if rev else to_i[e]
                nd = dcur + weights[e]
                if max_dist is not None and nd >= max_dist:
                    continue
                if stamp[y] != g or nd < dist[y] - 1e-15:
                    stamp[y] = g
                    dist[y] = nd
                    prev_arc[y] = e
                    hop_count[y] = hop_count[x] + 1
                    heappush(heap, (nd, y))
        return g

    def widest_tree(start, rev, cutoff, targets=None):
        nonlocal generation
        if start is None or start < 0 or start >= n:
            return -1
        if monotonic() >= cutoff:
            return -1

        generation += 1
        g = generation
        adj = in_adj if rev else out_adj
        target_set = set(targets) if targets is not None else None

        stamp[start] = g
        dist[start] = INF_NUM
        prev_arc[start] = -1
        heap = [(-INF_NUM, start)]
        pops = 0

        while heap:
            negb, x = heappop(heap)
            b = -negb
            if stamp[x] != g or b != dist[x]:
                continue
            if target_set is not None and x in target_set:
                target_set.remove(x)
                if not target_set:
                    break

            pops += 1
            if (pops & 1023) == 0 and monotonic() >= cutoff:
                return -1

            for e in adj[x]:
                cp = caps[e]
                if cp <= 0.0:
                    continue
                y = from_i[e] if rev else to_i[e]
                nb = cp if cp < b else b
                if stamp[y] != g or nb > dist[y] + 1e-12:
                    stamp[y] = g
                    dist[y] = nb
                    prev_arc[y] = e
                    heappush(heap, (-nb, y))
        return g

    def reconstruct_tree(g, root, query, rev):
        if query == root:
            return []
        if query is None or query < 0 or query >= n:
            return None
        arr = []
        cur = query
        guard = 0
        max_guard = n + 3
        if not rev:
            while cur != root:
                if cur is None or cur < 0 or cur >= n or stamp[cur] != g:
                    return None
                e = prev_arc[cur]
                if e < 0:
                    return None
                arr.append(e)
                cur = from_i[e]
                guard += 1
                if guard > max_guard:
                    return None
            arr.reverse()
        else:
            while cur != root:
                if cur is None or cur < 0 or cur >= n or stamp[cur] != g:
                    return None
                e = prev_arc[cur]
                if e < 0:
                    return None
                arr.append(e)
                cur = to_i[e]
                guard += 1
                if guard > max_guard:
                    return None
        return arr

    def find_residual_path(src, dst, need, base_arr, press_v, hop_v, rem_arr, cutoff):
        nonlocal generation
        if src is None or dst is None or src == dst:
            return None
        if monotonic() > cutoff:
            return None

        generation += 1
        g = generation
        stamp[src] = g
        dist[src] = 0.0
        prev_arc[src] = -1
        heap = [(0.0, src)]
        pops = 0

        while heap:
            dcur, u = heappop(heap)
            if stamp[u] != g or dcur != dist[u]:
                continue
            if u == dst:
                break

            pops += 1
            if (pops & 1023) == 0 and monotonic() > cutoff:
                return None

            for e in out_adj[u]:
                rv = rem_arr[e]
                if rv + CAP_TOL < need:
                    continue
                v = to_i[e]
                rr = (caps[e] - rv + need) * inv_cap[e]
                if rr < 0.0:
                    rr = 0.0
                elif rr > 1.0:
                    rr = 1.0
                nd = dcur + base_arr[e] + press_v * rr * rr + hop_v
                if stamp[v] != g or nd < dist[v] - 1e-15:
                    stamp[v] = g
                    dist[v] = nd
                    prev_arc[v] = e
                    heappush(heap, (nd, v))

        if stamp[dst] != g:
            return None

        arr = []
        cur = dst
        guard = 0
        max_guard = n + 3
        while cur != src:
            e = prev_arc[cur]
            if e < 0:
                return None
            arr.append(e)
            cur = from_i[e]
            guard += 1
            if guard > max_guard:
                return None
        arr.reverse()
        return arr

    def find_soft_path(src, dst, need, base_arr, press_v, hop_v, rem_arr, block_pen, cutoff):
        nonlocal generation
        if src is None or dst is None or src == dst:
            return None
        if monotonic() > cutoff:
            return None

        generation += 1
        g = generation
        stamp[src] = g
        dist[src] = 0.0
        prev_arc[src] = -1
        heap = [(0.0, src)]
        pops = 0
        need_den = max(float(need), 1e-9)

        while heap:
            dcur, u = heappop(heap)
            if stamp[u] != g or dcur != dist[u]:
                continue
            if u == dst:
                break

            pops += 1
            if (pops & 1023) == 0 and monotonic() > cutoff:
                return None

            for e in out_adj[u]:
                if caps[e] + CAP_TOL < need:
                    continue
                v = to_i[e]
                rv = rem_arr[e]
                if rv + CAP_TOL >= need:
                    rr = (caps[e] - rv + need) * inv_cap[e]
                    if rr < 0.0:
                        rr = 0.0
                    elif rr > 1.0:
                        rr = 1.0
                    extra = 0.0
                else:
                    rr = 1.0
                    extra = block_pen * (1.0 + float(need - rv) / need_den)
                nd = dcur + base_arr[e] + press_v * rr * rr + hop_v + extra
                if stamp[v] != g or nd < dist[v] - 1e-15:
                    stamp[v] = g
                    dist[v] = nd
                    prev_arc[v] = e
                    heappush(heap, (nd, v))

        if stamp[dst] != g:
            return None

        arr = []
        cur = dst
        guard = 0
        max_guard = n + 3
        while cur != src:
            e = prev_arc[cur]
            if e < 0:
                return None
            arr.append(e)
            cur = from_i[e]
            guard += 1
            if guard > max_guard:
                return None
        arr.reverse()
        return arr

    def find_weighted_path(src, dst, need, weights, cutoff, cap_filter=None):
        nonlocal generation
        if src is None or dst is None or src == dst:
            return None
        if monotonic() > cutoff:
            return None

        cap_arr = caps if cap_filter is None else cap_filter
        generation += 1
        g = generation
        stamp[src] = g
        dist[src] = 0.0
        prev_arc[src] = -1
        heap = [(0.0, src)]
        pops = 0

        while heap:
            dcur, u = heappop(heap)
            if stamp[u] != g or dcur != dist[u]:
                continue
            if u == dst:
                break

            pops += 1
            if (pops & 1023) == 0 and monotonic() > cutoff:
                return None

            for e in out_adj[u]:
                if cap_arr[e] + CAP_TOL < need:
                    continue
                v = to_i[e]
                nd = dcur + weights[e]
                if stamp[v] != g or nd < dist[v] - 1e-15:
                    stamp[v] = g
                    dist[v] = nd
                    prev_arc[v] = e
                    heappush(heap, (nd, v))

        if stamp[dst] != g:
            return None

        arr = []
        cur = dst
        guard = 0
        max_guard = n + 3
        while cur != src:
            e = prev_arc[cur]
            if e < 0:
                return None
            arr.append(e)
            cur = from_i[e]
            guard += 1
            if guard > max_guard:
                return None
        arr.reverse()
        return arr

    def try_cached_path(k, base_arr, press_v, hop_v, rem_arr):
        lst = path_pool[k]
        if not lst:
            return None
        need = dem[k]
        best_path = None
        best_score = float("inf")
        for pth in lst:
            ok = True
            score = 0.0
            for e in pth:
                rv = rem_arr[e]
                if rv + CAP_TOL < need:
                    ok = False
                    break
                rr = (caps[e] - rv + need) * inv_cap[e]
                if rr < 0.0:
                    rr = 0.0
                elif rr > 1.0:
                    rr = 1.0
                score += base_arr[e] + press_v * rr * rr + hop_v
            if ok and score < best_score:
                best_score = score
                best_path = pth
        return best_path

    def path_score_path(k, path, base_arr, press_v, hop_v, rem_arr):
        need = dem[k]
        sc = 0.0
        for e in path:
            rr = (caps[e] - rem_arr[e] + need) * inv_cap[e]
            if rr < 0.0:
                rr = 0.0
            elif rr > 1.0:
                rr = 1.0
            sc += base_arr[e] + press_v * rr * rr + hop_v
        return sc

    # ------------------------------------------------------------------
    # Basic validation / packing.
    # ------------------------------------------------------------------
    def evaluate_routes(routes):
        used_acc = []
        visit = [0] * max(1, n)
        token = 0

        for k in active:
            p = routes[k] if routes is not None and k < len(routes) else None
            if p is None or len(p) == 0:
                continue
            need = dem[k]
            cur = orig_idx[k]
            if cur is None:
                continue
            token += 1
            visit[cur] = token
            plist = []
            ok = True
            for e in p:
                if e is None or e < 0 or e >= m:
                    ok = False
                    break
                if from_i[e] != cur:
                    ok = False
                    break
                nxt = to_i[e]
                if nxt == cur or visit[nxt] == token:
                    ok = False
                    break
                visit[nxt] = token
                plist.append(e)
                cur = nxt
            if not ok or cur != dest_idx[k] or not plist:
                continue
            g = gain_for_path(k, plist)
            if g <= GAIN_TOL:
                continue
            used_acc.append((g, k, tuple(plist)))

        used_acc.sort(key=lambda x: (-x[0], len(x[2]), x[1]))
        used = [0.0] * m
        final = [None] * K
        total = 0.0

        for g, k, p in used_acc:
            need = dem[k]
            ok = True
            for e in p:
                if used[e] + need > caps[e] + CAP_TOL:
                    ok = False
                    break
            if not ok:
                continue
            for e in p:
                used[e] += need
            final[k] = p
            total += g
        return final, total

    best_gain = 0.0
    best_paths = [None] * K
    best_hops = 0
    best_U = None
    proven = False

    def consider_valid(gv, routes, hops=None):
        nonlocal best_gain, best_paths, best_hops
        hh = hops
        if hh is None:
            hh = 0
            for p in routes:
                if p is not None:
                    hh += len(p)
        if gv > best_gain + GAIN_TOL:
            best_gain = gv
            best_paths = routes
            best_hops = hh
            return True
        if abs(gv - best_gain) <= GAIN_TOL:
            if best_hops == 0 or hh < best_hops:
                best_paths = routes
                best_hops = hh
        return False

    len_active = len(active)
    total_active_p = 0.0
    for k in active:
        total_active_p += pen[k]

    def check_proven():
        nonlocal proven
        if proven:
            return True
        if len_active == 0:
            proven = True
            return True
        if costs_zero:
            tol = 1e-7 * max(1.0, abs(total_active_p))
            if best_gain >= total_active_p - tol:
                proven = True
                return True
        if best_U is not None:
            if integer_objective:
                if best_U < best_gain + 1.0 - 1e-5:
                    proven = True
                    return True
            else:
                tol = 1e-7 * max(1.0, abs(best_gain))
                if best_U <= best_gain + tol:
                    proven = True
                    return True
        return False

    # ------------------------------------------------------------------
    # Grouped reachability / seed paths.
    # ------------------------------------------------------------------
    if active and sorted_unique_caps and monotonic() < deadline - 0.02:
        seed_alloc = min(2.2 if T > 5 else 0.6, max(0.05, 0.12 * max(0.0, deadline - monotonic())))
        seed_end = min(deadline, monotonic() + seed_alloc)

        gf = make_groups(active, True)
        gr = make_groups(active, False)
        use_fwd = len(gf) <= len(gr)
        groups = gf if use_fwd else gr
        rev_flag = not use_fwd

        starts = set()
        for key in groups.keys():
            starts.add(key[0])

        # If many capacity classes per source, widest-path trees first give
        # immediate coverage for all demand classes.
        if groups and len(groups) > 1.4 * max(1, len(starts)):
            wide_groups = {}
            for (start, _c), ks in groups.items():
                lst = wide_groups.get(start)
                if lst is None:
                    wide_groups[start] = list(ks)
                else:
                    lst.extend(ks)
            wide_items = []
            for start, lst in wide_groups.items():
                wide_items.append((max(pen[k] for k in lst), start, lst))
            wide_items.sort(key=lambda z: -z[0])

            wide_end = min(seed_end, monotonic() + max(0.03, 0.55 * (seed_end - monotonic())))
            for _mx, start, lst in wide_items:
                if monotonic() >= wide_end:
                    break
                targets = set((dest_idx[k] if use_fwd else orig_idx[k]) for k in lst)
                g = widest_tree(start, rev_flag, wide_end, targets)
                if g < 0:
                    break
                path_by_target = {}
                for k in lst:
                    if not valid[k]:
                        continue
                    query = dest_idx[k] if use_fwd else orig_idx[k]
                    if stamp[query] != g:
                        valid[k] = False
                        continue
                    bottleneck = dist[query]
                    if bottleneck + CAP_TOL < dem[k]:
                        valid[k] = False
                        continue
                    val = path_by_target.get(query, "__MISSING__")
                    if val == "__MISSING__":
                        pp = reconstruct_tree(g, start, query, rev_flag)
                        val = tuple(pp) if pp else None
                        path_by_target[query] = val
                    if val is None:
                        valid[k] = False
                    else:
                        cache_add(k, val)

        group_items = []
        for (start, c), ks in groups.items():
            valid_ks = [k for k in ks if valid[k]]
            if valid_ks:
                group_items.append((max(pen[k] for k in valid_ks), start, c, valid_ks))
        group_items.sort(key=lambda z: -z[0])

        for _mx, start, c, ks in group_items:
            if monotonic() >= seed_end:
                break
            threshold = sorted_unique_caps[c]
            targets = set((dest_idx[k] if use_fwd else orig_idx[k]) for k in ks)
            if costs_zero:
                g = build_tree(start, threshold, None, rev_flag, seed_end, targets=targets, max_dist=None, zero_weights=True)
            else:
                max_art = max(art[k] for k in ks)
                g = build_tree(
                    start, threshold, search_cost, rev_flag, seed_end, targets=targets, max_dist=max_art, zero_weights=False
                )
            if g < 0:
                break

            path_by_target = {}
            for k in ks:
                if not valid[k]:
                    continue
                query = dest_idx[k] if use_fwd else orig_idx[k]
                if stamp[query] != g:
                    valid[k] = False
                    continue
                val = path_by_target.get(query, "__MISSING__")
                if val == "__MISSING__":
                    pp = reconstruct_tree(g, start, query, rev_flag)
                    val = tuple(pp) if pp else None
                    path_by_target[query] = val
                if val is None:
                    valid[k] = False
                    continue
                if gain_for_path(k, val) > GAIN_TOL:
                    cache_add(k, val)
                else:
                    valid[k] = False

    active = [k for k in active if valid[k]]
    len_active = len(active)
    total_active_p = 0.0
    for k in active:
        total_active_p += pen[k]

    # Capacity-friendly grouped alternative paths.
    if active and sorted_unique_caps and monotonic() < deadline - 0.03:
        gf2 = make_groups(active, True)
        gr2 = make_groups(active, False)
        use_fwd2 = len(gf2) <= len(gr2)
        groups2 = gf2 if use_fwd2 else gr2
        rev2 = not use_fwd2

        if groups2 and maxcap > 0.0:
            cap_weights = [INF_NUM] * m
            for e in routable_arcs:
                ratio = caps[e] / maxcap
                if ratio < 0.0:
                    ratio = 0.0
                elif ratio > 1.0:
                    ratio = 1.0
                cap_weights[e] = search_cost[e] + 0.05 + 0.95 * (1.0 - ratio)

            items2 = []
            for (start, c), ks in groups2.items():
                items2.append((max(pen[k] for k in ks), start, c, ks))
            items2.sort(key=lambda z: -z[0])

            cap_end = min(deadline - 0.02, monotonic() + min(1.1, max(0.05, 0.06 * max(0.0, deadline - monotonic()))))

            for _mx, start, c, ks in items2:
                if monotonic() >= cap_end:
                    break
                threshold = sorted_unique_caps[c]
                targets = set((dest_idx[k] if use_fwd2 else orig_idx[k]) for k in ks)
                g = build_tree(start, threshold, cap_weights, rev2, cap_end, targets=targets, max_dist=None, zero_weights=False)
                if g < 0:
                    break
                path_by_target = {}
                for k in ks:
                    query = dest_idx[k] if use_fwd2 else orig_idx[k]
                    if stamp[query] != g:
                        continue
                    val = path_by_target.get(query, "__MISSING__")
                    if val == "__MISSING__":
                        pp = reconstruct_tree(g, start, query, rev2)
                        val = tuple(pp) if pp else None
                        path_by_target[query] = val
                    if val is not None:
                        cache_add(k, val)

    if active:
        maxA_global = max(art[k] for k in active)
        if not math.isfinite(maxA_global) or maxA_global <= 0.0:
            maxA_global = 1.0
    else:
        maxA_global = 1.0

    hop_base = max(1e-9, maxA_global * 1e-4)
    press_global = maxA_global * 0.06

    order_A = sorted(active, key=lambda k: (-art[k], -pen[k], dem[k]))
    order_p = sorted(active, key=lambda k: (-pen[k], -art[k], dem[k]))
    order_d = sorted(active, key=lambda k: (dem[k], -pen[k], -art[k]))
    order_ah = sorted(
        active,
        key=lambda k: (
            -(art[k] / max(1, hops_est[k])),
            -pen[k],
            dem[k],
        ),
    )

    # ------------------------------------------------------------------
    # Greedy over candidate pool.
    # ------------------------------------------------------------------
    def choose_path_pool(k, rem_arr, base_arr, press_v, hop_v, kind):
        lst = path_pool[k]
        if not lst:
            return None
        need = dem[k]
        best_path = None
        best_score = INF_DIST

        for pth in lst:
            ok = True
            score = 0.0
            for e in pth:
                rv = rem_arr[e]
                if rv + CAP_TOL < need:
                    ok = False
                    break
                rr = (caps[e] - rv + need) * inv_cap[e]
                if rr < 0.0:
                    rr = 0.0
                elif rr > 1.0:
                    rr = 1.0
                if kind == 0:
                    ce = rr * rr
                elif kind == 1:
                    ce = 1.0 / (0.05 + max(0.0, 1.0 - rr))
                elif kind == 2:
                    ce = rr * rr * rr * rr
                else:
                    ce = rr
                score += base_arr[e] + press_v * ce + hop_v
            if ok and score < best_score:
                best_score = score
                best_path = pth
        return best_path

    def greedy_pool(order, base_arr, press_v, hop_v, kind, cutoff):
        rem = list(caps)
        routes = [None] * K
        total_g = 0.0
        completed = True

        for pos, k in enumerate(order):
            if (pos & 15) == 0 and monotonic() >= cutoff:
                completed = False
                break
            if not valid[k]:
                continue
            need = dem[k]
            p = choose_path_pool(k, rem, base_arr, press_v, hop_v, kind)
            if p is None:
                continue
            gv = gain_for_path(k, p)
            if gv > GAIN_TOL:
                for e in p:
                    rem[e] -= need
                routes[k] = p
                total_g += gv
        return total_g, routes, rem, completed

    def fill_dynamic(routes, gain0, order, base_arr, press_v, hop_v, cutoff, max_checks):
        routes = list(routes)
        rem = list(caps)
        for kk in active:
            pp = routes[kk]
            if pp is not None:
                qq = dem[kk]
                for e in pp:
                    rem[e] -= qq
        total_g = gain0
        checked = 0
        completed = True

        for k in order:
            if routes[k] is not None or not valid[k]:
                continue
            if max_checks > 0 and checked >= max_checks:
                break
            if monotonic() >= cutoff:
                completed = False
                break
            checked += 1
            p = find_residual_path(orig_idx[k], dest_idx[k], dem[k], base_arr, press_v, hop_v, rem, cutoff)
            if p is None:
                if monotonic() >= cutoff:
                    completed = False
                    break
                continue
            tp = tuple(p)
            gv = gain_for_path(k, tp)
            if gv > GAIN_TOL:
                need = dem[k]
                for e in tp:
                    rem[e] -= need
                routes[k] = tp
                total_g += gv
                cache_add(k, tp)
        return total_g, routes, completed

    # ------------------------------------------------------------------
    # Initial greedy phase.
    # ------------------------------------------------------------------
    if active and monotonic() < deadline - 0.03:
        init_end = min(deadline - 0.02, monotonic() + min(1.2, max(0.08, 0.10 * max(0.0, deadline - monotonic()))))
        configs = [
            (order_A, 0, 0.06),
            (order_p, 1, 0.05),
            (order_d, 2, 0.07),
            (order_ah, 0, 0.05),
            (order_A, 2, 0.08),
            (order_p, 0, 0.06),
        ]
        first_completed = True
        for ci, (ord_use, kind, mult) in enumerate(configs):
            if monotonic() >= init_end:
                break
            if ci > 0 and not first_completed:
                break
            press_v = maxA_global * mult
            gg, rr, _rem, comp = greedy_pool(ord_use, search_cost, press_v, hop_base, kind, init_end)
            if ci == 0:
                first_completed = comp
            consider_valid(gg, rr)
            if check_proven():
                break

        # Dynamic fill / small full dynamic run.
        if (not proven) and monotonic() < deadline - 0.05:
            dyn_end = min(deadline - 0.03, monotonic() + min(0.55, max(0.05, 0.07 * max(0.0, deadline - monotonic()))))
            ll = len(active)
            prod = ll * max(1, m)
            max_checks = ll if prod <= 1200000 else min(350, ll)
            gg, rr, _comp = fill_dynamic(
                best_paths, best_gain, order_A, search_cost, press_global, hop_base, dyn_end, max_checks
            )
            consider_valid(gg, rr)
            check_proven()

        if (not proven) and monotonic() < deadline - 0.05:
            if len(active) * max(1, m) <= 900000:
                dyn_end2 = min(deadline - 0.03, monotonic() + min(0.45, max(0.04, 0.06 * max(0.0, deadline - monotonic()))))
                gg, rr, _comp = fill_dynamic(
                    [None] * K, 0.0, order_A, search_cost, maxA_global * 0.045, hop_base, dyn_end2, len(active)
                )
                consider_valid(gg, rr)
                check_proven()

    # ------------------------------------------------------------------
    # Exact node-arc MIP for modest instances.
    # ------------------------------------------------------------------
    node_attempted = False

    if (not proven) and active and _HAS_HIGHS and monotonic() < deadline - 0.25:
        can_try_node = False
        if len_active <= 1500:
            sorted_eff = sorted(caps[e] for e in routable_arcs)
            m_eff = len(sorted_eff)
            raw_pair = 0
            for k in active:
                pos = bisect.bisect_left(sorted_eff, dem[k])
                raw_pair += m_eff - pos
                if raw_pair > 100000:
                    break
            if m_eff > 0 and raw_pair <= 100000 and len_active * max(1, m_eff) <= 30000000:
                can_try_node = True

        if can_try_node:
            NODE_VAR_LIMIT = 46000
            NODE_ROW_LIMIT = 68000

            def build_node_arc_model(build_deadline):
                cache_f = {}
                cache_b = {}
                cache_limit = max(16, min(1800, 2000000 // max(1, n)))
                work_b = 0

                def get_reach(start_node, c, forward):
                    nonlocal work_b
                    cache = cache_f if forward else cache_b
                    key = (start_node, c)
                    ent = cache.get(key)
                    if ent is not None:
                        return ent
                    threshold = sorted_unique_caps[c]
                    vis = bytearray(n)
                    vis[start_node] = 1
                    nodes_l = [start_node]
                    stack = [start_node]
                    adj_list = out_adj if forward else in_adj

                    while stack:
                        x = stack.pop()
                        work_b += 1
                        if (work_b & 4095) == 0 and monotonic() >= build_deadline:
                            return None
                        for e in adj_list[x]:
                            if caps[e] + CAP_TOL < threshold:
                                continue
                            y = to_i[e] if forward else from_i[e]
                            if not vis[y]:
                                vis[y] = 1
                                nodes_l.append(y)
                                stack.append(y)
                    bts = bytes(vis)
                    ent = (bts, nodes_l)
                    if len(cache) < cache_limit:
                        cache[key] = ent
                    return ent

                arcs_by_k = [None] * K
                nodes_by_k = [None] * K
                used_flag = bytearray(m)
                used_list = []
                var_est = 0
                row_est = 0

                for idx_k, k in enumerate(active):
                    if (idx_k & 15) == 0 and monotonic() >= build_deadline:
                        return None

                    q = dem[k]
                    s = orig_idx[k]
                    t = dest_idx[k]
                    c = cap_class[k]
                    threshold = sorted_unique_caps[c]

                    ef = get_reach(s, c, True)
                    if ef is None:
                        return None
                    visf, nodesf = ef
                    if not visf[t]:
                        continue

                    eb = get_reach(t, c, False)
                    if eb is None:
                        return None
                    visb, _nodesb = eb

                    arcs = []
                    nodes_set = {s, t}
                    for x in nodesf:
                        if x == t:
                            continue
                        for e in out_adj[x]:
                            if caps[e] + CAP_TOL < threshold:
                                continue
                            y = to_i[e]
                            if y == s:
                                continue
                            if not visb[y]:
                                continue
                            arcs.append(e)
                            nodes_set.add(x)
                            nodes_set.add(y)

                    if not arcs:
                        continue

                    arcs_by_k[k] = arcs
                    nodes_by_k[k] = list(nodes_set)

                    for e in arcs:
                        if not used_flag[e]:
                            used_flag[e] = 1
                            used_list.append(e)

                    var_est += len(arcs) + 1
                    row_est += max(0, len(nodes_set) - 1)
                    if var_est > NODE_VAR_LIMIT or row_est > NODE_ROW_LIMIT:
                        return None

                if not used_list:
                    return None

                caprow = [-1] * m
                row_lb = []
                row_ub = []
                for e in used_list:
                    caprow[e] = len(row_lb)
                    row_lb.append(-INF_NUM)
                    row_ub.append(caps[e])

                col_cost = []
                col_lb = []
                col_ub = []
                integrality = []
                starts = [0]
                indices = []
                values = []

                x_start = [-1] * K

                for k in active:
                    arcs = arcs_by_k[k]
                    if not arcs:
                        continue

                    s = orig_idx[k]
                    t = dest_idx[k]
                    node_row = {}
                    for nd in nodes_by_k[k]:
                        if nd == t:
                            continue
                        node_row[nd] = len(row_lb)
                        row_lb.append(0.0)
                        row_ub.append(0.0)
                        if len(row_lb) > NODE_ROW_LIMIT:
                            return None

                    q = dem[k]
                    x_start[k] = len(col_cost)

                    for e in arcs:
                        u = from_i[e]
                        v = to_i[e]
                        entries = [(caprow[e], q), (node_row[u], 1.0)]
                        if v != t:
                            entries.append((node_row[v], -1.0))
                        entries.sort(key=lambda z: z[0])

                        col_cost.append(q * costs[e])
                        col_lb.append(0.0)
                        col_ub.append(1.0)
                        integrality.append(1)

                        for rr, vv in entries:
                            indices.append(rr)
                            values.append(vv)
                        starts.append(len(indices))

                    # z_k continuous: net flow out of source equals z_k.
                    col_cost.append(-pen[k])
                    col_lb.append(0.0)
                    col_ub.append(1.0)
                    integrality.append(0)
                    indices.append(node_row[s])
                    values.append(-1.0)
                    starts.append(len(indices))

                    if len(col_cost) > NODE_VAR_LIMIT:
                        return None

                if not col_cost or len(row_lb) > NODE_ROW_LIMIT:
                    return None

                return {
                    "ncol": len(col_cost),
                    "nrow": len(row_lb),
                    "col_cost": col_cost,
                    "col_lb": col_lb,
                    "col_ub": col_ub,
                    "row_lb": row_lb,
                    "row_ub": row_ub,
                    "starts": starts,
                    "indices": indices,
                    "values": values,
                    "integrality": integrality,
                    "x_start": x_start,
                    "arcs_by_k": arcs_by_k,
                }

            rem_now = max(0.0, deadline - monotonic())
            if rem_now > 0.35:
                mip_budget = min(0.32 * rem_now, max(0.6, 0.28 * T))
                mip_end = monotonic() + mip_budget
                build_end = min(mip_end - 0.05, monotonic() + min(2.0, max(0.15, 0.28 * mip_budget)))
                model = build_node_arc_model(build_end)

                if model is not None and mip_end - monotonic() > 0.10:
                    tl = mip_end - monotonic() - 0.03
                    node_attempted = True
                    res = _run_highs(
                        model["ncol"],
                        model["nrow"],
                        model["col_cost"],
                        model["col_lb"],
                        model["col_ub"],
                        model["row_lb"],
                        model["row_ub"],
                        model["starts"],
                        model["indices"],
                        model["values"],
                        model["integrality"],
                        tl,
                        mip_rel_gap=1e-7,
                        mip_abs_gap=(0.35 if integer_objective else 1e-4),
                    )
                    if res is not None:
                        cv = res["col_value"]
                        cand = [None] * K
                        x_start = model["x_start"]
                        arcs_by_k = model["arcs_by_k"]

                        for k in active:
                            st = x_start[k]
                            arcs = arcs_by_k[k]
                            if st < 0 or not arcs:
                                continue
                            selected = []
                            for j, e in enumerate(arcs):
                                idxc = st + j
                                if idxc < len(cv) and cv[idxc] > 0.5:
                                    selected.append(e)
                            if not selected:
                                continue

                            s = orig_idx[k]
                            t = dest_idx[k]
                            adj_sel = {}
                            for e in selected:
                                u = from_i[e]
                                lst = adj_sel.get(u)
                                if lst is None:
                                    adj_sel[u] = [e]
                                else:
                                    lst.append(e)

                            prev_node = {s: -1}
                            prev_e = {}
                            queue = deque([s])
                            found = False
                            while queue and not found:
                                x = queue.popleft()
                                for e in adj_sel.get(x, ()):
                                    y = to_i[e]
                                    if y not in prev_node:
                                        prev_node[y] = x
                                        prev_e[y] = e
                                        if y == t:
                                            found = True
                                            break
                                        queue.append(y)
                            if not found:
                                continue

                            arr = []
                            cur = t
                            ok = True
                            steps = 0
                            while cur != s:
                                e = prev_e.get(cur, -1)
                                if e < 0:
                                    ok = False
                                    break
                                arr.append(e)
                                cur = prev_node[cur]
                                steps += 1
                                if steps > n + 2:
                                    ok = False
                                    break
                            if not ok:
                                continue
                            arr.reverse()
                            cand[k] = tuple(arr)

                        valid_routes, valid_gain = evaluate_routes(cand)
                        consider_valid(valid_gain, valid_routes)

                        if res["optimal"]:
                            mg = -float(res["obj"])
                            tol_g = max(1e-3, 1e-6 * max(1.0, abs(mg)))
                            if valid_gain >= mg - tol_g:
                                proven = True

    # ------------------------------------------------------------------
    # Column generation (when full node-arc MIP was not attempted).
    # ------------------------------------------------------------------
    def lp_gap_closed(best_val, upper_val):
        if upper_val is None:
            return False
        if integer_objective:
            target = math.floor(upper_val + 1e-5)
            if target < 0:
                target = 0
            return best_val >= target - 1e-6
        tol = max(1e-6, 1e-8 * abs(upper_val))
        return best_val >= upper_val - tol

    if (not proven) and (not node_attempted) and active and _HAS_HIGHS and monotonic() < deadline - 0.6:
        cg_gf = make_groups(active, True)
        cg_gr = make_groups(active, False)
        n_groups_cg = min(len(cg_gf), len(cg_gr))

        if len_active <= 2500 and n_groups_cg <= 650:
            cg_forward = len(cg_gf) <= len(cg_gr)
            cg_groups = cg_gf if cg_forward else cg_gr
            cg_items = []
            for (start, c), ks in cg_groups.items():
                cg_items.append((max(pen[k] for k in ks), start, c, ks))
            cg_items.sort(key=lambda z: -z[0])

            cg_budget = min(0.20 * max(0.0, deadline - monotonic()), max(0.4, 0.18 * T))
            cg_end = monotonic() + cg_budget
            mip_slice = min(1.2, 0.25 * cg_budget)
            cg_loop_end = cg_end - mip_slice

            cols = []
            col_seen = [None] * K
            active_k_set = set()
            active_a_set = set()
            max_pool_cols = max(5000, min(80000, 25 * max(1, len_active) + 5000))

            def add_col(k, path, pcost=None):
                if path is None or len(path) == 0:
                    return False
                if len(cols) >= max_pool_cols:
                    return False
                if pcost is None:
                    pcost = path_cost_sum(path)
                gain = pen[k] - dem[k] * pcost
                if gain <= GAIN_TOL:
                    return False
                s = col_seen[k]
                if s is None:
                    s = set()
                    col_seen[k] = s
                if path in s:
                    return False
                s.add(path)
                cols.append((k, path, gain))
                active_k_set.add(k)
                for a in path:
                    active_a_set.add(a)
                cache_add(k, path)
                return True

            for k in active:
                lst = path_pool[k]
                if not lst:
                    continue
                lim = min(len(lst), 6)
                for i in range(lim):
                    if len(cols) >= max_pool_cols:
                        break
                    add_col(k, lst[i])
                if len(cols) >= max_pool_cols:
                    break

            for k in active:
                p = best_paths[k]
                if p is not None and len(cols) < max_pool_cols:
                    add_col(k, p)

            def build_master_matrix(is_mip):
                if not cols:
                    return None
                k_list = list(active_k_set)
                a_list = list(active_a_set)
                nk = len(k_list)
                nrow = nk + len(a_list)
                k_row = {k: i for i, k in enumerate(k_list)}
                a_row = {a: nk + i for i, a in enumerate(a_list)}

                row_lb = [-INF_NUM] * nrow
                row_ub = [1.0] * nk + [caps[a] for a in a_list]

                ncol = len(cols)
                col_cost = [0.0] * ncol
                col_lb = [0.0] * ncol
                col_ub = [1.0 if is_mip else INF_NUM] * ncol
                starts = [0]
                indices = []
                values = []

                for j, (k, path, gain) in enumerate(cols):
                    col_cost[j] = -gain
                    entries = [(k_row[k], 1.0)]
                    qk = dem[k]
                    for a in path:
                        entries.append((a_row[a], qk))
                    entries.sort(key=lambda z: z[0])
                    for rr, vv in entries:
                        indices.append(rr)
                        values.append(vv)
                    starts.append(len(indices))

                return {
                    "ncol": ncol,
                    "nrow": nrow,
                    "col_cost": col_cost,
                    "col_lb": col_lb,
                    "col_ub": col_ub,
                    "row_lb": row_lb,
                    "row_ub": row_ub,
                    "starts": starts,
                    "indices": indices,
                    "values": values,
                    "k_row": k_row,
                    "a_row": a_row,
                }

            def price_candidates(alpha, beta, cutoff_time):
                lengths = [0.0] * m
                allzero = True
                for e in routable_arcs:
                    w = search_cost[e] + beta[e] + 1e-12
                    lengths[e] = w
                    if abs(w) > 1e-12:
                        allzero = False

                cands = []
                complete = True

                for _mx, start, c, ks in cg_items:
                    if monotonic() >= cutoff_time:
                        complete = False
                        break
                    threshold = sorted_unique_caps[c]
                    act = []
                    max_cut = -1.0
                    targets = set()
                    for k in ks:
                        rem_gain = pen[k] - alpha[k]
                        if rem_gain <= 1e-8:
                            continue
                        cut = rem_gain / max(1e-12, dem[k])
                        act.append((k, rem_gain))
                        if cut > max_cut:
                            max_cut = cut
                        targets.add(dest_idx[k] if cg_forward else orig_idx[k])
                    if not act:
                        continue

                    g = build_tree(
                        start,
                        threshold,
                        lengths,
                        not cg_forward,
                        cutoff_time,
                        targets=targets,
                        max_dist=max_cut + 1e-9,
                        zero_weights=allzero,
                    )
                    if g < 0:
                        complete = False
                        break

                    path_cache_t = {}
                    for k, rem_gain in act:
                        target = dest_idx[k] if cg_forward else orig_idx[k]
                        if stamp[target] != g:
                            continue
                        dt = dist[target]
                        red = rem_gain - dem[k] * dt
                        tol_red = max(1e-7, 1e-9 * max(1.0, abs(pen[k]), abs(alpha[k])))
                        if red <= tol_red:
                            continue

                        val = path_cache_t.get(target, "__MISSING__")
                        if val == "__MISSING__":
                            pp = reconstruct_tree(g, start, target, not cg_forward)
                            if pp:
                                tpp = tuple(pp)
                                pc = path_cost_sum(tpp)
                                val = (tpp, pc)
                            else:
                                val = None
                            path_cache_t[target] = val
                        if val is None:
                            continue
                        pth, pc = val
                        if gain_for_path(k, pth) <= GAIN_TOL:
                            continue
                        cands.append((red, k, pth, pc))

                return cands, complete

            def add_candidates(cands):
                if not cands:
                    return 0, False
                cands.sort(key=lambda z: -z[0])
                added = 0
                pool_hit = False
                for _red, k, pth, pc in cands:
                    if len(cols) >= max_pool_cols:
                        pool_hit = True
                        break
                    if add_col(k, pth, pc):
                        added += 1
                return added, pool_hit

            if not cols and cg_items and monotonic() < cg_loop_end:
                alpha0 = [0.0] * K
                beta0 = [0.0] * m
                cands0, _comp0 = price_candidates(alpha0, beta0, cg_loop_end)
                add_candidates(cands0)

            max_iter_cg = 25 if len_active <= 500 else (15 if len_active <= 1500 else 9)
            iter_cg = 0
            lp_upper_gain = None
            lp_bound_valid = False

            while cols and monotonic() < cg_loop_end and iter_cg < max_iter_cg:
                mat = build_master_matrix(False)
                if mat is None:
                    break
                tl = min(cg_loop_end - monotonic(), cg_end - monotonic())
                if tl <= 0.03:
                    break

                res = _run_highs(
                    mat["ncol"],
                    mat["nrow"],
                    mat["col_cost"],
                    mat["col_lb"],
                    mat["col_ub"],
                    mat["row_lb"],
                    mat["row_ub"],
                    mat["starts"],
                    mat["indices"],
                    mat["values"],
                    None,
                    tl,
                    1e-7,
                )
                if res is None or not res["optimal"]:
                    break
                rd = res["row_dual"]
                if not res["dual_valid"] or len(rd) < mat["nrow"]:
                    break

                lp_gain = -float(res["obj"])
                if -1e-4 < lp_gain < 0.0:
                    lp_gain = 0.0

                alpha = [0.0] * K
                beta = [0.0] * m
                for k, row in mat["k_row"].items():
                    val = -float(rd[row])
                    if val > 0.0:
                        alpha[k] = val
                for a, row in mat["a_row"].items():
                    val = -float(rd[row])
                    if val > 0.0:
                        beta[a] = val

                cands, complete = price_candidates(alpha, beta, cg_loop_end)
                added, pool_hit = add_candidates(cands)

                if added == 0:
                    if complete and not pool_hit and not neg_cost_flag:
                        lp_upper_gain = max(0.0, lp_gain)
                        lp_bound_valid = True
                    break
                iter_cg += 1

            if lp_bound_valid and lp_upper_gain is not None:
                if best_U is None or lp_upper_gain < best_U:
                    best_U = lp_upper_gain
                if lp_gap_closed(best_gain, lp_upper_gain):
                    proven = True

            # Improve heuristic from newly generated paths.
            if not proven and active and monotonic() < cg_end - 0.12:
                micro_end = min(cg_end - 0.10, monotonic() + min(0.45, max(0.05, 0.05 * max(0.0, deadline - monotonic()))))
                for ord_use, kind in ((order_A, 0), (order_p, 2)):
                    if monotonic() >= micro_end:
                        break
                    gg, rr, _rem, _comp = greedy_pool(ord_use, search_cost, maxA_global * 0.055, hop_base, kind, micro_end)
                    consider_valid(gg, rr)

            # Restricted master MIP over generated columns.
            if (not proven) and cols and monotonic() < cg_end - 0.08:
                mat = build_master_matrix(True)
                if mat is not None:
                    tl = cg_end - monotonic() - 0.02
                    if tl > 0.05:
                        ncols_before = len(cols)
                        res_m = _run_highs(
                            mat["ncol"],
                            mat["nrow"],
                            mat["col_cost"],
                            mat["col_lb"],
                            mat["col_ub"],
                            mat["row_lb"],
                            mat["row_ub"],
                            mat["starts"],
                            mat["indices"],
                            mat["values"],
                            [1] * mat["ncol"],
                            tl,
                            mip_rel_gap=1e-6,
                            mip_abs_gap=(0.35 if integer_objective else 1e-4),
                        )
                        if res_m is not None:
                            cv = res_m["col_value"]
                            mip_routes = [None] * K
                            chosen_g = {}
                            limj = min(len(cv), ncols_before)
                            for j in range(limj):
                                if cv[j] > 0.5:
                                    kk, pp, gg = cols[j]
                                    old = chosen_g.get(kk)
                                    if old is None or gg > old:
                                        chosen_g[kk] = gg
                                        mip_routes[kk] = pp
                            valid_routes, valid_gain = evaluate_routes(mip_routes)
                            consider_valid(valid_gain, valid_routes)
                            if lp_bound_valid and lp_gap_closed(best_gain, lp_upper_gain):
                                proven = True

    # ------------------------------------------------------------------
    # Lagrangian relaxation for capacity prices and global upper bound.
    # ------------------------------------------------------------------
    lam_guide = [0.0] * m
    dual_score = [0.0] * K

    if (not proven) and active and monotonic() < deadline - 0.08:
        lf = make_groups(active, True)
        lr = make_groups(active, False)
        use_rev_lag = len(lr) < len(lf)
        chosen_groups = lr if use_rev_lag else lf

        lag_items = []
        for (start, c), ks in chosen_groups.items():
            lag_items.append((max(pen[k] for k in ks), start, c, ks, max(art[k] for k in ks)))
        lag_items.sort(key=lambda z: -z[0])

        lag_budget = min(0.16 * max(0.0, deadline - monotonic()), max(0.25, 0.18 * T))
        lag_end = monotonic() + lag_budget

        if len_active <= 100:
            max_lag_iters = 36
        elif len_active <= 800:
            max_lag_iters = 22
        elif len_active <= 4000:
            max_lag_iters = 13
        else:
            max_lag_iters = 9

        lam = [0.0] * m
        lam_cap = max(1e-9, maxA_global * 1.5)
        best_lam = None
        best_dual = None
        alpha_l = 1.5
        lag_stall = 0

        for _it in range(max_lag_iters):
            if monotonic() >= lag_end:
                break

            has_lam = False
            weights_lag = [0.0] * m
            for e in routable_arcs:
                le = lam[e]
                if le > 0.0:
                    has_lam = True
                weights_lag[e] = search_cost[e] + le
            zero_lag = costs_zero and (not has_lam)

            usage = [0.0] * m
            contrib = 0.0
            processed_p = 0.0
            incomplete = False
            dual_latest = [0.0] * K

            for _mx, start, c, ks, maxa in lag_items:
                if monotonic() >= lag_end:
                    incomplete = True
                    break

                threshold = sorted_unique_caps[c]
                targets = set((orig_idx[k] if use_rev_lag else dest_idx[k]) for k in ks)
                g = build_tree(
                    start, threshold, weights_lag, use_rev_lag, lag_end, targets=targets, max_dist=maxa, zero_weights=zero_lag
                )
                if g < 0:
                    incomplete = True
                    break

                path_by_target = {}
                cnt = 0
                for k in ks:
                    cnt += 1
                    if (cnt & 63) == 0 and monotonic() >= lag_end:
                        incomplete = True
                        break

                    processed_p += pen[k]
                    qnode = orig_idx[k] if use_rev_lag else dest_idx[k]
                    if stamp[qnode] != g:
                        continue

                    dval = dist[qnode]
                    aval = art[k]
                    if dval < aval - 1e-12:
                        cval = (aval - dval) * dem[k]
                        if cval > 0.0:
                            contrib += cval
                            dual_latest[k] = cval

                            val = path_by_target.get(qnode, "__MISSING__")
                            if val == "__MISSING__":
                                pp = reconstruct_tree(g, start, qnode, use_rev_lag)
                                val = tuple(pp) if pp else None
                                path_by_target[qnode] = val
                            if val is not None:
                                need = dem[k]
                                for e in val:
                                    usage[e] += need
                                if gain_for_path(k, val) > GAIN_TOL:
                                    cache_add(k, val)

                if incomplete:
                    break

            allow_bound = not neg_cost_flag
            U = None
            if allow_bound:
                lambda_c = 0.0
                for e in routable_arcs:
                    if lam[e] != 0.0:
                        lambda_c += lam[e] * caps[e]
                unpriced = total_active_p - processed_p
                if unpriced < 0.0:
                    unpriced = 0.0
                U = lambda_c + contrib + unpriced
                if not math.isfinite(U):
                    U = None

            if U is not None:
                if best_U is None or U < best_U - 1e-9:
                    best_U = U
                    best_lam = list(lam)
                    if not incomplete:
                        best_dual = list(dual_latest)
                elif abs(U - best_U) <= 1e-9 and (not incomplete) and best_dual is None:
                    best_dual = list(dual_latest)

            if check_proven():
                break
            if incomplete:
                break

            num = U - best_gain if U is not None else 0.0
            if num <= 0.0:
                break

            norm2 = 0.0
            for e in routable_arcs:
                dif = usage[e] - caps[e]
                if dif > 0.0 or lam[e] > 0.0:
                    norm2 += dif * dif
            if norm2 <= 1e-18:
                break

            step = alpha_l * num / norm2
            if not math.isfinite(step):
                break

            for e in routable_arcs:
                dif = usage[e] - caps[e]
                nl = lam[e] + step * dif
                if nl < 0.0:
                    nl = 0.0
                elif nl > lam_cap:
                    nl = lam_cap
                lam[e] = nl

            if U is not None:
                if best_U is not None and U >= best_U - 1e-7:
                    lag_stall += 1
                    if lag_stall >= 3:
                        alpha_l *= 0.65
                        lag_stall = 0
                        if alpha_l < 0.05:
                            break
                else:
                    lag_stall = 0
                    alpha_l = min(2.0, alpha_l * 1.04)

        if best_lam is not None:
            lam_guide = best_lam
        if best_dual is not None:
            dual_score = best_dual

    check_proven()

    basew_lam = [search_cost[e] + lam_guide[e] for e in range(m)]
    order_dual = sorted(active, key=lambda k: (-dual_score[k], -pen[k], dem[k]))

    # ------------------------------------------------------------------
    # Extra Lagrange-guided greedy starts.
    # ------------------------------------------------------------------
    if (not proven) and active and monotonic() < deadline - 0.06:
        extra_end = min(deadline - 0.04, monotonic() + min(0.8, max(0.06, 0.08 * max(0.0, deadline - monotonic()))))
        extra_cfgs = (
            (order_dual, 0, 0.06),
            (order_A, 1, 0.05),
            (order_ah, 2, 0.06),
        )
        for ci, (ord_use, kind, mult) in enumerate(extra_cfgs):
            if monotonic() >= extra_end:
                break
            gg, rr, _rem, comp = greedy_pool(ord_use, basew_lam, maxA_global * mult, hop_base, kind, extra_end)
            consider_valid(gg, rr)
            if check_proven():
                break
            if ci == 0 and not comp:
                break

        if (not proven) and monotonic() < deadline - 0.05:
            dyn_end = min(deadline - 0.03, monotonic() + min(0.40, max(0.04, 0.05 * max(0.0, deadline - monotonic()))))
            max_chk = len(active) if len(active) * max(1, m) <= 1200000 else min(220, len(active))
            gg, rr, _comp = fill_dynamic(
                best_paths, best_gain, order_dual, basew_lam, maxA_global * 0.055, hop_base, dyn_end, max_chk
            )
            consider_valid(gg, rr)
            check_proven()

    # ------------------------------------------------------------------
    # ALNS / VND phase.
    # ------------------------------------------------------------------
    if (not proven) and active and monotonic() < deadline - 0.04:
        best_paths, best_gain = evaluate_routes(best_paths)
        best_hops = 0
        for k in active:
            if best_paths[k] is not None:
                best_hops += len(best_paths[k])

        rng = random.Random((K * 1000003 + n * 9176 + m * 37 + 12345) & 0xFFFFFFFF)

        hop_eps_global = hop_base
        basew_use = basew_lam
        press_current = press_global
        block_penalty_global = max(1.0, maxA_global * 8.0)

        cur_paths = [None] * K
        rem = list(caps)
        users = [None] * m
        cur_gain = [0.0] * K
        G = 0.0
        cur_hops = 0
        acc_set = set()

        def apply_add(k, pth):
            nonlocal G, cur_hops
            if pth is None or len(pth) == 0 or cur_paths[k] is not None:
                return
            gv = gain_for_path(k, pth)
            if gv <= GAIN_TOL:
                return
            tp = pth if isinstance(pth, tuple) else tuple(pth)
            need = dem[k]
            cur_paths[k] = tp
            cur_gain[k] = gv
            for e in tp:
                rem[e] -= need
                st = users[e]
                if st is None:
                    st = set()
                    users[e] = st
                st.add(k)
            G += gv
            cur_hops += len(tp)
            acc_set.add(k)

        def apply_remove(k):
            nonlocal G, cur_hops
            tp = cur_paths[k]
            if tp is None:
                return
            need = dem[k]
            gv = cur_gain[k]
            for e in tp:
                rem[e] += need
                st = users[e]
                if st is not None:
                    st.discard(k)
                    if not st:
                        users[e] = None
            cur_paths[k] = None
            cur_gain[k] = 0.0
            G -= gv
            cur_hops -= len(tp)
            acc_set.discard(k)

        def rebuild_state(pth_list):
            nonlocal cur_paths, rem, users, cur_gain, G, cur_hops, acc_set
            cur_paths = [None] * K
            rem = list(caps)
            users = [None] * m
            cur_gain = [0.0] * K
            G = 0.0
            cur_hops = 0
            acc_set = set()
            for kk in active:
                pp = pth_list[kk]
                if pp is not None:
                    apply_add(kk, pp)

        def snapshot_best():
            nonlocal best_gain, best_paths, best_hops
            if G > best_gain + GAIN_TOL:
                best_gain = G
                best_paths = list(cur_paths)
                best_hops = cur_hops
                return True
            if abs(G - best_gain) <= GAIN_TOL and (best_hops == 0 or cur_hops < best_hops):
                best_paths = list(cur_paths)
                best_hops = cur_hops
            return False

        for kk in active:
            pp = best_paths[kk]
            if pp is not None:
                apply_add(kk, pp)
        best_gain = G
        best_paths = list(cur_paths)
        best_hops = cur_hops

        def choose_weighted(weights):
            total = 0.0
            for w in weights:
                total += w
            if total <= 0.0:
                return 0
            x = rng.random() * total
            cacc = 0.0
            for i, w in enumerate(weights):
                cacc += w
                if x <= cacc:
                    return i
            return len(weights) - 1

        def sample_accepted(cnt, extra_exclude=None):
            if cnt <= 0 or not acc_set:
                return []
            res = []
            chosen = set(extra_exclude) if extra_exclude else set()
            L = len(active)
            if L <= 0:
                return []
            tries = 0
            max_tries = max(80, cnt * 40)
            while len(res) < cnt and tries < max_tries:
                kk = active[rng.randrange(L)]
                tries += 1
                if cur_paths[kk] is not None and kk not in chosen:
                    chosen.add(kk)
                    res.append(kk)
            if len(res) < cnt:
                for kk in acc_set:
                    if kk not in chosen:
                        chosen.add(kk)
                        res.append(kk)
                        if len(res) >= cnt:
                            break
            return res

        arcs_by_lam = []
        if routable_arcs:
            arcs_by_lam = heapq.nlargest(64, routable_arcs, key=lambda e: lam_guide[e])

        def choose_busy_arc():
            best_e = None
            best_score = -1.0
            if m <= 600:
                for e in range(m):
                    st = users[e]
                    if not st:
                        continue
                    util = (caps[e] - rem[e]) * inv_cap[e]
                    if util > best_score:
                        best_score = util
                        best_e = e
            else:
                cand_es = []
                Lr = len(routable_arcs)
                if Lr > 0:
                    for _ in range(min(56, max(8, Lr))):
                        cand_es.append(routable_arcs[rng.randrange(Lr)])
                for e in arcs_by_lam[:16]:
                    cand_es.append(e)
                for kk in sample_accepted(min(5, len(acc_set))):
                    pp = cur_paths[kk]
                    if pp:
                        step = max(1, len(pp) // 8)
                        for e in pp[::step]:
                            cand_es.append(e)
                for e in cand_es:
                    if e is None:
                        continue
                    st = users[e]
                    if not st:
                        continue
                    util = (caps[e] - rem[e]) * inv_cap[e]
                    if util > best_score:
                        best_score = util
                        best_e = e
            if best_e is None:
                for kk in acc_set:
                    pp = cur_paths[kk]
                    if pp:
                        return pp[0]
            return best_e

        def destroy_select(op, rcount):
            if rcount <= 0 or not acc_set:
                return []
            rcount = min(rcount, len(acc_set))
            if op == 0:
                return sample_accepted(rcount)
            if op == 1:
                res = []
                used = set()
                for kk in reversed(order_p):
                    if cur_paths[kk] is not None and kk not in used:
                        used.add(kk)
                        res.append(kk)
                        if len(res) >= rcount:
                            return res
                res.extend(sample_accepted(rcount - len(res), used))
                return res
            if op == 2:
                res = []
                used = set()
                for kk in reversed(order_A):
                    if cur_paths[kk] is not None and kk not in used:
                        used.add(kk)
                        res.append(kk)
                        if len(res) >= rcount:
                            return res
                res.extend(sample_accepted(rcount - len(res), used))
                return res
            if op == 3:
                e = choose_busy_arc()
                res = []
                used = set()
                if e is not None and users[e]:
                    lst = list(users[e])
                    lst.sort(
                        key=lambda b: (
                            cur_gain[b] / max(float(dem[b]), 1e-9),
                            cur_gain[b],
                        )
                    )
                    for b in lst:
                        if b not in used:
                            used.add(b)
                            res.append(b)
                            if len(res) >= rcount:
                                return res
                res.extend(sample_accepted(rcount - len(res), used))
                return res

            seed_list = sample_accepted(1)
            if not seed_list:
                return sample_accepted(rcount)
            seed = seed_list[0]
            related = {seed}
            pp = cur_paths[seed]
            if pp:
                for e in pp:
                    st = users[e]
                    if st:
                        related.update(st)
            rel_list = list(related)
            rng.shuffle(rel_list)
            res = rel_list[:rcount]
            used = set(res)
            if len(res) < rcount:
                res.extend(sample_accepted(rcount - len(res), used))
            return res

        def gather_candidates(mode, removed, limit):
            cand = list(removed)
            seen = set(cand)
            if limit <= 0:
                if len(cand) > 1:
                    rng.shuffle(cand)
                return cand

            if mode == 4:
                extra = 0
                L = len(active)
                tries = 0
                max_tries = limit * 25 + 100
                while extra < limit and tries < max_tries and L > 0:
                    kk = active[rng.randrange(L)]
                    tries += 1
                    if cur_paths[kk] is None and kk not in seen:
                        seen.add(kk)
                        cand.append(kk)
                        extra += 1
                if extra < limit:
                    for kk in active:
                        if cur_paths[kk] is None and kk not in seen:
                            seen.add(kk)
                            cand.append(kk)
                            extra += 1
                            if extra >= limit:
                                break
            else:
                if mode == 0:
                    ord_use = order_p
                elif mode == 1:
                    ord_use = order_A
                elif mode == 2:
                    ord_use = order_d
                elif mode == 3:
                    ord_use = order_dual
                else:
                    ord_use = order_ah
                extra = 0
                for kk in ord_use:
                    if cur_paths[kk] is None and kk not in seen:
                        seen.add(kk)
                        cand.append(kk)
                        extra += 1
                        if extra >= limit:
                            break

            if len(cand) > 1:
                if mode == 0:
                    cand.sort(key=lambda kk: (-pen[kk], -art[kk], dem[kk]))
                elif mode == 1:
                    cand.sort(key=lambda kk: (-art[kk], -pen[kk], dem[kk]))
                elif mode == 2:
                    cand.sort(key=lambda kk: (dem[kk], -pen[kk], -art[kk]))
                elif mode == 3:
                    cand.sort(key=lambda kk: (-dual_score[kk], -pen[kk], dem[kk]))
                elif mode == 5:
                    cand.sort(
                        key=lambda kk: (
                            -(art[kk] / max(1, hops_est[kk])),
                            -pen[kk],
                            dem[kk],
                        )
                    )
                else:
                    rng.shuffle(cand)
            return cand

        def repair_state(mode, removed, limit, cutoff):
            cand = gather_candidates(mode, removed, limit)
            inserted = []
            dyn_prob = 0.18 if len_active <= 2500 else 0.09
            for k in cand:
                if monotonic() >= cutoff:
                    break
                if cur_paths[k] is not None or not valid[k]:
                    continue
                need = dem[k]
                path = try_cached_path(k, basew_use, press_current, hop_eps_global, rem)
                if path is None or rng.random() < dyn_prob:
                    p2 = find_residual_path(
                        orig_idx[k], dest_idx[k], need, basew_use, press_current, hop_eps_global, rem, cutoff
                    )
                    if p2 is not None:
                        path = p2
                    elif path is None and monotonic() >= cutoff:
                        break
                if path is None:
                    continue
                tp = path if isinstance(path, tuple) else tuple(path)
                gv = gain_for_path(k, tp)
                if gv > GAIN_TOL:
                    apply_add(k, tp)
                    cache_add(k, tp)
                    inserted.append(k)
            return inserted

        def path_residual_feasible(k, path):
            need = dem[k]
            for e in path:
                if rem[e] + CAP_TOL < need:
                    return False
            return True

        def try_ejection(k, depth, cutoff):
            if cur_paths[k] is not None or not valid[k]:
                return False
            need = dem[k]

            path = try_cached_path(k, basew_use, press_current, hop_eps_global, rem)
            if path is not None:
                tp = path if isinstance(path, tuple) else tuple(path)
                if gain_for_path(k, tp) > GAIN_TOL:
                    apply_add(k, tp)
                    return True

            path = find_residual_path(orig_idx[k], dest_idx[k], need, basew_use, press_current, hop_eps_global, rem, cutoff)
            if path is not None:
                tp = tuple(path)
                if gain_for_path(k, tp) > GAIN_TOL:
                    apply_add(k, tp)
                    cache_add(k, tp)
                    return True
                return False
            if monotonic() >= cutoff:
                return False

            path = find_soft_path(
                orig_idx[k], dest_idx[k], need, basew_use, press_current, hop_eps_global, rem, block_penalty_global, cutoff
            )
            if path is None:
                return False
            tp = tuple(path)

            selected = set()
            for e in tp:
                deficit = need - rem[e]
                if deficit > CAP_TOL:
                    st = users[e]
                    if not st:
                        return False
                    arr = sorted(
                        st,
                        key=lambda b: (
                            cur_gain[b] / max(float(dem[b]), 1e-9),
                            cur_gain[b],
                        ),
                    )
                    freed = 0.0
                    for b in arr:
                        if b not in selected:
                            selected.add(b)
                        freed += dem[b]
                        if freed + CAP_TOL >= deficit:
                            break
                    if freed + CAP_TOL < deficit:
                        return False
                    if len(selected) > depth:
                        return False

            if not selected:
                if path_residual_feasible(k, tp):
                    gv = gain_for_path(k, tp)
                    if gv > GAIN_TOL:
                        apply_add(k, tp)
                        cache_add(k, tp)
                        return True
                return False

            saved_paths = {}
            saved_gains = {}
            for b in selected:
                saved_paths[b] = cur_paths[b]
                saved_gains[b] = cur_gain[b]

            old_G = G
            for b in selected:
                apply_remove(b)

            ok = path_residual_feasible(k, tp)
            gv_k = gain_for_path(k, tp)
            if not ok or gv_k <= GAIN_TOL:
                for b in selected:
                    apply_add(b, saved_paths[b])
                return False

            apply_add(k, tp)

            ordered_blockers = sorted(selected, key=lambda b: -saved_gains[b])
            for b in ordered_blockers:
                if monotonic() >= cutoff:
                    break
                if cur_paths[b] is not None:
                    continue
                pathb = try_cached_path(b, basew_use, press_current, hop_eps_global, rem)
                if pathb is None:
                    pathb = find_residual_path(
                        orig_idx[b], dest_idx[b], dem[b], basew_use, press_current, hop_eps_global, rem, cutoff
                    )
                if pathb is not None:
                    tpb = pathb if isinstance(pathb, tuple) else tuple(pathb)
                    if gain_for_path(b, tpb) > GAIN_TOL:
                        apply_add(b, tpb)
                        cache_add(b, tpb)

            if G > old_G + GAIN_TOL:
                cache_add(k, tp)
                return True

            if cur_paths[k] is not None:
                apply_remove(k)
            for b in selected:
                if cur_paths[b] is not None:
                    apply_remove(b)
            for b in selected:
                apply_add(b, saved_paths[b])
            return False

        def run_ejection_pass(max_cands, depth, cutoff, variant):
            cands = []
            seen = set()
            if variant % 3 == 0:
                base_ord = order_p
            elif variant % 3 == 1:
                base_ord = order_A
            else:
                base_ord = order_dual
            for kk in base_ord:
                if cur_paths[kk] is None and kk not in seen:
                    seen.add(kk)
                    cands.append(kk)
                    if len(cands) >= max_cands:
                        break
            if len(cands) < max_cands:
                for kk in order_p:
                    if cur_paths[kk] is None and kk not in seen:
                        seen.add(kk)
                        cands.append(kk)
                        if len(cands) >= max_cands:
                            break
            improved_count = 0
            for kk in cands:
                if monotonic() >= cutoff:
                    break
                if cur_paths[kk] is not None:
                    continue
                if try_ejection(kk, depth, cutoff):
                    improved_count += 1
            return improved_count

        def run_reroute_pass(max_items, cutoff):
            if not acc_set or max_items <= 0:
                return
            cands = []
            seen = set()
            e = choose_busy_arc()
            if e is not None and users[e]:
                for b in list(users[e]):
                    if b not in seen:
                        seen.add(b)
                        cands.append(b)
                        if len(cands) >= max_items:
                            break
            if len(cands) < max_items:
                fill = sample_accepted(max_items - len(cands), seen)
                for b in fill:
                    if b not in seen:
                        seen.add(b)
                        cands.append(b)

            for kk in cands[:max_items]:
                if monotonic() >= cutoff:
                    break
                oldp = cur_paths[kk]
                if oldp is None:
                    continue
                oldgain = cur_gain[kk]
                need = dem[kk]

                apply_remove(kk)
                if monotonic() >= cutoff:
                    apply_add(kk, oldp)
                    break

                old_score = path_score_path(kk, oldp, basew_use, press_current, hop_eps_global, rem)
                best_new = None

                cp = try_cached_path(kk, basew_use, press_current, hop_eps_global, rem)
                if cp is not None and tuple(cp) != oldp:
                    cg = gain_for_path(kk, cp)
                    if cg + GAIN_TOL >= oldgain:
                        cs = path_score_path(kk, cp, basew_use, press_current, hop_eps_global, rem)
                        if cg > oldgain + GAIN_TOL or cs < old_score - 1e-9:
                            best_new = cp

                if best_new is None and monotonic() < cutoff:
                    npth = find_residual_path(
                        orig_idx[kk], dest_idx[kk], need, basew_use, press_current, hop_eps_global, rem, cutoff
                    )
                    if npth is not None and tuple(npth) != oldp:
                        ntp = tuple(npth)
                        ng = gain_for_path(kk, ntp)
                        if ng + GAIN_TOL >= oldgain:
                            ns = path_score_path(kk, ntp, basew_use, press_current, hop_eps_global, rem)
                            if ng > oldgain + GAIN_TOL or ns < old_score - 1e-9:
                                best_new = ntp

                if best_new is not None:
                    apply_add(kk, best_new)
                    cache_add(kk, best_new)
                else:
                    apply_add(kk, oldp)

        def run_random_restart(cutoff):
            if not active or monotonic() >= cutoff:
                return False
            mode = rng.randrange(4)
            if mode == 0:
                base_ord = order_p
            elif mode == 1:
                base_ord = order_A
            elif mode == 2:
                base_ord = order_dual
            else:
                base_ord = order_d

            scored = []
            for kk in active:
                if mode == 0:
                    val = pen[kk]
                elif mode == 1:
                    val = art[kk]
                elif mode == 2:
                    val = pen[kk] / max(1, hops_est[kk])
                else:
                    val = art[kk] / max(1, hops_est[kk])
                val *= 0.65 + 0.70 * rng.random()
                scored.append((val, kk))
            scored.sort(key=lambda z: -z[0])
            ord_use = [kk for _v, kk in scored]

            press_mult = (0.03, 0.045, 0.06, 0.08, 0.10)[rng.randrange(5)]
            kind = rng.randrange(3)
            g2, r2, _rem2, _comp = greedy_pool(ord_use, basew_use, maxA_global * press_mult, hop_eps_global, kind, cutoff)
            old_best = best_gain
            consider_valid(g2, r2)
            return best_gain > old_best + GAIN_TOL

        # Local path-pool MIP.
        def run_local_path_mip(end_time):
            nonlocal best_gain, best_paths, best_hops
            if not _HAS_HIGHS or len_active <= 0:
                return False
            if end_time <= monotonic() + 0.12:
                return False

            improved_any = False
            tried_focus = set()
            call_idx = 0
            max_calls = 6
            press_local = maxA_global * 0.05

            while monotonic() < end_time - 0.12 and call_idx < max_calls:
                call_idx += 1
                load_all = [0.0] * m
                users_all = [None] * m
                for kk in active:
                    p = best_paths[kk]
                    if p is not None:
                        q = dem[kk]
                        for e in p:
                            load_all[e] += q
                            st = users_all[e]
                            if st is None:
                                users_all[e] = [kk]
                            else:
                                st.append(kk)

                focus_all = []
                seen_f = set()
                for ord_list in (order_A, order_p, order_dual, order_ah):
                    for kk in ord_list:
                        if best_paths[kk] is None and kk not in seen_f:
                            seen_f.add(kk)
                            focus_all.append(kk)
                            if len(focus_all) >= 180:
                                break
                    if len(focus_all) >= 180:
                        break
                if not focus_all:
                    break

                focus_cap = 50 if len_active <= 2000 else 32
                focus = []
                for kk in focus_all:
                    if kk not in tried_focus:
                        focus.append(kk)
                        if len(focus) >= focus_cap:
                            break
                if not focus:
                    tried_focus.clear()
                    for kk in focus_all[:focus_cap]:
                        focus.append(kk)
                if not focus:
                    break
                tried_focus.update(focus)

                w_focus = [INF_NUM] * m
                for e in routable_arcs:
                    util = load_all[e] * inv_cap[e]
                    if util > 1.0:
                        util = 1.0
                    elif util < 0.0:
                        util = 0.0
                    w_focus[e] = search_cost[e] + lam_guide[e] + press_local * util * util + hop_base

                S_acc = set()
                S_rej = set(focus)
                pre_paths = {}
                sorted_users_cache = {}
                S_ACC_MAX = 160

                gen_end = min(end_time - 0.08, monotonic() + min(0.65, max(0.10, 0.28 * (end_time - monotonic()))))
                for kk in focus:
                    if monotonic() >= gen_end:
                        break
                    q = dem[kk]
                    p = find_weighted_path(orig_idx[kk], dest_idx[kk], q, w_focus, gen_end, caps)
                    if p is None or len(p) == 0:
                        continue
                    tp = tuple(p)
                    pre_paths[kk] = tp

                    for e in p:
                        deficit = load_all[e] + q - caps[e]
                        if deficit <= CAP_TOL:
                            continue
                        st = users_all[e]
                        if not st:
                            continue
                        arr = sorted_users_cache.get(e)
                        if arr is None:
                            arr = sorted(st, key=lambda b: (art[b], dem[b]))
                            sorted_users_cache[e] = arr
                        freed = 0.0
                        for b in arr:
                            if freed + CAP_TOL >= deficit:
                                break
                            if b in S_acc:
                                freed += dem[b]
                            elif len(S_acc) < S_ACC_MAX:
                                S_acc.add(b)
                                freed += dem[b]
                            else:
                                break

                S = set(S_acc)
                S.update(S_rej)
                if not S:
                    break

                outside = load_all[:]
                for kk in S_acc:
                    p = best_paths[kk]
                    if p is not None:
                        q = dem[kk]
                        for e in p:
                            outside[e] -= q
                avail = [0.0] * m
                for e in range(m):
                    a = caps[e] - outside[e]
                    if a < 0.0:
                        a = 0.0
                    avail[e] = a

                w_avail = [INF_NUM] * m
                for e in routable_arcs:
                    util = outside[e] * inv_cap[e]
                    if util < 0.0:
                        util = 0.0
                    elif util > 1.0:
                        util = 1.0
                    w_avail[e] = search_cost[e] + 0.8 * lam_guide[e] + press_local * util * util + hop_base

                cand_by_k = {}
                max_cands_k = 11

                def add_candidate(kk, pp, lst, seenp):
                    if pp is None or len(pp) == 0:
                        return
                    tp = pp if isinstance(pp, tuple) else tuple(pp)
                    if tp in seenp or len(tp) > 400:
                        return
                    need = dem[kk]
                    for e in tp:
                        if avail[e] + CAP_TOL < need:
                            return
                    if gain_for_path(kk, tp) <= GAIN_TOL:
                        return
                    seenp.add(tp)
                    lst.append(tp)

                for kk in S:
                    lst = []
                    seenp = set()
                    cand_by_k[kk] = lst
                    if best_paths[kk] is not None:
                        add_candidate(kk, best_paths[kk], lst, seenp)
                    pp = pre_paths.get(kk)
                    if pp is not None:
                        add_candidate(kk, pp, lst, seenp)
                    clst = path_pool[kk]
                    if clst:
                        for cp in clst:
                            add_candidate(kk, cp, lst, seenp)
                            if len(lst) >= max_cands_k:
                                break

                gen2_end = min(end_time - 0.08, monotonic() + min(0.45, max(0.08, 0.20 * (end_time - monotonic()))))
                for kk in S:
                    if monotonic() >= gen2_end:
                        break
                    lst = cand_by_k.get(kk)
                    if lst is None or len(lst) >= 9:
                        continue
                    p = find_weighted_path(orig_idx[kk], dest_idx[kk], dem[kk], w_avail, gen2_end, avail)
                    if p is not None:
                        add_candidate(kk, p, lst, set(lst))

                for kk in list(cand_by_k.keys()):
                    lst = cand_by_k[kk]
                    if len(lst) > max_cands_k:
                        del lst[max_cands_k:]
                    if not lst:
                        del cand_by_k[kk]

                if not cand_by_k:
                    break

                items = list(cand_by_k.keys())
                nit = len(items)
                item_row = {kk: i for i, kk in enumerate(items)}

                used_flag = bytearray(m)
                used_arcs = []
                for kk in items:
                    for pp in cand_by_k[kk]:
                        for e in pp:
                            if not used_flag[e]:
                                used_flag[e] = 1
                                used_arcs.append(e)
                if not used_arcs:
                    break

                narc = len(used_arcs)
                arc_row = [-1] * m
                for i, e in enumerate(used_arcs):
                    arc_row[e] = nit + i

                nrow = nit + narc
                row_lb = [-INF_NUM] * nrow
                row_ub = [1.0] * nit + [max(0.0, avail[e]) for e in used_arcs]

                col_cost = []
                col_lb = []
                col_ub = []
                starts = [0]
                indices = []
                values = []
                col_meta = []

                for kk in items:
                    q = dem[kk]
                    ir = item_row[kk]
                    for pp in cand_by_k[kk]:
                        g = gain_for_path(kk, pp)
                        if g <= GAIN_TOL:
                            continue
                        entries = [(ir, 1.0)]
                        for e in pp:
                            entries.append((arc_row[e], q))
                        entries.sort(key=lambda z: z[0])
                        col_cost.append(-g)
                        col_lb.append(0.0)
                        col_ub.append(1.0)
                        col_meta.append((kk, pp, g))
                        for rr, vv in entries:
                            indices.append(rr)
                            values.append(vv)
                        starts.append(len(indices))

                ncol = len(col_cost)
                if ncol <= 0:
                    break
                time_left = end_time - monotonic() - 0.03
                if time_left <= 0.08:
                    break

                tl = min(time_left, 1.25)
                res = _run_highs(
                    ncol,
                    nrow,
                    col_cost,
                    col_lb,
                    col_ub,
                    row_lb,
                    row_ub,
                    starts,
                    indices,
                    values,
                    [1] * ncol,
                    tl,
                    mip_rel_gap=1e-7,
                    mip_abs_gap=(0.35 if integer_objective else 1e-4),
                )
                if res is None:
                    break

                cv = res["col_value"]
                chosen = {}
                for j, val in enumerate(cv):
                    if val > 0.5:
                        kk, pp, gg = col_meta[j]
                        old = chosen.get(kk)
                        if old is None or gg > old[1]:
                            chosen[kk] = (pp, gg)

                cand_full = list(best_paths)
                for kk in items:
                    ch = chosen.get(kk)
                    cand_full[kk] = ch[0] if ch is not None else None

                valid_routes, vgain = evaluate_routes(cand_full)
                if vgain > best_gain + 1e-7:
                    best_gain = vgain
                    best_paths = valid_routes
                    best_hops = 0
                    for kk in active:
                        if best_paths[kk] is not None:
                            best_hops += len(best_paths[kk])
                    improved_any = True

            return improved_any

        # --------------------------------------------------------------
        # ALNS / VND main loop with scheduled local MIP.
        # --------------------------------------------------------------
        destroy_max = max(2, min(30, int(math.sqrt(max(1, len_active)))))
        if len_active <= 500:
            eject_depth = 8
            eject_cands = 18
            reroute_items = 90
        elif len_active <= 5000:
            eject_depth = 6
            eject_cands = 12
            reroute_items = 42
        else:
            eject_depth = 5
            eject_cands = 8
            reroute_items = 22

        if len_active <= 250:
            pool_limit = len_active
        elif len_active <= 1000:
            pool_limit = 165
        elif len_active <= 5000:
            pool_limit = 125
        else:
            pool_limit = 85

        pool_insert = min(pool_limit, 110 if len_active > 500 else len_active)
        destroy_weights = [1.0] * 5
        repair_weights = [1.0] * 6

        search_start = monotonic()
        search_span = max(0.01, deadline - search_start)
        avg_gain = total_active_p / max(1, len_active)
        temp0 = max(1.0, 0.30 * abs(avg_gain))

        remaining_alns = max(0.0, deadline - search_start)
        local_plan = _HAS_HIGHS and len_active >= 40 and len(acc_set) < len_active and remaining_alns > 1.2

        if local_plan:
            local_reserve = min(3.6, max(0.55, 0.20 * remaining_alns))
            final_reserve = min(1.3, max(0.25, 0.08 * remaining_alns))
            phase1_end = deadline - local_reserve - final_reserve
            if phase1_end <= search_start + 0.20:
                local_plan = False
                phase1_end = deadline
                local_reserve = 0.0
                final_reserve = 0.0
        else:
            phase1_end = deadline
            local_reserve = 0.0
            final_reserve = 0.0

        phase_target = phase1_end
        local_done = False
        iter_no = 0
        stall = 0
        last_improve_time = monotonic()
        ejection_counter = 0
        stalled_phase = False

        initial_cut = min(phase_target, monotonic() + min(0.55, max(0.05, 0.05 * remaining_alns)))
        if monotonic() < initial_cut:
            repair_state(0, [], pool_insert, initial_cut)
            snapshot_best()
            check_proven()

        if (not proven) and monotonic() < initial_cut:
            before_best = best_gain
            run_ejection_pass(eject_cands, eject_depth, initial_cut, ejection_counter)
            ejection_counter += 1
            snapshot_best()
            if best_gain > before_best + GAIN_TOL:
                last_improve_time = monotonic()

        while (not proven) and monotonic() < deadline - 0.02:
            stalled_phase = False

            while (not proven) and monotonic() < phase_target - 0.01:
                iter_no += 1

                if iter_no % 60 == 0:
                    mults = (0.04, 0.06, 0.08, 0.05, 0.10)
                    press_current = maxA_global * mults[(iter_no // 60) % 5]

                n_acc = len(acc_set)
                if n_acc > 0:
                    upper = destroy_max * (2 if stall > 25 else 1)
                    upper = max(1, min(n_acc, upper))
                    rcount = rng.randint(1, upper)
                    d_op = choose_weighted(destroy_weights)
                    removed = destroy_select(d_op, rcount)
                else:
                    rcount = 0
                    d_op = 0
                    removed = []

                saved = {}
                old_G = G
                for kk in removed:
                    saved[kk] = cur_paths[kk]
                    apply_remove(kk)

                rep_op = choose_weighted(repair_weights)
                inserted = repair_state(rep_op, removed, pool_limit, phase_target)

                delta = G - old_G
                accept = False
                if delta >= -GAIN_TOL:
                    accept = True
                else:
                    elapsed = monotonic() - search_start
                    prog = max(0.0, min(1.0, elapsed / search_span))
                    temp = temp0 * (1.0 - prog) * (1.0 - prog) + 1e-9
                    if temp > 1e-12:
                        ratio = delta / temp
                        if ratio > -50.0 and rng.random() < math.exp(ratio):
                            accept = True

                before_best = best_gain

                if accept:
                    snapshot_best()
                else:
                    for kk in reversed(inserted):
                        if cur_paths[kk] is not None:
                            apply_remove(kk)
                    for kk, pth in saved.items():
                        if pth is not None:
                            apply_add(kk, pth)

                improved_best = best_gain > before_best + GAIN_TOL

                if accept:
                    if improved_best:
                        reward = 4.0
                    elif delta > GAIN_TOL:
                        reward = 2.0
                    else:
                        reward = 0.5
                else:
                    reward = 0.0

                if rcount > 0 and removed:
                    destroy_weights[d_op] = max(0.25, 0.90 * destroy_weights[d_op] + 0.10 * (1.0 + reward))
                repair_weights[rep_op] = max(0.25, 0.90 * repair_weights[rep_op] + 0.10 * (1.0 + reward))

                if improved_best:
                    stall = 0
                    last_improve_time = monotonic()
                else:
                    stall += 1

                if check_proven():
                    break

                if accept and best_gain > 0.0 and G < best_gain - max(2.0, 0.08 * abs(float(best_gain))):
                    rebuild_state(best_paths)
                elif stall > 0 and stall % 200 == 0:
                    rebuild_state(best_paths)

                if len_active <= 300:
                    ej_freq = 5
                elif len_active <= 3000:
                    ej_freq = 9
                else:
                    ej_freq = 14

                if len_active <= 300:
                    rr_freq = 12
                elif len_active <= 3000:
                    rr_freq = 22
                else:
                    rr_freq = 32

                if (iter_no % ej_freq == 0 or (stall > 15 and stall % 8 == 0)) and monotonic() < phase_target:
                    before_best = best_gain
                    run_ejection_pass(eject_cands, eject_depth, phase_target, ejection_counter)
                    ejection_counter += 1
                    if snapshot_best():
                        stall = 0
                        last_improve_time = monotonic()
                    elif best_gain > before_best + GAIN_TOL:
                        stall = 0
                        last_improve_time = monotonic()

                if iter_no % rr_freq == 0 and monotonic() < phase_target:
                    before_best = best_gain
                    run_reroute_pass(reroute_items, phase_target)
                    if monotonic() < phase_target:
                        rep_mode = choose_weighted(repair_weights)
                        repair_state(rep_mode, [], pool_insert, phase_target)
                    snapshot_best()
                    if best_gain > before_best + GAIN_TOL:
                        stall = 0
                        last_improve_time = monotonic()

                restart_freq = 26 if len_active <= 500 else (45 if len_active <= 5000 else 90)
                if (iter_no % restart_freq == 0 or stall == 120) and monotonic() < phase_target - 0.08:
                    if run_random_restart(phase_target):
                        rebuild_state(best_paths)
                        stall = 0
                        last_improve_time = monotonic()
                        snapshot_best()

                if check_proven():
                    break

                now_t = monotonic()
                prog = max(0.0, min(1.0, (now_t - search_start) / search_span))

                if len_active <= 120:
                    if stall > 320 and (now_t - t_start) > 0.10:
                        stalled_phase = True
                else:
                    if prog > 0.72 and stall > 320 and (now_t - last_improve_time) > 0.22 * search_span:
                        stalled_phase = True
                    elif stall > 4500 and prog > 0.50:
                        stalled_phase = True

                if stalled_phase:
                    break

            if proven:
                break

            if not local_done and local_plan:
                local_end = min(deadline - final_reserve, monotonic() + local_reserve)
                improved_local = run_local_path_mip(local_end)
                local_done = True
                rebuild_state(best_paths)
                if improved_local:
                    last_improve_time = monotonic()
                    stall = 0
                    stalled_phase = False
                    phase_target = deadline
                    continue
                if not stalled_phase:
                    phase_target = deadline
                    continue
                break

            if not local_done and not local_plan:
                local_done = True
                if stalled_phase:
                    break
                continue

            break

    # ------------------------------------------------------------------
    # Final validation, exact objective recomputation, output.
    # ------------------------------------------------------------------
    final_paths, _ = evaluate_routes(best_paths)

    total_entries = 0
    for p in final_paths:
        if p is not None:
            total_entries += len(p)

    target_bytes = 10500000
    est_bytes = K * 85 + total_entries * 75
    if est_bytes > target_bytes and total_entries > 0:
        acc_info = []
        for k in active:
            p = final_paths[k]
            if p is not None:
                gv = gain_for_path(k, p)
                ratio = float(gv) / max(1.0, float(len(p) + 1))
                acc_info.append((ratio, k, len(p)))
        acc_info.sort()
        idx_drop = 0
        while est_bytes > target_bytes and idx_drop < len(acc_info):
            _, kd, ld = acc_info[idx_drop]
            idx_drop += 1
            if final_paths[kd] is not None:
                final_paths[kd] = None
                total_entries -= ld
                est_bytes = K * 85 + total_entries * 75

    objective = 0.0
    for k in range(K):
        p = final_paths[k]
        if p is None:
            objective += float(art[k]) * float(dem[k])
        else:
            dv = float(dem[k])
            for e in p:
                objective += float(costs[e]) * dv

    if not math.isfinite(objective):
        objective = 0.0

    out_commodities = []
    for k in range(K):
        p = final_paths[k]
        if p is None:
            out_commodities.append(
                {
                    "commodity_id": int(cids[k]),
                    "rejected": True,
                    "path_arcs": [],
                }
            )
        else:
            arr = []
            for e in p:
                arr.append(
                    {
                        "from": int(from_out[e]),
                        "to": int(to_out[e]),
                        "arc_id": int(arc_ids[e]),
                    }
                )
            out_commodities.append(
                {
                    "commodity_id": int(cids[k]),
                    "rejected": False,
                    "path_arcs": arr,
                }
            )

    return {
        "objective_value": float(objective),
        "commodities": out_commodities,
    }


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
