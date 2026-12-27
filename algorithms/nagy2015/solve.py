import heapq
import random
import time

import highspy


def solve(instance, time_limit_s):
    t0 = time.monotonic()
    tl = float(time_limit_s)

    raw_budget = max(0.8, min(tl - 1.5, tl * 0.88))
    raw_budget = min(raw_budget, max(0.05, tl - 0.05))
    deadline = t0 + raw_budget

    INF = getattr(highspy, "kHighsInf", 1e30)

    n = int(instance.get("num_customers", 0))
    C = int(instance.get("vehicle_capacity", 0))
    N2 = 2 * n

    customers = instance.get("customers", [])
    by_id = {}
    for idx, c in enumerate(customers, 1):
        cid = int(c.get("id", idx))
        by_id[cid] = c

    deliv_orig = [0] * (n + 1)
    pick_orig = [0] * (n + 1)
    cust_x = [0.0] * (n + 1)
    cust_y = [0.0] * (n + 1)

    for i in range(1, n + 1):
        c = by_id.get(i, {})
        deliv_orig[i] = int(c.get("delivery_demand", 0))
        pick_orig[i] = int(c.get("pickup_demand", 0))
        cust_x[i] = float(c.get("x", 0.0))
        cust_y[i] = float(c.get("y", 0.0))

    depot = instance.get("depot", {})
    depot_x = float(depot.get("x", 0.0))
    depot_y = float(depot.get("y", 0.0))

    distance_matrix = instance.get("distance_matrix", [[0]])

    orig = [0] * (N2 + 1)
    for i in range(1, n + 1):
        orig[i] = i
        orig[n + i] = i

    D = [[0] * (N2 + 1) for _ in range(N2 + 1)]
    for u in range(N2 + 1):
        ou = orig[u]
        src = distance_matrix[ou]
        row = D[u]
        for v in range(N2 + 1):
            row[v] = src[orig[v]]

    donly = [0] * (N2 + 1)
    ponly = [0] * (N2 + 1)
    for i in range(1, n + 1):
        donly[i] = deliv_orig[i]
        ponly[n + i] = pick_orig[i]

    cx = [0.0] * (N2 + 1)
    cy = [0.0] * (N2 + 1)
    cx[0] = depot_x
    cy[0] = depot_y
    for i in range(1, n + 1):
        cx[i] = cust_x[i]
        cy[i] = cust_y[i]
        cx[n + i] = cust_x[i]
        cy[n + i] = cust_y[i]

    rng = random.Random(1234567 + 1009 * n)

    def is_forbidden_arc(a, b):
        return a > n and 1 <= b <= n and (a - n) == b

    def route_feasible(seq):
        if not seq:
            return False
        total_d = 0
        for v in seq:
            if v <= n:
                total_d += donly[v]
        if total_d > C:
            return False

        load = total_d
        prev = 0
        for v in seq:
            if prev > n and v <= n and (prev - n) == v:
                return False
            if v <= n:
                load -= donly[v]
            else:
                load += ponly[v]
            if load > C or load < 0:
                return False
            prev = v
        return True

    def oriented_feasible(seq):
        if not seq:
            return []
        if route_feasible(seq):
            return list(seq)
        rev = list(reversed(seq))
        if route_feasible(rev):
            return rev
        return None

    def seq_cost(seq):
        if not seq:
            return 0
        c = D[0][seq[0]]
        prev = seq[0]
        for v in seq[1:]:
            c += D[prev][v]
            prev = v
        c += D[prev][0]
        return c

    def solution_cost(routes):
        total = 0
        for r in routes:
            total += seq_cost(r)
        return total

    def validate_routes(routes):
        if not routes:
            return False
        seen = bytearray(N2 + 1)
        cnt = 0
        for r in routes:
            if not r:
                return False
            if not route_feasible(r):
                return False
            for v in r:
                if v < 1 or v > N2 or seen[v]:
                    return False
                seen[v] = 1
                cnt += 1
        return cnt == N2

    def build_fallback():
        routes = []
        for i in range(1, n + 1):
            pair = [i, n + i]
            if route_feasible(pair):
                routes.append(pair)
            else:
                if route_feasible([i]):
                    routes.append([i])
                if route_feasible([n + i]):
                    routes.append([n + i])
        return routes

    def build_output(routes):
        if not validate_routes(routes):
            fb = build_fallback()
            if validate_routes(fb):
                routes = fb
            else:
                singles = []
                for v in range(1, N2 + 1):
                    if route_feasible([v]):
                        singles.append([v])
                if validate_routes(singles):
                    routes = singles
                else:
                    routes = fb

        routes_out = []
        routes_detailed = []

        for seq in routes:
            full = [0] + [int(v) for v in seq] + [0]
            routes_out.append(full)
            det = []
            for node in full:
                if node == 0:
                    role = "depot"
                    cid = 0
                    qd = 0
                    qp = 0
                elif node <= n:
                    role = "linehaul"
                    cid = node
                    qd = deliv_orig[cid]
                    qp = 0
                else:
                    role = "backhaul"
                    cid = node - n
                    qd = 0
                    qp = pick_orig[cid]

                det.append(
                    {
                        "node_id": int(node),
                        "node": int(node),
                        "role": role,
                        "customer_id": int(cid),
                        "customer": int(cid),
                        "delivery": int(qd),
                        "pickup": int(qp),
                        "delivery_demand": int(qd),
                        "pickup_demand": int(qp),
                        "quantity": int(qd + qp),
                    }
                )
            routes_detailed.append(det)

        obj = 0
        for seq in routes:
            obj += seq_cost(seq)

        return {
            "objective_value": float(obj),
            "routes": routes_out,
            "routes_detailed": routes_detailed,
        }

    if N2 == 0:
        return {
            "objective_value": 0.0,
            "routes": [],
            "routes_detailed": [{"node_id": 0, "role": "depot", "customer_id": 0, "delivery": 0, "pickup": 0}],
        }

    def mask_of(seq):
        m = 0
        for v in seq:
            m |= 1 << (v - 1)
        return m

    POOL_MAX = 7000 if N2 <= 300 else (6000 if N2 <= 500 else 4000)

    pool = {}
    singleton_masks = set()
    best_routes = None
    best_cost = 0.0
    current = None
    current_cost = 0.0

    def prune_pool():
        if len(pool) <= POOL_MAX:
            return

        protected = set(singleton_masks)
        if best_routes is not None:
            for r in best_routes:
                protected.add(mask_of(r))

        items = []
        for msk, (cost, seq) in pool.items():
            if msk in protected:
                continue
            base = 0
            for v in seq:
                base += 2 * D[0][v]
            benefit = base - cost
            score = benefit / (len(seq) ** 0.5 if seq else 1.0)
            items.append((score, benefit, msk, cost, seq))
        items.sort(key=lambda z: (z[0], z[1]), reverse=True)

        keep = {}
        for msk in protected:
            val = pool.get(msk)
            if val is not None:
                keep[msk] = val

        target = int(POOL_MAX * 0.85)
        for it in items:
            if len(keep) >= target:
                break
            keep[it[2]] = (it[3], it[4])

        pool.clear()
        pool.update(keep)

    def add_route(seq, force=False):
        if not seq:
            return
        msk = mask_of(seq)
        c = seq_cost(seq)
        old = pool.get(msk)
        if old is not None and old[0] <= c + 1e-9:
            return
        if old is None and not force and len(pool) >= POOL_MAX:
            return
        pool[msk] = (c, tuple(seq))
        if len(pool) > (POOL_MAX * 3) // 2:
            prune_pool()

    def add_solution_routes(routes, force=False):
        for r in routes:
            add_route(r, force=force)

    fallback_routes = build_fallback()
    best_routes = [r[:] for r in fallback_routes]
    best_cost = solution_cost(best_routes)

    for v in range(1, N2 + 1):
        if route_feasible([v]):
            msk = 1 << (v - 1)
            singleton_masks.add(msk)
            add_route([v], force=True)

    add_solution_routes(best_routes, force=True)

    if time.monotonic() >= deadline - 0.05:
        return build_output(best_routes)

    KMAX = min(40, max(4, N2 - 1))
    neighbors = [[] for _ in range(N2 + 1)]
    if N2 <= 600:
        for v in range(1, N2 + 1):
            lst = [w for w in range(1, N2 + 1) if w != v]
            lst.sort(key=lambda w, vv=v: D[vv][w])
            neighbors[v] = lst[:KMAX]
    else:
        for v in range(1, N2 + 1):
            neighbors[v] = heapq.nsmallest(KMAX, (w for w in range(1, N2 + 1) if w != v), key=lambda w, vv=v: D[vv][w])

    def savings_solution(order):
        active = {}
        endpoint_rid = [-1] * (N2 + 1)
        for v in range(1, N2 + 1):
            active[v] = [v]
            endpoint_rid[v] = v
        next_id = N2 + 1

        for _, u, v in order:
            ru = endpoint_rid[u]
            rv = endpoint_rid[v]
            if ru < 0 or rv < 0 or ru == rv:
                continue
            su = active.get(ru)
            sv = active.get(rv)
            if su is None or sv is None:
                continue

            if su[-1] == u:
                ao = su
            elif su[0] == u:
                ao = list(reversed(su))
            else:
                continue

            if sv[0] == v:
                bo = sv
            elif sv[-1] == v:
                bo = list(reversed(sv))
            else:
                continue

            cand = list(ao) + list(bo)
            if route_feasible(cand):
                newseq = cand
            else:
                rev = list(reversed(cand))
                if route_feasible(rev):
                    newseq = rev
                else:
                    continue

            old_ends = set((su[0], su[-1], sv[0], sv[-1]))
            for e in old_ends:
                if endpoint_rid[e] == ru or endpoint_rid[e] == rv:
                    endpoint_rid[e] = -1

            del active[ru]
            del active[rv]

            rid = next_id
            next_id += 1
            active[rid] = newseq
            endpoint_rid[newseq[0]] = rid
            endpoint_rid[newseq[-1]] = rid

        return list(active.values())

    if time.monotonic() < deadline - 0.2:
        base_pairs = []
        if N2 <= 520:
            for u in range(1, N2 + 1):
                d0u = D[0][u]
                du = D[u]
                for v in range(u + 1, N2 + 1):
                    base = d0u + D[0][v]
                    duv = du[v]
                    if base - duv > 0:
                        base_pairs.append((u, v, base, duv))
        else:
            seen_pairs = set()
            for u in range(1, N2 + 1):
                d0u = D[0][u]
                for w in neighbors[u][:40]:
                    a, b = (u, w) if u < w else (w, u)
                    key = (a, b)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    base = D[0][a] + D[0][b]
                    dab = D[a][b]
                    if base - dab > 0:
                        base_pairs.append((a, b, base, dab))

        lambdas = [0.7, 1.0, 1.4] if N2 <= 520 else [1.0]
        for lam in lambdas:
            if time.monotonic() >= deadline - 0.1:
                break
            order = [(base - lam * duv, u, v) for (u, v, base, duv) in base_pairs]
            order.sort(reverse=True)
            sol = savings_solution(order)
            if sol and validate_routes(sol):
                add_solution_routes(sol)
                c = solution_cost(sol)
                if c < best_cost - 1e-9:
                    best_routes = [r[:] for r in sol]
                    best_cost = c
                    add_solution_routes(best_routes, force=True)
        del base_pairs

    def build_nr(routes):
        nr = [-1] * (N2 + 1)
        for rid, seq in enumerate(routes):
            for v in seq:
                nr[v] = rid
        return nr

    def try_intra(routes, end_time):
        for ri, S in enumerate(routes):
            if time.monotonic() >= end_time:
                return None
            L = len(S)
            if L < 2:
                continue
            old_cost = seq_cost(S)

            for p in range(L):
                v = S[p]
                rem = S[:p] + S[p + 1 :]
                for q in range(L):
                    if q == p:
                        continue
                    cand = rem[:q] + [v] + rem[q:]
                    if seq_cost(cand) < old_cost - 1e-9:
                        ori = oriented_feasible(cand)
                        if ori is not None:
                            out = routes[:]
                            out[ri] = ori
                            return out
                if time.monotonic() >= end_time:
                    return None

            for p in range(L - 1):
                for q in range(p + 1, L):
                    if time.monotonic() >= end_time:
                        return None
                    cand = S[:]
                    cand[p], cand[q] = cand[q], cand[p]
                    if seq_cost(cand) < old_cost - 1e-9:
                        ori = oriented_feasible(cand)
                        if ori is not None:
                            out = routes[:]
                            out[ri] = ori
                            return out

            for left in range(L - 1):
                for r in range(left + 1, L):
                    if time.monotonic() >= end_time:
                        return None
                    prev = S[left - 1] if left > 0 else 0
                    nxt = S[r + 1] if r + 1 < L else 0
                    delta = D[prev][S[r]] + D[S[left]][nxt] - D[prev][S[left]] - D[S[r]][nxt]
                    if delta < -1e-9:
                        cand = S[:left] + list(reversed(S[left : r + 1])) + S[r + 1 :]
                        ori = oriented_feasible(cand)
                        if ori is not None:
                            out = routes[:]
                            out[ri] = ori
                            return out
        return None

    def try_relocate(routes, end_time):
        nr = build_nr(routes)
        M = len(routes)
        K = 18

        for ri, S in enumerate(routes):
            if time.monotonic() >= end_time:
                return None
            for p, v in enumerate(S):
                if time.monotonic() >= end_time:
                    return None

                prev = S[p - 1] if p > 0 else 0
                nxt = S[p + 1] if p + 1 < len(S) else 0
                rem_delta = D[prev][nxt] - D[prev][v] - D[v][nxt]

                if len(S) == 1:
                    src_ori = None
                else:
                    src_new = S[:p] + S[p + 1 :]
                    src_ori = oriented_feasible(src_new)
                    if src_ori is None:
                        continue

                cand_ids = []
                seen_ids = set()
                for w in neighbors[v]:
                    rid = nr[w]
                    if rid >= 0 and rid != ri and rid not in seen_ids:
                        seen_ids.add(rid)
                        cand_ids.append(rid)
                        if len(cand_ids) >= K:
                            break

                if M <= 12:
                    for rid in range(M):
                        if rid != ri and rid not in seen_ids:
                            seen_ids.add(rid)
                            cand_ids.append(rid)
                elif not cand_ids and M > 1:
                    for rid in range(M):
                        if rid != ri:
                            cand_ids.append(rid)
                            if len(cand_ids) >= 5:
                                break

                for rid in cand_ids:
                    T = routes[rid]
                    Lt = len(T)
                    for q in range(Lt + 1):
                        a = T[q - 1] if q > 0 else 0
                        b = T[q] if q < Lt else 0
                        ins_delta = D[a][v] + D[v][b] - D[a][b]
                        if rem_delta + ins_delta < -1e-9:
                            cand_t = T[:q] + [v] + T[q:]
                            t_ori = oriented_feasible(cand_t)
                            if t_ori is not None:
                                out = []
                                for k, R in enumerate(routes):
                                    if k == ri:
                                        if src_ori is not None:
                                            out.append(src_ori)
                                    elif k == rid:
                                        out.append(t_ori)
                                    else:
                                        out.append(R)
                                return out

                if len(S) > 1 and rem_delta + 2 * D[0][v] < -1e-9:
                    out = []
                    for k, R in enumerate(routes):
                        if k == ri:
                            if src_ori is not None:
                                out.append(src_ori)
                        else:
                            out.append(R)
                    out.append([v])
                    return out
        return None

    def try_swap(routes, end_time):
        nr = build_nr(routes)
        K = 16

        for ri, S in enumerate(routes):
            if time.monotonic() >= end_time:
                return None
            for p, v in enumerate(S):
                if time.monotonic() >= end_time:
                    return None

                for w in neighbors[v][:K]:
                    rj = nr[w]
                    if rj < 0 or rj == ri:
                        continue
                    T = routes[rj]
                    try:
                        q = T.index(w)
                    except ValueError:
                        continue

                    prev_a = S[p - 1] if p > 0 else 0
                    next_a = S[p + 1] if p + 1 < len(S) else 0
                    prev_b = T[q - 1] if q > 0 else 0
                    next_b = T[q + 1] if q + 1 < len(T) else 0

                    old_val = D[prev_a][v] + D[v][next_a] + D[prev_b][w] + D[w][next_b]
                    new_val = D[prev_a][w] + D[w][next_a] + D[prev_b][v] + D[v][next_b]
                    if new_val >= old_val - 1e-9:
                        continue

                    A2 = S[:]
                    A2[p] = w
                    B2 = T[:]
                    B2[q] = v

                    fa = oriented_feasible(A2)
                    if fa is None:
                        continue
                    fb = oriented_feasible(B2)
                    if fb is None:
                        continue

                    out = []
                    for k, R in enumerate(routes):
                        if k == ri:
                            out.append(fa)
                        elif k == rj:
                            out.append(fb)
                        else:
                            out.append(R)
                    return out
        return None

    def try_2optstar(routes, end_time):
        M = len(routes)
        if M < 2:
            return None
        nr = build_nr(routes)

        pairs = set()
        if M <= 25:
            for i in range(M):
                for j in range(i + 1, M):
                    pairs.add((i, j))
        else:
            for i, S in enumerate(routes):
                near = set()
                for v in S:
                    for w in neighbors[v][:10]:
                        j = nr[w]
                        if j >= 0 and j != i:
                            near.add(j)
                            if len(near) >= 12:
                                break
                    if len(near) >= 12:
                        break
                for j in near:
                    a, b = (i, j) if i < j else (j, i)
                    pairs.add((a, b))

        for ri, rj in sorted(pairs):
            if time.monotonic() >= end_time:
                return None
            A = routes[ri]
            B = routes[rj]
            la = len(A)
            lb = len(B)

            for i in range(la + 1):
                prev_a = A[i - 1] if i > 0 else 0
                next_a = A[i] if i < la else 0

                for j in range(lb + 1):
                    prev_b = B[j - 1] if j > 0 else 0
                    next_b = B[j] if j < lb else 0

                    delta = D[prev_a][next_b] + D[prev_b][next_a] - D[prev_a][next_a] - D[prev_b][next_b]
                    if delta >= -1e-9:
                        continue

                    nA = A[:i] + B[j:]
                    nB = B[:j] + A[i:]

                    if nA:
                        oa = oriented_feasible(nA)
                        if oa is None:
                            continue
                    else:
                        oa = []

                    if nB:
                        ob = oriented_feasible(nB)
                        if ob is None:
                            continue
                    else:
                        ob = []

                    if not oa and not ob:
                        continue

                    out = []
                    for k, R in enumerate(routes):
                        if k == ri or k == rj:
                            continue
                        out.append(R)
                    if oa:
                        out.append(oa)
                    if ob:
                        out.append(ob)
                    return out

        return None

    def vnd(routes, time_limit, include_star=True):
        if time_limit <= 0:
            return routes
        end_time = min(deadline, time.monotonic() + time_limit)
        cur = routes

        while time.monotonic() < end_time:
            res = try_relocate(cur, end_time)
            if res is not None:
                cur = res
                continue

            res = try_swap(cur, end_time)
            if res is not None:
                cur = res
                continue

            res = try_intra(cur, end_time)
            if res is not None:
                cur = res
                continue

            if include_star:
                res = try_2optstar(cur, end_time)
                if res is not None:
                    cur = res
                    continue

            break

        return cur

    def ruin_solution(routes, iteration):
        all_nodes = []
        for r in routes:
            all_nodes.extend(r)
        total = len(all_nodes)
        if total == 0:
            return [], []

        min_q = max(3, int(total * 0.04))
        max_q = min(36, max(6, int(total * 0.22)))
        if max_q < min_q:
            max_q = min_q
        q = rng.randint(min_q, max_q)
        q = min(q, total)

        op = rng.randrange(4)

        if op == 0:
            remove_set = set(rng.sample(all_nodes, q))
        elif op == 1:
            seed = rng.choice(all_nodes)
            remove_set = {seed}
            for w in neighbors[seed]:
                if len(remove_set) >= q:
                    break
                remove_set.add(w)
            while len(remove_set) < q:
                remove_set.add(rng.choice(all_nodes))
        elif op == 2:
            idxs = list(range(len(routes)))
            rng.shuffle(idxs)
            remove_set = set()
            for idx in idxs:
                remove_set.update(routes[idx])
                if len(remove_set) >= q:
                    break
            if len(remove_set) > 45:
                remove_set = set(rng.sample(list(remove_set), 45))
        else:
            gains = []
            for S in routes:
                L = len(S)
                for p, v in enumerate(S):
                    prev = S[p - 1] if p > 0 else 0
                    nxt = S[p + 1] if p + 1 < L else 0
                    gain = D[prev][v] + D[v][nxt] - D[prev][nxt]
                    gains.append((gain + rng.random() * 0.5, v))
            gains.sort(reverse=True)
            remove_set = set(v for _, v in gains[:q])

        base = []
        for S in routes:
            S2 = [v for v in S if v not in remove_set]
            base.append(S2)

        while True:
            found = False
            for S in base:
                for p in range(len(S) - 1):
                    if is_forbidden_arc(S[p], S[p + 1]):
                        bad = S[p + 1]
                        remove_set.add(bad)
                        S.pop(p + 1)
                        found = True
                        break
                if found:
                    break
            if not found:
                break

        base = [S for S in base if S]
        return base, list(remove_set)

    def recreate_solution(partial_routes, removed_nodes, iteration):
        routes = [r[:] for r in partial_routes if r]
        node_rid = [-1] * (N2 + 1)
        for rid, S in enumerate(routes):
            for v in S:
                node_rid[v] = rid

        rem = list(removed_nodes)
        mode = iteration % 3
        if mode == 0:
            rem.sort(key=lambda v: D[0][v], reverse=True)
        elif mode == 1:
            rng.shuffle(rem)
        else:
            rem.sort(key=lambda v: (donly[v] + ponly[v], D[0][v]), reverse=True)

        for v in rem:
            single_ok = route_feasible([v])
            if single_ok:
                best_delta = 2.0 * D[0][v]
            else:
                best_delta = float("inf")
            best_rid = -1
            best_seq = None

            cand_rids = []
            seen_rids = set()
            for w in neighbors[v]:
                rid = node_rid[w]
                if rid >= 0 and rid not in seen_rids:
                    seen_rids.add(rid)
                    cand_rids.append(rid)
                    if len(cand_rids) >= 14:
                        break

            if len(routes) <= 20:
                for rid in range(len(routes)):
                    if rid not in seen_rids:
                        seen_rids.add(rid)
                        cand_rids.append(rid)

            for rid in cand_rids:
                T = routes[rid]
                Lt = len(T)
                for q in range(Lt + 1):
                    a = T[q - 1] if q > 0 else 0
                    b = T[q] if q < Lt else 0
                    delta = D[a][v] + D[v][b] - D[a][b]
                    if delta < best_delta - 1e-9:
                        cand = T[:q] + [v] + T[q:]
                        ori = oriented_feasible(cand)
                        if ori is not None:
                            best_delta = delta
                            best_rid = rid
                            best_seq = ori

            if best_rid < 0:
                if not single_ok:
                    best_seq = [v]
                rid = len(routes)
                routes.append([v])
                node_rid[v] = rid
            else:
                routes[best_rid] = best_seq
                node_rid[v] = best_rid

        return [r for r in routes if r]

    def run_highs_model(col_cost, col_lb, col_ub, is_int, row_lb, row_ub, col_entries, tlim):
        num_col = len(col_cost)
        num_row = len(row_lb)
        if num_col == 0:
            return None, False

        starts = [0] * (num_col + 1)
        indices = []
        values = []

        for j in range(num_col):
            starts[j] = len(indices)
            for ridx, coeff in col_entries[j]:
                if coeff != 0:
                    indices.append(int(ridx))
                    values.append(float(coeff))
        starts[num_col] = len(indices)

        try:
            lp = highspy.HighsLp()
            lp.num_col_ = int(num_col)
            lp.num_row_ = int(num_row)
            lp.col_cost_ = [float(x) for x in col_cost]
            lp.col_lower_ = [float(x) for x in col_lb]
            lp.col_upper_ = [float(x) for x in col_ub]
            lp.row_lower_ = [float(x) for x in row_lb]
            lp.row_upper_ = [float(x) for x in row_ub]
            lp.integrality_ = [highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous for b in is_int]

            mat = highspy.HighsSparseMatrix()
            mat.num_col_ = int(num_col)
            mat.num_row_ = int(num_row)
            mat.start_ = starts
            mat.index_ = indices
            mat.value_ = values
            try:
                mat.format_ = highspy.MatrixFormat.kColwise
            except Exception:
                pass
            lp.a_matrix_ = mat
        except Exception:
            return None, False

        try:
            h = highspy.Highs()
        except Exception:
            return None, False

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
            h.setOptionValue("mip_rel_gap", 1e-6)
        except Exception:
            pass

        try:
            st = h.passModel(lp)
            if "error" in str(st).lower():
                return None, False
        except Exception:
            return None, False

        try:
            h.run()
        except Exception:
            return None, False

        status = None
        try:
            status = h.getModelStatus()
        except Exception:
            status = None

        is_opt = False
        try:
            is_opt = status == highspy.HighsModelStatus.kOptimal
        except Exception:
            is_opt = False
        if not is_opt and status is not None:
            sstr = str(status).lower()
            if "optimal" in sstr and "infeasible" not in sstr:
                is_opt = True

        try:
            sol = h.getSolution()
            col_value = list(sol.col_value)
        except Exception:
            col_value = []

        if len(col_value) < num_col:
            return None, is_opt

        return col_value, is_opt

    def solve_flow_mip(exp_nodes, tlim):
        m = len(exp_nodes)
        if m == 0:
            return [], True

        Nloc = m + 1
        expanded_local = [0] + list(exp_nodes)

        arcs = []
        arc_id = [[-1] * Nloc for _ in range(Nloc)]

        for u in range(Nloc):
            eu = expanded_local[u]
            for v in range(Nloc):
                if u == v:
                    continue
                ev = expanded_local[v]
                if u > 0 and v > 0 and is_forbidden_arc(eu, ev):
                    continue
                arc_id[u][v] = len(arcs)
                arcs.append((u, v, D[eu][ev]))

        A = len(arcs)
        col_cost = []
        col_lb = []
        col_ub = []
        col_int = []
        col_entries = []

        def add_col(cost, lb, ub, is_integer):
            idx = len(col_cost)
            col_cost.append(float(cost))
            col_lb.append(float(lb))
            col_ub.append(float(ub))
            col_int.append(bool(is_integer))
            col_entries.append([])
            return idx

        xcol = [0] * A
        for k, (_, _, cost) in enumerate(arcs):
            xcol[k] = add_col(cost, 0.0, 1.0, True)

        rcol = [-1] * A
        pcol = [-1] * A
        for k, (u, v, _) in enumerate(arcs):
            if v != 0:
                rcol[k] = add_col(0.0, 0.0, float(C), False)
            if u != 0:
                pcol[k] = add_col(0.0, 0.0, float(C), False)

        row_lb = []
        row_ub = []

        def add_row(entries, lb, ub):
            ridx = len(row_lb)
            row_lb.append(float(lb))
            row_ub.append(float(ub))
            for cidx, val in entries:
                if val != 0:
                    col_entries[cidx].append((ridx, float(val)))

        for local in range(1, Nloc):
            in_entries = []
            out_entries = []
            for u in range(Nloc):
                k = arc_id[u][local]
                if k >= 0:
                    in_entries.append((xcol[k], 1.0))
            for w in range(Nloc):
                k = arc_id[local][w]
                if k >= 0:
                    out_entries.append((xcol[k], 1.0))
            add_row(in_entries, 1.0, 1.0)
            add_row(out_entries, 1.0, 1.0)

        for k, (u, v, _) in enumerate(arcs):
            ent = [(xcol[k], -float(C))]
            if rcol[k] >= 0:
                ent.append((rcol[k], 1.0))
            if pcol[k] >= 0:
                ent.append((pcol[k], 1.0))
            add_row(ent, -INF, 0.0)

        for local in range(1, Nloc):
            ev = expanded_local[local]

            in_r = []
            out_r = []
            for u in range(Nloc):
                k = arc_id[u][local]
                if k >= 0 and rcol[k] >= 0:
                    in_r.append((rcol[k], 1.0))
            for w in range(Nloc):
                k = arc_id[local][w]
                if k >= 0 and rcol[k] >= 0:
                    out_r.append((rcol[k], -1.0))
            rhs_d = donly[ev] if ev <= n else 0
            add_row(in_r + out_r, float(rhs_d), float(rhs_d))

            out_p = []
            in_p = []
            for w in range(Nloc):
                k = arc_id[local][w]
                if k >= 0 and pcol[k] >= 0:
                    out_p.append((pcol[k], 1.0))
            for u in range(Nloc):
                k = arc_id[u][local]
                if k >= 0 and pcol[k] >= 0:
                    in_p.append((pcol[k], -1.0))
            rhs_p = ponly[ev] if ev > n else 0
            add_row(out_p + in_p, float(rhs_p), float(rhs_p))

        total_d = 0
        total_p = 0
        for ev in exp_nodes:
            if ev <= n:
                total_d += donly[ev]
            else:
                total_p += ponly[ev]

        if C > 0:
            min_routes = max(1, (total_d + C - 1) // C if total_d > 0 else 1, (total_p + C - 1) // C if total_p > 0 else 1)
        else:
            min_routes = 1

        depot_ent = []
        for v in range(1, Nloc):
            k = arc_id[0][v]
            if k >= 0:
                depot_ent.append((xcol[k], 1.0))
        add_row(depot_ent, float(min_routes), INF)

        zero_locals = []
        for local in range(1, Nloc):
            ev = expanded_local[local]
            if donly[ev] == 0 and ponly[ev] == 0:
                zero_locals.append(local)

        zc = len(zero_locals)
        if zc >= 2:
            ucols = {}
            for local in zero_locals:
                ucols[local] = add_col(0.0, 1.0, float(zc), False)
            for local_u in zero_locals:
                for local_v in zero_locals:
                    if local_u == local_v:
                        continue
                    k = arc_id[local_u][local_v]
                    if k < 0:
                        continue
                    ent = [(ucols[local_u], 1.0), (ucols[local_v], -1.0), (xcol[k], float(zc))]
                    add_row(ent, -INF, float(zc - 1))

        col_values, is_opt = run_highs_model(col_cost, col_lb, col_ub, col_int, row_lb, row_ub, col_entries, tlim)
        if col_values is None:
            return None, is_opt

        out_sel = [[] for _ in range(Nloc)]
        in_cnt = [0] * Nloc

        for k, (u, v, _) in enumerate(arcs):
            if col_values[xcol[k]] > 0.5:
                out_sel[u].append(v)
                if v > 0:
                    in_cnt[v] += 1

        for local in range(1, Nloc):
            if len(out_sel[local]) != 1 or in_cnt[local] != 1:
                return None, is_opt

        if len(out_sel[0]) == 0:
            return None, is_opt

        used_local = [False] * Nloc
        routes = []
        ok = True

        for first in out_sel[0]:
            seq_loc = []
            cur = first
            steps = 0
            while cur != 0:
                if cur < 1 or cur >= Nloc or used_local[cur]:
                    ok = False
                    break
                used_local[cur] = True
                seq_loc.append(cur)
                outs = out_sel[cur]
                if len(outs) != 1:
                    ok = False
                    break
                cur = outs[0]
                steps += 1
                if steps > m + 1:
                    ok = False
                    break
            if not ok:
                break
            seq = [expanded_local[loc] for loc in seq_loc]
            if not route_feasible(seq):
                ok = False
                break
            routes.append(seq)

        if not ok:
            return None, is_opt
        for local in range(1, Nloc):
            if not used_local[local]:
                return None, is_opt

        return routes, is_opt

    def solve_master(tlim):
        if not pool:
            return None
        items = list(pool.items())
        col_cost = []
        col_lb = []
        col_ub = []
        col_int = []
        col_entries = []

        for msk, (cost, seq) in items:
            cidx = len(col_cost)
            col_cost.append(float(cost))
            col_lb.append(0.0)
            col_ub.append(1.0)
            col_int.append(True)
            ent = []
            for v in seq:
                ent.append((v - 1, 1.0))
            col_entries.append(ent)

        row_lb = [1.0] * N2
        row_ub = [1.0] * N2

        col_values, _ = run_highs_model(col_cost, col_lb, col_ub, col_int, row_lb, row_ub, col_entries, tlim)
        if col_values is None:
            return None

        routes = []
        for j, val in enumerate(col_values):
            if val > 0.5:
                routes.append(list(items[j][1][1]))

        if not validate_routes(routes):
            return None
        return routes

    def pool_greedy():
        if not pool:
            return None
        full_mask = (1 << N2) - 1
        best_g = None
        best_g_cost = float("inf")

        for mode in range(3):
            items = []
            for msk, (cost, seq) in pool.items():
                if len(seq) < 2:
                    continue
                base = 0
                for v in seq:
                    base += 2 * D[0][v]
                benefit = base - cost
                if benefit <= 0:
                    continue
                if mode == 0:
                    denom = 1.0
                elif mode == 1:
                    denom = float(len(seq) - 1)
                else:
                    denom = len(seq) ** 0.5
                items.append((benefit / denom, benefit, msk, seq))

            items.sort(key=lambda z: (z[0], z[1]), reverse=True)
            chosen_mask = 0
            routes = []
            for _, _, msk, seq in items:
                if (msk & chosen_mask) == 0:
                    routes.append(list(seq))
                    chosen_mask |= msk

            for v in range(1, N2 + 1):
                if ((chosen_mask >> (v - 1)) & 1) == 0:
                    routes.append([v])

            if validate_routes(routes):
                c = solution_cost(routes)
                if c < best_g_cost:
                    best_g_cost = c
                    best_g = routes

        return best_g

    def choose_lns_routes(routes):
        M = len(routes)
        if M == 0:
            return None
        MAX_M = 36

        valid_seeds = [i for i in range(M) if len(routes[i]) <= MAX_M]
        if not valid_seeds:
            return None

        seed = rng.choice(valid_seeds)
        centroids = []
        for S in routes:
            sx = 0.0
            sy = 0.0
            for v in S:
                sx += cx[v]
                sy += cy[v]
            inv = 1.0 / max(1, len(S))
            centroids.append((sx * inv, sy * inv))

        if M == 1:
            return [seed]

        target_k = rng.randint(2, min(4, M))
        cs = centroids[seed]
        scored = []
        for j in range(M):
            if j == seed:
                continue
            dx = centroids[j][0] - cs[0]
            dy = centroids[j][1] - cs[1]
            dist = dx * dx + dy * dy
            scored.append((dist * (0.85 + 0.30 * rng.random()), j))
        scored.sort()

        chosen = [seed]
        total_nodes = len(routes[seed])
        for _, j in scored:
            if len(chosen) >= target_k:
                break
            if total_nodes + len(routes[j]) <= MAX_M:
                chosen.append(j)
                total_nodes += len(routes[j])
        return chosen

    def exact_lns(routes, call_end):
        chosen = choose_lns_routes(routes)
        if not chosen:
            return None

        nodes = []
        for idx in chosen:
            nodes.extend(routes[idx])

        m = len(nodes)
        if m == 0 or m > 40:
            return None

        if m <= 8:
            sub_tl = 0.30
        elif m <= 16:
            sub_tl = 0.45
        elif m <= 26:
            sub_tl = 0.75
        else:
            sub_tl = 1.10

        remaining = call_end - time.monotonic()
        sub_tl = min(sub_tl, remaining - 0.08)
        if sub_tl < 0.08:
            return None

        sub_routes, _ = solve_flow_mip(nodes, sub_tl)
        if sub_routes is None:
            return None

        got_nodes = set()
        for S in sub_routes:
            for v in S:
                got_nodes.add(v)
        if got_nodes != set(nodes):
            return None

        add_solution_routes(sub_routes)

        old_cost = 0
        for idx in chosen:
            old_cost += seq_cost(routes[idx])
        new_cost = solution_cost(sub_routes)

        if new_cost >= old_cost - 1e-9:
            return None

        chosen_set = set(chosen)
        out = []
        for idx, S in enumerate(routes):
            if idx not in chosen_set:
                out.append(S[:])
        for S in sub_routes:
            out.append(S[:])
        return out

    def update_best_if_better(routes):
        nonlocal best_routes, best_cost, current, current_cost
        if routes is None or not validate_routes(routes):
            return False
        c = solution_cost(routes)
        if c < best_cost - 1e-9:
            best_routes = [r[:] for r in routes]
            best_cost = c
            current = [r[:] for r in routes]
            current_cost = c
            add_solution_routes(best_routes, force=True)
            return True
        add_solution_routes(routes, force=False)
        return False

    now = time.monotonic()
    if now < deadline - 0.2:
        init_tl = min(2.5, max(0.05, (deadline - now) * 0.12))
        cand = vnd([r[:] for r in best_routes], init_tl, True)
        update_best_if_better(cand)

    current = [r[:] for r in best_routes]
    current_cost = best_cost

    if N2 <= 60 and time.monotonic() < deadline - 0.4:
        rem = deadline - time.monotonic()
        global_tl = min(18.0, rem * 0.38)
        if global_tl >= 0.1:
            all_nodes = list(range(1, N2 + 1))
            groutes, gopt = solve_flow_mip(all_nodes, global_tl)
            if groutes is not None and validate_routes(groutes):
                update_best_if_better(groutes)
                if gopt:
                    return build_output(best_routes)

    current = [r[:] for r in best_routes]
    current_cost = best_cost

    if N2 > 2 and time.monotonic() < deadline - 0.8:
        g = pool_greedy()
        if g is not None:
            update_best_if_better(g)
        current = [r[:] for r in best_routes]
        current_cost = best_cost

        mtl = min(1.8, deadline - time.monotonic() - 0.4)
        if mtl > 0.15:
            mr = solve_master(mtl)
            if mr is not None:
                update_best_if_better(mr)
            current = [r[:] for r in best_routes]
            current_cost = best_cost

    budget = max(0.01, deadline - t0)
    main_end = min(deadline, t0 + budget * 0.80)
    stag_limit = max(3.0, budget * 0.30)

    last_improve = time.monotonic()
    last_master = time.monotonic()
    last_lns = time.monotonic()
    iteration = 0

    while time.monotonic() < main_end:
        now = time.monotonic()
        if iteration >= 15 and now - last_improve > stag_limit:
            break

        iteration += 1

        partial, removed = ruin_solution(current, iteration)
        cand = recreate_solution(partial, removed, iteration)

        if not validate_routes(cand):
            continue

        ccost = solution_cost(cand)
        rem_main = main_end - time.monotonic()
        if rem_main > 0.15 and (ccost < best_cost * 1.04 + 1.0 or iteration % 3 == 0):
            cand = vnd(cand, min(0.25, rem_main), False)
            if not validate_routes(cand):
                continue
            ccost = solution_cost(cand)

        improved = update_best_if_better(cand)

        if improved:
            last_improve = time.monotonic()
            rem_main = main_end - time.monotonic()
            if rem_main > 0.25:
                cand2 = vnd([r[:] for r in best_routes], min(0.45, rem_main), True)
                if update_best_if_better(cand2):
                    last_improve = time.monotonic()
            current = [r[:] for r in best_routes]
            current_cost = best_cost
        else:
            elapsed = time.monotonic() - t0
            tfac = max(0.05, 1.0 - elapsed / max(budget, 1e-6))
            temp = max(0.5, 0.015 * best_cost * tfac)
            if ccost <= current_cost + temp + 1e-9:
                current = [r[:] for r in cand]
                current_cost = ccost

            if iteration % 10 == 0 and current_cost > best_cost * 1.06 + 1.0:
                current = [r[:] for r in best_routes]
                current_cost = best_cost

        now = time.monotonic()
        if now - last_lns >= 2.6 and main_end - now > 0.4:
            last_lns = now
            call_end = min(deadline - 0.35, main_end + 0.5)
            lns_sol = exact_lns(best_routes, call_end)
            if lns_sol is not None:
                if update_best_if_better(lns_sol):
                    last_improve = time.monotonic()

        now = time.monotonic()
        if now - last_master >= 8.0 and main_end - now > 1.2:
            last_master = now
            mtl = min(1.8, main_end - now)
            if mtl > 0.2:
                mr = solve_master(mtl)
                if mr is not None and update_best_if_better(mr):
                    last_improve = time.monotonic()

    now = time.monotonic()
    if now < deadline - 0.35:
        final_vnd_tl = min(2.0, (deadline - now) * 0.30)
        if final_vnd_tl > 0.1:
            v2 = vnd([r[:] for r in best_routes], final_vnd_tl, True)
            update_best_if_better(v2)

    now = time.monotonic()
    if now < deadline - 0.45:
        g = pool_greedy()
        if g is not None:
            update_best_if_better(g)

    now = time.monotonic()
    if now < deadline - 0.55 and pool:
        mtl = min(4.0, deadline - now - 0.35)
        if mtl > 0.2:
            mr = solve_master(mtl)
            if mr is not None and update_best_if_better(mr):
                rem = deadline - time.monotonic()
                if rem > 0.3:
                    v3 = vnd([r[:] for r in best_routes], min(1.2, rem * 0.5), True)
                    update_best_if_better(v3)

    return build_output(best_routes)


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
