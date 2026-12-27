"""Solver for VRP with Divisible Deliveries and Pickups (VRPDDP) — Nagy et al. (2015).

Strategy:
1. Work directly in the expanded VRPMDP node space (0=depot, 1..n=linehaul, n+1..2n=backhaul) with
   exact O(m) capacity feasibility (R + P <= C on every arc) and Constraint 15 (no arc (n+i)->i).
2. Dual initial construction (combined-first Clarke-Wright savings + split-first savings), keeping best.
3. Fast Variable Neighborhood Descent (VND): intra-route 2-opt, intra-route relocate, pair-coalesce
   (moving i and n+i adjacent as i->n+i with zero inter-node cost), inter-route relocate, inter-route swap.
4. Iterated Local Search / ALNS with proximity & route destroy + regret/greedy repair + VND polish.
"""

from __future__ import annotations

import math
import random
import time


class VRPDDPData:
    def __init__(self, instance: dict):
        self.n = int(instance["num_customers"])
        self.C = int(instance["vehicle_capacity"])
        dist_raw = instance["distance_matrix"]
        self.dist_raw = dist_raw

        cust_map = {int(c["id"]): c for c in instance["customers"]}
        n = self.n
        self.q = [0] * (2 * n + 1)
        for i in range(1, n + 1):
            self.q[i] = int(cust_map[i]["delivery_demand"])
            self.q[n + i] = int(cust_map[i]["pickup_demand"])

        # Precompute orig(node) lookup for O(1) distance queries
        self.orig = [0] * (2 * n + 1)
        for i in range(1, n + 1):
            self.orig[i] = i
            self.orig[n + i] = i

        # Nearest original customers for fast neighborhood pruning
        self.neighbors: list[list[int]] = [[] for _ in range(n + 1)]
        for i in range(1, n + 1):
            row = dist_raw[i]
            order = sorted((row[j], j) for j in range(1, n + 1) if j != i)
            self.neighbors[i] = [j for _, j in order[: min(30, len(order))]]

    def d(self, u: int, v: int) -> float:
        return self.dist_raw[self.orig[u]][self.orig[v]]


def route_feasible(seq: list[int], data: VRPDDPData) -> bool:
    """Exact check of capacity (R + P <= C on all arcs) and Constraint 15 (no (n+i) -> i)."""
    if not seq:
        return True
    n = data.n
    C = data.C
    q = data.q
    deliv = 0
    for nd in seq:
        if nd <= n:
            deliv += q[nd]
    if deliv > C:
        return False
    pickup = 0
    prev = 0
    for nd in seq:
        if prev > n and nd == prev - n:
            return False
        if nd <= n:
            deliv -= q[nd]
        else:
            pickup += q[nd]
        if deliv + pickup > C:
            return False
        prev = nd
    return True


def route_cost(seq: list[int], data: VRPDDPData) -> float:
    if not seq:
        return 0.0
    dist_raw = data.dist_raw
    orig = data.orig
    c = dist_raw[0][orig[seq[0]]] + dist_raw[orig[seq[-1]]][0]
    for idx in range(len(seq) - 1):
        c += dist_raw[orig[seq[idx]]][orig[seq[idx + 1]]]
    return float(c)


def clarke_wright_init(data: VRPDDPData, combined_first: bool) -> list[list[int]]:
    """Clarke-Wright parallel savings in VRPMDP space."""
    n = data.n
    routes: list[list[int]] = []
    if combined_first:
        for i in range(1, n + 1):
            pair = [i, n + i]
            if route_feasible(pair, data):
                routes.append(pair)
            else:
                routes.append([i])
                routes.append([n + i])
    else:
        for i in range(1, n + 1):
            routes.append([i])
            routes.append([n + i])

    # Build savings between route endpoints (only top nearest pairs for large n)
    dist_raw = data.dist_raw
    orig = data.orig
    # Map each route index to its current list; merge greedily
    savings = []
    if n <= 80:
        for a in range(len(routes)):
            end_a = orig[routes[a][-1]]
            d_a0 = dist_raw[end_a][0]
            for b in range(len(routes)):
                if a == b:
                    continue
                start_b = orig[routes[b][0]]
                s = d_a0 + dist_raw[0][start_b] - dist_raw[end_a][start_b]
                if s >= 0:
                    savings.append((s, a, b))
    else:
        # Use nearest neighbors to keep O(n*k)
        cust_to_routes: list[list[int]] = [[] for _ in range(n + 1)]
        for idx, r in enumerate(routes):
            cust_to_routes[orig[r[0]]].append(idx)
        for a, ra in enumerate(routes):
            end_a = orig[ra[-1]]
            d_a0 = dist_raw[end_a][0]
            cand_custs = [end_a, *data.neighbors[end_a]]
            for c_b in cand_custs:
                for b in cust_to_routes[c_b]:
                    if a == b:
                        continue
                    s = d_a0 + dist_raw[0][c_b] - dist_raw[end_a][c_b]
                    if s >= 0:
                        savings.append((s, a, b))
    savings.sort(reverse=True)

    # Track active route per initial unit (only merge start/end chains)
    route_of = list(range(len(routes)))
    active: dict[int, list[int]] = {idx: r for idx, r in enumerate(routes)}
    for _, a, b in savings:
        ra_id = route_of[a]
        rb_id = route_of[b]
        if ra_id == rb_id or ra_id not in active or rb_id not in active:
            continue
        ra = active[ra_id]
        rb = active[rb_id]
        # Try direct concatenation ra + rb (preferring deliveries early, pickups late)
        merged = ra + rb
        if route_feasible(merged, data):
            active[ra_id] = merged
            del active[rb_id]
            for idx in range(len(route_of)):
                if route_of[idx] == rb_id:
                    route_of[idx] = ra_id
        else:
            # Try reversing rb if beneficial and feasible
            merged_rev = ra + list(reversed(rb))
            if route_cost(merged_rev, data) < route_cost(ra, data) + route_cost(rb, data) - 1e-9 and route_feasible(
                merged_rev, data
            ):
                active[ra_id] = merged_rev
                del active[rb_id]
                for idx in range(len(route_of)):
                    if route_of[idx] == rb_id:
                        route_of[idx] = ra_id

    return [r for r in active.values() if r]


def two_opt_route(seq: list[int], data: VRPDDPData) -> list[int]:
    m = len(seq)
    if m <= 2:
        return seq
    dist_raw = data.dist_raw
    orig = data.orig
    improved = True
    while improved:
        improved = False
        for i in range(m - 1):
            a = 0 if i == 0 else orig[seq[i - 1]]
            b = orig[seq[i]]
            dab = dist_raw[a][b]
            for j in range(i + 1, m):
                c = orig[seq[j]]
                d = 0 if j == m - 1 else orig[seq[j + 1]]
                delta = dist_raw[a][c] + dist_raw[b][d] - dab - dist_raw[c][d]
                if delta < -1e-9:
                    cand = seq[:i] + list(reversed(seq[i : j + 1])) + seq[j + 1 :]
                    if route_feasible(cand, data):
                        seq = cand
                        improved = True
                        break
            if improved:
                break
    return seq


def intra_relocate_route(seq: list[int], data: VRPDDPData) -> list[int]:
    m = len(seq)
    if m <= 2:
        return seq
    dist_raw = data.dist_raw
    orig = data.orig
    improved = True
    while improved:
        improved = False
        for i in range(m):
            nd = seq[i]
            on = orig[nd]
            prev_i = 0 if i == 0 else orig[seq[i - 1]]
            next_i = 0 if i == m - 1 else orig[seq[i + 1]]
            rem_gain = dist_raw[prev_i][on] + dist_raw[on][next_i] - dist_raw[prev_i][next_i]
            without = seq[:i] + seq[i + 1 :]
            best_pos = -1
            best_delta = -1e-9
            for j in range(m):
                if j == i:
                    continue
                u = 0 if j == 0 else orig[without[j - 1]]
                v = 0 if j == m - 1 else orig[without[j]]
                ins_cost = dist_raw[u][on] + dist_raw[on][v] - dist_raw[u][v]
                delta = ins_cost - rem_gain
                if delta < best_delta:
                    cand = [*without[:j], nd, *without[j:]]
                    if route_feasible(cand, data):
                        best_delta = delta
                        best_pos = j
            if best_pos != -1:
                seq = [*without[:best_pos], nd, *without[best_pos:]]
                improved = True
                break
    return seq


def best_insert_node(routes: list[list[int]], nd: int, data: VRPDDPData, skip_r: int = -1) -> tuple[float, int, int]:
    """Find best feasible insertion (delta, route_idx, pos) for a single node `nd`, including new route."""
    dist_raw = data.dist_raw
    orig = data.orig
    on = orig[nd]
    best_delta = 2.0 * dist_raw[0][on]
    best_r = len(routes)  # new route
    best_pos = 0

    for r_idx, seq in enumerate(routes):
        if r_idx == skip_r:
            continue
        m = len(seq)
        for pos in range(m + 1):
            u = 0 if pos == 0 else orig[seq[pos - 1]]
            v = 0 if pos == m else orig[seq[pos]]
            delta = dist_raw[u][on] + dist_raw[on][v] - dist_raw[u][v]
            if delta < best_delta - 1e-9:
                cand = [*seq[:pos], nd, *seq[pos:]]
                if route_feasible(cand, data):
                    best_delta = delta
                    best_r = r_idx
                    best_pos = pos
    return best_delta, best_r, best_pos


def vnd_polish(routes: list[list[int]], data: VRPDDPData, deadline: float) -> tuple[list[list[int]], float]:
    """Variable Neighborhood Descent across intra-route, pair-coalesce, inter-route relocate, and swap."""
    routes = [two_opt_route(intra_relocate_route(list(r), data), data) for r in routes if r]
    dist_raw = data.dist_raw
    orig = data.orig
    n = data.n

    for _ in range(15):
        if time.monotonic() >= deadline:
            break
        improved = False

        # 1. Pair-coalesce: move n+i right after i (or i right before n+i) if separated and strictly cheaper
        node_loc: dict[int, tuple[int, int]] = {}
        for r_idx, seq in enumerate(routes):
            for pos, nd in enumerate(seq):
                node_loc[nd] = (r_idx, pos)

        for cid in range(1, n + 1):
            if time.monotonic() >= deadline:
                break
            r1, p1 = node_loc[cid]
            r2, p2 = node_loc[n + cid]
            if r1 == r2 and p2 == p1 + 1:
                continue  # Already coalesced as i -> n+i
            # Try moving backhaul (n+cid) immediately after linehaul cid in r1
            seq2 = routes[r2]
            prev2 = 0 if p2 == 0 else orig[seq2[p2 - 1]]
            next2 = 0 if p2 == len(seq2) - 1 else orig[seq2[p2 + 1]]
            rem_gain = dist_raw[prev2][cid] + dist_raw[cid][next2] - dist_raw[prev2][next2]
            if rem_gain > 1e-9:
                if r1 == r2:
                    without = seq2[:p2] + seq2[p2 + 1 :]
                    new_p1 = p1 if p1 < p2 else p1 - 1
                    cand = [*without[: new_p1 + 1], n + cid, *without[new_p1 + 1 :]]
                    if route_feasible(cand, data) and route_cost(cand, data) < route_cost(seq2, data) - 1e-9:
                        routes[r1] = cand
                        for pos, nd in enumerate(cand):
                            node_loc[nd] = (r1, pos)
                        improved = True
                        continue
                else:
                    seq1 = routes[r1]
                    cand1 = [*seq1[: p1 + 1], n + cid, *seq1[p1 + 1 :]]
                    cand2 = seq2[:p2] + seq2[p2 + 1 :]
                    if route_feasible(cand1, data) and route_feasible(cand2, data):
                        routes[r1] = cand1
                        routes[r2] = cand2
                        for pos, nd in enumerate(cand1):
                            node_loc[nd] = (r1, pos)
                        for pos, nd in enumerate(cand2):
                            node_loc[nd] = (r2, pos)
                        improved = True
                        continue
            # Also try moving linehaul cid immediately before backhaul (n+cid) in r2
            seq1 = routes[r1]
            prev1 = 0 if p1 == 0 else orig[seq1[p1 - 1]]
            next1 = 0 if p1 == len(seq1) - 1 else orig[seq1[p1 + 1]]
            rem_gain1 = dist_raw[prev1][cid] + dist_raw[cid][next1] - dist_raw[prev1][next1]
            if rem_gain1 > 1e-9 and r1 != r2:
                seq2 = routes[r2]
                cand2 = [*seq2[:p2], cid, *seq2[p2:]]
                cand1 = seq1[:p1] + seq1[p1 + 1 :]
                if route_feasible(cand2, data) and route_feasible(cand1, data):
                    routes[r1] = cand1
                    routes[r2] = cand2
                    for pos, nd in enumerate(cand1):
                        node_loc[nd] = (r1, pos)
                    for pos, nd in enumerate(cand2):
                        node_loc[nd] = (r2, pos)
                    improved = True

        routes = [r for r in routes if r]

        # 2. Inter-route single-node relocate (nearest-route filtered for large n)
        r_idx = 0
        while r_idx < len(routes) and time.monotonic() < deadline:
            seq = routes[r_idx]
            moved = False
            for pos in range(len(seq)):
                nd = seq[pos]
                on = orig[nd]
                prev_u = 0 if pos == 0 else orig[seq[pos - 1]]
                next_u = 0 if pos == len(seq) - 1 else orig[seq[pos + 1]]
                rem_gain = dist_raw[prev_u][on] + dist_raw[on][next_u] - dist_raw[prev_u][next_u]
                without = seq[:pos] + seq[pos + 1 :]
                if not route_feasible(without, data):
                    continue
                best_delta = rem_gain - 1e-9
                best_t = -1
                best_p = -1
                for t_idx, t_seq in enumerate(routes):
                    if t_idx == r_idx:
                        continue
                    tm = len(t_seq)
                    for t_pos in range(tm + 1):
                        u = 0 if t_pos == 0 else orig[t_seq[t_pos - 1]]
                        v = 0 if t_pos == tm else orig[t_seq[t_pos]]
                        delta = dist_raw[u][on] + dist_raw[on][v] - dist_raw[u][v]
                        if delta < best_delta:
                            cand_t = [*t_seq[:t_pos], nd, *t_seq[t_pos:]]
                            if route_feasible(cand_t, data):
                                best_delta = delta
                                best_t = t_idx
                                best_p = t_pos
                if best_t != -1:
                    routes[r_idx] = without
                    routes[best_t] = [*routes[best_t][:best_p], nd, *routes[best_t][best_p:]]
                    routes[best_t] = two_opt_route(routes[best_t], data)
                    if routes[r_idx]:
                        routes[r_idx] = two_opt_route(routes[r_idx], data)
                    improved = True
                    moved = True
                    break
            if moved:
                routes = [r for r in routes if r]
            else:
                r_idx += 1

        # 3. Inter-route 1-1 swap (skip if tight on time)
        if time.monotonic() < deadline:
            num_r = len(routes)
            for a in range(num_r):
                if time.monotonic() >= deadline:
                    break
                ra = routes[a]
                for b in range(a + 1, num_r):
                    rb = routes[b]
                    swapped = False
                    for ia, nd_a in enumerate(ra):
                        oa = orig[nd_a]
                        pa = 0 if ia == 0 else orig[ra[ia - 1]]
                        na = 0 if ia == len(ra) - 1 else orig[ra[ia + 1]]
                        ca_old = dist_raw[pa][oa] + dist_raw[oa][na]
                        for ib, nd_b in enumerate(rb):
                            ob = orig[nd_b]
                            pb = 0 if ib == 0 else orig[rb[ib - 1]]
                            nb = 0 if ib == len(rb) - 1 else orig[rb[ib + 1]]
                            delta = (
                                dist_raw[pa][ob]
                                + dist_raw[ob][na]
                                - ca_old
                                + dist_raw[pb][oa]
                                + dist_raw[oa][nb]
                                - (dist_raw[pb][ob] + dist_raw[ob][nb])
                            )
                            if delta < -1e-9:
                                cand_a = [*ra[:ia], nd_b, *ra[ia + 1 :]]
                                cand_b = [*rb[:ib], nd_a, *rb[ib + 1 :]]
                                if route_feasible(cand_a, data) and route_feasible(cand_b, data):
                                    routes[a] = two_opt_route(cand_a, data)
                                    routes[b] = two_opt_route(cand_b, data)
                                    ra = routes[a]
                                    rb = routes[b]
                                    improved = True
                                    swapped = True
                                    break
                        if swapped:
                            break

        if not improved:
            break

    routes = [two_opt_route(intra_relocate_route(r, data), data) for r in routes if r]
    return routes, sum(route_cost(r, data) for r in routes)


def is_complete_partition(routes: list[list[int]], n: int) -> bool:
    seen: set[int] = set()
    for r in routes:
        for nd in r:
            if nd < 1 or nd > 2 * n or nd in seen:
                return False
            seen.add(nd)
    return len(seen) == 2 * n


def repair_nodes(routes: list[list[int]], missing: list[int], data: VRPDDPData, rng: random.Random) -> list[list[int]]:
    routes = [list(r) for r in routes if r]
    # Insert pairs (cid, n+cid) together first if both missing and unused and pair is feasible, else individually
    n = data.n
    miss_set = set(missing)
    units: list[list[int]] = []
    used: set[int] = set()
    for nd in sorted(miss_set):
        if nd in used:
            continue
        cid = nd if nd <= n else nd - n
        if (
            cid in miss_set
            and (n + cid) in miss_set
            and cid not in used
            and (n + cid) not in used
            and rng.random() < 0.65
            and route_feasible([cid, n + cid], data)
        ):
            units.append([cid, n + cid])
            used.add(cid)
            used.add(n + cid)
        else:
            units.append([nd])
            used.add(nd)
    rng.shuffle(units)

    dist_raw = data.dist_raw
    orig = data.orig
    for unit in units:
        if len(unit) == 1:
            nd = unit[0]
            _, br, bp = best_insert_node(routes, nd, data)
            if br == len(routes):
                routes.append([nd])
            else:
                routes[br] = [*routes[br][:bp], nd, *routes[br][bp:]]
        else:
            # Try inserting combined pair [cid, n+cid]
            cid = unit[0]
            best_delta = 2.0 * dist_raw[0][cid]
            best_r = len(routes)
            best_pos = 0
            for r_idx, seq in enumerate(routes):
                m = len(seq)
                for pos in range(m + 1):
                    u = 0 if pos == 0 else orig[seq[pos - 1]]
                    v = 0 if pos == m else orig[seq[pos]]
                    delta = dist_raw[u][cid] + dist_raw[cid][v] - dist_raw[u][v]
                    if delta < best_delta - 1e-9:
                        cand = seq[:pos] + unit + seq[pos:]
                        if route_feasible(cand, data):
                            best_delta = delta
                            best_r = r_idx
                            best_pos = pos
            if best_r == len(routes):
                routes.append(list(unit))
            else:
                routes[best_r] = routes[best_r][:best_pos] + unit + routes[best_r][best_pos:]
    return routes


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + max(1.5, float(time_limit_s) - 4.0)
    data = VRPDDPData(instance)
    n = data.n
    rng = random.Random(42)

    # 1. Dual constructive initialization + VND
    r_comb = clarke_wright_init(data, combined_first=True)
    r_comb, c_comb = vnd_polish(r_comb, data, deadline)
    best_routes, best_cost = r_comb, c_comb

    if time.monotonic() < deadline - 1.0:
        r_split = clarke_wright_init(data, combined_first=False)
        r_split, c_split = vnd_polish(r_split, data, deadline)
        if c_split < best_cost - 1e-6:
            best_routes, best_cost = r_split, c_split

    # 2. ALNS Ruin-and-Recreate loop
    cur_routes = [list(r) for r in best_routes]
    cur_cost = best_cost
    alns_deadline = min(deadline, start + (5.0 if n <= 20 else min(38.0, float(time_limit_s) - 5.0)))
    stagnation = 0
    max_stag = 35 if n <= 20 else 60
    temp = max(1.0, 0.015 * best_cost)

    while time.monotonic() < alns_deadline and stagnation < max_stag:
        op = rng.random()
        drop_nodes: set[int] = set()
        if op < 0.45 and len(cur_routes) >= 2:
            # Whole-route + neighboring-customer destroy
            r_drop = rng.choice(cur_routes)
            drop_nodes.update(r_drop)
            if len(drop_nodes) < max(4, n // 10) and len(cur_routes) >= 3:
                drop_nodes.update(rng.choice(cur_routes))
        elif op < 0.80:
            # Spatial cluster destroy around a random customer
            seed_c = rng.randint(1, n)
            k_cust = rng.randint(max(2, int(0.08 * n)), max(4, min(n, int(0.22 * n))))
            chosen_c = [seed_c, *data.neighbors[seed_c][: k_cust - 1]]
            for c in chosen_c:
                drop_nodes.add(c)
                drop_nodes.add(n + c)
        else:
            # Random nodes destroy
            cnt = rng.randint(max(3, int(0.10 * 2 * n)), max(5, min(2 * n, int(0.25 * 2 * n))))
            drop_nodes.update(rng.sample(range(1, 2 * n + 1), cnt))

        partial = [[nd for nd in r if nd not in drop_nodes] for r in cur_routes]
        partial = [r for r in partial if r]
        # Repair any route that became infeasible after deletion (very rare, but safety first)
        repaired_partial = []
        for r in partial:
            if route_feasible(r, data):
                repaired_partial.append(r)
            else:
                drop_nodes.update(r)

        cand = repair_nodes(repaired_partial, list(drop_nodes), data, rng)
        cand, cand_cost = vnd_polish(cand, data, alns_deadline)
        if not is_complete_partition(cand, n):
            stagnation += 1
            continue

        if cand_cost < best_cost - 1e-6:
            best_routes = [list(r) for r in cand]
            best_cost = cand_cost
            cur_routes = [list(r) for r in cand]
            cur_cost = cand_cost
            stagnation = 0
        else:
            stagnation += 1
            if cand_cost < cur_cost or rng.random() < math.exp(-(cand_cost - cur_cost) / max(temp, 1e-6)):
                cur_routes = cand
                cur_cost = cand_cost
            if stagnation % 12 == 0:
                cur_routes = [list(r) for r in best_routes]
                cur_cost = best_cost
        temp *= 0.96

    # Format output strictly matching schema & checker
    routes_out = []
    routes_detailed = []
    total_obj = 0.0
    for seq in best_routes:
        if not seq:
            continue
        full = [0, *seq, 0]
        routes_out.append([int(nd) for nd in full])
        total_obj += route_cost(seq, data)
        det = [{"node": 0, "role": "depot", "customer_id": 0, "quantity": 0}]
        for nd in seq:
            if nd <= n:
                det.append({"node": int(nd), "role": "linehaul", "customer_id": int(nd), "quantity": int(data.q[nd])})
            else:
                det.append({"node": int(nd), "role": "backhaul", "customer_id": int(nd - n), "quantity": int(data.q[nd])})
        det.append({"node": 0, "role": "depot", "customer_id": 0, "quantity": 0})
        routes_detailed.append(det)

    return {
        "objective_value": float(total_obj),
        "routes": routes_out,
        "routes_detailed": routes_detailed,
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
