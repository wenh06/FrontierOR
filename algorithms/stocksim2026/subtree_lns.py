"""Subtree fix-and-optimize for trees too big for the level bands of tree_lns.py.

What happens below a node depends on the rest of the plan only through the state that reaches the node: the
closing lots, the orders still on their way and the express days already used. So a subtree can be re-planned
exactly on its own: its part of the plan is rebuilt as a small stand-alone instance of the same problem, with
that state as its boundary, and solved with the exact tree model. A subtree solved to optimality stays optimal
until something changes on the path above it, so it is not visited again.

On the benchmarks where the evolved solver plateaus this finds 1.5-8 % inside single subtrees (5-15K columns);
a slice of 6 s captures most of what 30 s finds.
"""

from __future__ import annotations

import time

import numpy as np
from tree_lns import TreeModel

# A subtree of `levels` complete levels has 2^levels - 1 nodes; this many node-items keeps the model at roughly
# 5-15K columns, which is where most of a subtree's gain is found within one slice.
MAX_NODE_ITEMS = 650
SLICE_S = 6.0
MIN_LEVELS = 4
MAX_LEVELS = 7


def replay(d: dict, regular: list[list[int]], express: list[list[int]]):
    """The state that reaches every node, from a checker-exact replay of the plan.

    Returns (lots_in, receipts, used): per node the lots by remaining life when the node opens, the units of each
    item on their way to each day from orders placed before it, and the express days used above it.
    """
    T = int(d["days"])
    B = (1 << T) - 1
    items = d["items"]
    N = len(items)
    pack = [int(it["pack"]) for it in items]
    lead = [int(it["lead"]) for it in items]
    demand = d["demand"]
    lots_in = [None] * B
    receipts = [None] * B
    used = [0] * B
    lots_in[0] = [list(it["initial"]) for it in items]
    receipts[0] = [[0] * N for _ in range(T)]
    for node in range(B):
        day = (node + 1).bit_length() - 1
        exp_used = used[node] + (1 if any(express[node]) else 0)
        cur = [list(lt) for lt in lots_in[node]]
        nxt = [list(r) for r in receipts[node]]
        for j in range(N):
            q = regular[node][j]
            if q:
                nxt[day + lead[j]][j] += q * pack[j]
            cur[j][-1] += nxt[day][j] + express[node][j] * pack[j]
        for bit in (0, 1):
            child = 2 * node + bit + 1
            if child >= B:
                continue
            row = demand[2 * node + bit]
            closing = []
            for j in range(N):
                lt = list(cur[j])  # each demand outcome starts from the same pre-sales lots
                req = row[j]
                for r in range(len(lt)):
                    if req == 0:
                        break
                    take = req if req < lt[r] else lt[r]
                    lt[r] -= take
                    req -= take
                closing.append([*lt[1:], 0])
            lots_in[child], receipts[child], used[child] = closing, nxt, exp_used
    return lots_in, receipts, used


def sub_instance(d: dict, root: int, state, regular, express):
    """The subtree rooted at `root` (depth >= 1) as a stand-alone instance, with the incumbent mapped into it.

    Returns (instance, extra_arrivals, express_used0, regular, express, orig) where orig maps a node of the
    subtree model back to the full tree. Arrivals due at the root count as its initial stock; those due deeper
    down from orders placed above it are `extra_arrivals`.
    """
    lots_in, receipts, used = state
    T = int(d["days"])
    depth = (root + 1).bit_length() - 1
    Tp = T - depth
    Bp = (1 << Tp) - 1
    items = d["items"]
    N = len(items)
    lead = [int(it["lead"]) for it in items]

    def orig(b):
        k = (b + 1).bit_length() - 1
        return ((root + 1) << k) + b - (1 << k)

    demand = []
    sub_regular = []
    sub_express = []
    extra = {}
    for b in range(Bp):
        k = (b + 1).bit_length() - 1
        o = orig(b)
        demand.append(d["demand"][2 * o])
        demand.append(d["demand"][2 * o + 1])
        sub_regular.append(list(regular[o]))
        sub_express.append(list(express[o]))
        if k > 0:
            for j in range(N):
                if lead[j] > k and receipts[root][depth + k][j]:
                    extra[(b, j)] = receipts[root][depth + k][j]
    initial = []
    for j in range(N):
        init = list(lots_in[root][j])
        init[-1] += receipts[root][depth][j]
        initial.append(init)
    sub = {
        "days": Tp,
        "cold_capacity": d["cold_capacity"],
        "regular_capacity": list(d["regular_capacity"][depth:]),
        "express_capacity": list(d["express_capacity"][depth:]),
        "express_days": d["express_days"],
        "express_fee": d["express_fee"],
        "suppliers": d["suppliers"],
        "items": [dict(it, initial=initial[j]) for j, it in enumerate(items)],
        "demand": demand,
    }
    return sub, extra, used[root], sub_regular, sub_express, orig


def improve(d: dict, regular, express, deadline: float, evaluate, threads: int = 1, poll=None):
    """Fix-and-optimize over subtrees of one depth until `deadline` (monotonic clock).

    Returns the best (regular, express, cost), or (regular, express, None) when nothing was tried. `poll` is
    called after every slice; a cheaper plan it returns replaces the incumbent and the search restarts from it.
    """
    T = int(d["days"])
    N = len(d["items"])
    B = (1 << T) - 1
    levels = [lv for lv in range(MIN_LEVELS, MAX_LEVELS + 1) if ((1 << lv) - 1) * N <= MAX_NODE_ITEMS]
    if not levels or T - max(levels) < 1 or deadline - time.monotonic() < 4.0:
        return regular, express, None
    depth = T - max(levels)
    cost = evaluate(d, regular, express)
    if cost is None:
        return regular, express, None
    roots = [r for r in range(B) if (r + 1).bit_length() - 1 == depth]
    np.random.default_rng(0).shuffle(roots)
    pending = list(roots)
    settled: set = set()
    state = replay(d, regular, express)
    while pending and deadline - time.monotonic() > 0.8:
        root = pending.pop()
        if root in settled:
            continue
        slice_s = min(SLICE_S, deadline - time.monotonic() - 0.3)
        if slice_s < 1.0:
            break
        sub, extra, used0, sub_regular, sub_express, orig = sub_instance(d, root, state, regular, express)
        model = TreeModel(sub, threads, extra_arrivals=extra, express_used0=used0)
        warm = model.plan_vector(sub_regular, sub_express)
        if warm is None:
            continue
        objective = np.asarray(model.h.getLp().col_cost_)
        current = float(objective @ warm)
        free = np.zeros((model.B, N), dtype=bool)
        free[model.depth < model.T - 1, :] = True
        out = model.resolve(slice_s, free, sub_regular, sub_express, warm)
        if out is not None:
            candidate = float(objective @ out[2])
            if out[3] and candidate >= current - 0.5:
                settled.add(root)
            elif candidate < current - 0.5:
                full_regular = [list(r) for r in regular]
                full_express = [list(e) for e in express]
                for b in range(model.B):
                    o = orig(b)
                    full_regular[o], full_express[o] = out[0][b], out[1][b]
                new_cost = evaluate(d, full_regular, full_express)
                if new_cost is not None and new_cost < cost:
                    regular, express, cost = full_regular, full_express, new_cost
                    state = replay(d, regular, express)
                    if out[3]:
                        settled.add(root)
        if poll is not None:
            new = poll()
            if new is not None and new[2] < cost:
                regular, express, cost = new
                state = replay(d, regular, express)
                settled = set()
                pending = [r for r in roots if r != root]
    return regular, express, cost
