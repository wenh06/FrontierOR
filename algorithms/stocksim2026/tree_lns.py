"""Level-band fix-and-optimize for stocksim2026 on the exact (strict-FIFO) deterministic-equivalent MILP.

The whole scenario tree is loaded into HiGHS once. Each iteration pins every order to the incumbent except the
orders of all items on a band of tree levels, re-solves, and keeps the result only if the checker-exact tree
evaluator confirms a lower cost. Bands are the neighbourhood that matters: the per-item problems are already
optimal after the heuristic (re-optimizing items one by one gained 0.16 % on a benchmark), while freeing a band
lets items trade regular volume, express volume and cold space at the same nodes (2.7 % on the same benchmark,
below what HiGHS reaches on the full model in five minutes).
"""

from __future__ import annotations

import time

import highspy
import numpy as np
from scipy.sparse import coo_matrix

# Above this many node-items a 3-s slice no longer gets through presolve and the root LP: on a 12,000-node-item
# benchmark 17 slices in 55 s changed nothing. Bigger trees go to subtree_lns.py.
MAX_NODE_ITEMS = 8_000
SLICE_S = 3.0


class TreeModel:
    """The strict-FIFO MILP of one instance, kept loaded so that bounds can change between solves.

    `threads` must equal the thread count of every other HiGHS instance in this process: HiGHS 1.15 fixes its
    global executor at the first run() and every later run() with a different count fails at once with kError.
    """

    def __init__(self, d: dict, threads: int = 1, extra_arrivals: dict | None = None, express_used0: int = 0):
        """`extra_arrivals` {(node, item): units} and `express_used0` describe the boundary of a subtree model."""
        self.d = d
        self.extra_arrivals = extra_arrivals or {}
        self.express_used0 = int(express_used0)
        self.threads = int(threads)
        items = d["items"]
        sups = d["suppliers"]
        T = int(d["days"])
        B = (1 << T) - 1
        N = len(items)
        S = len(sups)
        self.T, self.B, self.N, self.S = T, B, N, S
        self.items, self.sups = items, sups
        cold = int(d["cold_capacity"])
        reg_cap = [int(v) for v in d["regular_capacity"]]
        exp_cap = [int(v) for v in d["express_capacity"]]
        E = int(d["express_days"])
        self.E = E
        budget = max(0, E - self.express_used0)
        demand = d["demand"]
        self.demand = demand
        pack = [int(it["pack"]) for it in items]
        vol = [int(it["volume"]) for it in items]
        lead = [int(it["lead"]) for it in items]
        minimum = [int(it["minimum"]) for it in items]
        Hs = [len(it["initial"]) for it in items]
        self.pack, self.vol, self.lead, self.minimum, self.Hs = pack, vol, lead, minimum, Hs
        pv = [pack[j] * vol[j] for j in range(N)]
        maxu = [cold // max(vol[j], 1) for j in range(N)]
        self.maxu = maxu
        self.depth = np.array([(b + 1).bit_length() - 1 for b in range(B)])
        depth = self.depth

        cost: list[float] = []
        lb: list[float] = []
        ub: list[float] = []
        integ: list[bool] = []
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        rlb: list[float] = []
        rub: list[float] = []
        inf = float(highspy.kHighsInf)

        def var(c, lo, hi, integer=False):
            idx = len(cost)
            cost.append(float(c))
            lb.append(float(lo))
            ub.append(float(hi))
            integ.append(bool(integer))
            return idx

        def row(terms, lo, hi):
            r = len(rlb)
            rlb.append(float(lo))
            rub.append(float(hi))
            for c, v in terms:
                if v:
                    rows.append(r)
                    cols.append(c)
                    vals.append(float(v))

        def ancestor(b, steps):
            for _ in range(steps):
                b = (b - 1) >> 1
            return b

        Q = np.zeros((B, N), dtype=np.int64)
        Ev = np.zeros((B, N), dtype=np.int64)
        maxq = np.zeros((B, N), dtype=np.int64)
        maxe = np.zeros((B, N), dtype=np.int64)
        self.Q, self.Ev, self.maxq, self.maxe = Q, Ev, maxq, maxe
        self.V = [0] * B
        self.U: dict = {}
        self.Z: dict = {}
        self.WR: dict = {}
        self.RB: dict = {}
        sup_items = [[j for j in range(N) if int(items[j]["supplier"]) == s] for s in range(S)]

        for b in range(B):
            t = int(depth[b])
            w = float(1 << (T - t))
            for j in range(N):
                mq = reg_cap[t] // pv[j] if t + lead[j] < T and pv[j] > 0 else 0
                if mq < minimum[j]:
                    mq = 0
                me = exp_cap[t] // pv[j] if E > 0 and pv[j] > 0 else 0
                maxq[b, j], maxe[b, j] = mq, me
                Q[b, j] = var(w * float(items[j]["regular"]), 0, mq, True)
                Ev[b, j] = var(w * float(items[j]["express"]), 0, me, True)
                if mq > 0 and minimum[j] > 1:
                    u = var(0, 0, 1, True)
                    self.U[(b, j)] = u
                    row([(Q[b, j], 1), (u, -minimum[j])], 0, inf)
                    row([(Q[b, j], 1), (u, -mq)], -inf, 0)
            if maxq[b].sum() > 0:
                row([(Q[b, j], pv[j]) for j in range(N) if maxq[b, j] > 0], -inf, reg_cap[t])
            self.V[b] = var(w * float(d["express_fee"]) if E > 0 else 0.0, 0, 1 if E > 0 else 0, True)
            if maxe[b].sum() > 0:
                # the switch and the capacity in one row, by volume (see v1_milp.py)
                row([(Ev[b, j], pv[j]) for j in range(N) if maxe[b, j] > 0] + [(self.V[b], -exp_cap[t])], -inf, 0)
            for s in range(S):
                js = [j for j in sup_items[s] if maxq[b, j] > 0]
                if not js:
                    continue
                max_s = int(sum(maxq[b, j] for j in js))
                z = var(w * float(sups[s]["fee"]), 0, 1, True)
                self.Z[(b, s)] = z
                st = [(Q[b, j], 1) for j in js]
                row([(Q[b, j], pv[j]) for j in js] + [(z, -reg_cap[t])], -inf, 0)
                rebate, thr = int(sups[s]["rebate"]), int(sups[s]["threshold"])
                if rebate > 0 and max_s >= thr:
                    wr = var(0, 0, 1, True)
                    max_reb = min(max_s, reg_cap[t] // max(min(pv[j] for j in js), 1))
                    r = var(-w * rebate, 0, max_reb, False)
                    self.WR[(b, s)], self.RB[(b, s)] = wr, r
                    row([*st, (wr, -thr)], 0, inf)
                    row([(r, 1)] + [(c, -1) for c, _ in st], -inf, 0)
                    row([(r, 1), (wr, -max_reb)], -inf, 0)

        # Express days used along every path: a running counter per node.
        self.CNT = [0] * B
        for b in range(B):
            if b == 0:
                row([(self.V[0], 1)], -inf, budget)
            else:
                c = var(0, 0, budget, False)
                self.CNT[b] = c
                parent = (b - 1) >> 1
                row([(c, 1), (self.V[b], -1), (self.V[0] if parent == 0 else self.CNT[parent], -1)], 0, 0)

        # Stock on hand by remaining life (index 0 expires today if unsold), before sales.
        self.I = [[None] * N for _ in range(B)]
        for b in range(B):
            t = int(depth[b])
            cold_terms = []
            for j in range(N):
                H = Hs[j]
                ib = [var(0, 0, maxu[j], False) for _ in range(H)]
                self.I[b][j] = ib
                if b == 0:
                    init = items[j]["initial"]
                    for a in range(H - 1):
                        lb[ib[a]] = ub[ib[a]] = float(init[a])
                    root_terms = [(ib[H - 1], 1), (Ev[0, j], -pack[j])]
                    if lead[j] == 0:  # a regular order of the root with no lead arrives there and then
                        root_terms.append((Q[0, j], -pack[j]))
                    row(root_terms, float(init[H - 1]), float(init[H - 1]))
                else:
                    terms = [(ib[H - 1], 1), (Ev[b, j], -pack[j])]
                    if t >= lead[j]:
                        terms.append((Q[ancestor(b, lead[j]), j], -pack[j]))
                    extra = self.extra_arrivals.get((b, j), 0)
                    row(terms, extra, extra)
                cold_terms += [(ib[a], vol[j]) for a in range(H)]
            row(cold_terms, -inf, cold)

        # Sales along every edge, oldest lot first, with "lot fully sold" indicators.
        self.X: dict = {}
        self.LOST: dict = {}
        self.EXP0: dict = {}
        self.DELTA: dict = {}
        self.REM: dict = {}
        for b in range(B):
            t = int(depth[b])
            we = float(1 << (T - 1 - t))
            for bit in (0, 1):
                edge = 2 * b + bit
                child = edge + 1
                for j in range(N):
                    H = Hs[j]
                    dem = int(demand[edge][j])
                    ib = self.I[b][j]
                    xs = [var(0, 0, min(dem, maxu[j]), False) for _ in range(H)]
                    lost = var(we * float(items[j]["lost"]), 0, dem, False)
                    self.X[(edge, j)] = xs
                    self.LOST[(edge, j)] = lost
                    row([(x, 1) for x in xs] + [(lost, 1)], dem, dem)
                    for a in range(H):
                        row([(xs[a], 1), (ib[a], -1)], -inf, 0)
                    if dem > 0:
                        dl = []
                        for a in range(H):
                            delta = var(0, 0, 1, True)
                            dl.append(delta)
                            row([(ib[a], 1), (xs[a], -1), (delta, maxu[j])], -inf, maxu[j])
                            # delta = 1 only when lot a is fully sold; while it is not, nothing younger is sold
                            # and nothing is lost.
                            row([(xs[k], 1) for k in range(a + 1, H)] + [(lost, 1), (delta, -dem)], -inf, 0)
                        self.DELTA[(edge, j)] = dl
                    e0 = var(we * float(items[j]["expire"]), 0, maxu[j], False)
                    self.EXP0[(edge, j)] = e0
                    row([(e0, 1), (ib[0], -1), (xs[0], 1)], 0, 0)
                    for a in range(1, H):
                        if child < B:
                            nxt = self.I[child][j][a - 1]
                            cost[nxt] += we * float(items[j]["hold"])
                            row([(nxt, 1), (ib[a], -1), (xs[a], 1)], 0, 0)
                        else:
                            rem = var(we * float(items[j]["hold"] + items[j]["expire"]), 0, maxu[j], False)
                            self.REM[(edge, j, a)] = rem
                            row([(rem, 1), (ib[a], -1), (xs[a], 1)], 0, 0)

        self.n = len(cost)
        self.lb0 = np.asarray(lb)
        self.ub0 = np.asarray(ub)
        mat = coo_matrix((vals, (rows, cols)), shape=(len(rlb), self.n)).tocsc()
        lp = highspy.HighsLp()
        lp.num_col_ = self.n
        lp.num_row_ = len(rlb)
        lp.col_cost_ = np.asarray(cost)
        lp.col_lower_ = self.lb0
        lp.col_upper_ = self.ub0
        lp.row_lower_ = np.asarray(rlb)
        lp.row_upper_ = np.asarray(rub)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = mat.indptr.astype(np.int32)
        lp.a_matrix_.index_ = mat.indices.astype(np.int32)
        lp.a_matrix_.value_ = mat.data
        lp.integrality_ = [highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in integ]
        self.h = highspy.Highs()
        self.h.silent()
        self.h.setOptionValue("threads", self.threads)
        self.h.setOptionValue("mip_rel_gap", 0.0)
        self.h.setOptionValue("mip_abs_gap", 0.5)
        self.h.passModel(lp)

    def plan_vector(self, regular, express):
        """Column vector of every variable implied by a plan (checker-exact replay), or None if it breaks a rule."""
        items = self.items
        B, N = self.B, self.N
        vec = np.zeros(self.n)
        cold = int(self.d["cold_capacity"])
        lots_node = [None] * B
        lots_node[0] = [[int(x) for x in items[j]["initial"]] for j in range(N)]
        cnt_node = [0] * B
        for b in range(B):
            lots_b = lots_node[b]
            t = int(self.depth[b])
            for j in range(N):
                if regular[b][j] > self.maxq[b, j] or express[b][j] > self.maxe[b, j]:
                    return None
                vec[self.Q[b, j]] = regular[b][j]
                vec[self.Ev[b, j]] = express[b][j]
                H = self.Hs[j]
                fresh = express[b][j] * self.pack[j] + self.extra_arrivals.get((b, j), 0)
                if b > 0 and t >= self.lead[j]:
                    anc = b
                    for _ in range(self.lead[j]):
                        anc = (anc - 1) >> 1
                    fresh += regular[anc][j] * self.pack[j]
                lots_b[j][H - 1] += fresh
            if sum(self.vol[j] * sum(lots_b[j]) for j in range(N)) > cold:
                return None
            for j in range(N):
                for a in range(self.Hs[j]):
                    vec[self.I[b][j][a]] = lots_b[j][a]
                if (b, j) in self.U:
                    vec[self.U[(b, j)]] = 1.0 if regular[b][j] > 0 else 0.0
            vec[self.V[b]] = 1.0 if any(express[b]) else 0.0
            for s in range(self.S):
                if (b, s) in self.Z:
                    js = [j for j in range(N) if int(items[j]["supplier"]) == s and self.maxq[b, j] > 0]
                    packs = sum(regular[b][j] for j in js)
                    vec[self.Z[(b, s)]] = 1.0 if packs > 0 else 0.0
                    if (b, s) in self.WR:
                        hit = packs >= int(self.sups[s]["threshold"])
                        vec[self.WR[(b, s)]] = 1.0 if hit else 0.0
                        vec[self.RB[(b, s)]] = float(packs if hit else 0)
            cnt_node[b] = int(vec[self.V[b]]) + (cnt_node[(b - 1) >> 1] if b > 0 else 0)
            if b > 0:
                vec[self.CNT[b]] = cnt_node[b]
            if cnt_node[b] > max(0, self.E - self.express_used0):
                return None
            for bit in (0, 1):
                edge = 2 * b + bit
                child = edge + 1
                nxt = [[0] * self.Hs[j] for j in range(N)]
                for j in range(N):
                    H = self.Hs[j]
                    req = int(self.demand[edge][j])
                    lb_j = list(lots_b[j])  # each demand outcome starts from the same pre-sales lots
                    for a in range(H):
                        take = min(req, lb_j[a])
                        vec[self.X[(edge, j)][a]] = take
                        lb_j[a] -= take
                        req -= take
                        if (edge, j) in self.DELTA:
                            vec[self.DELTA[(edge, j)][a]] = 1.0 if lb_j[a] == 0 else 0.0
                    vec[self.LOST[(edge, j)]] = req
                    vec[self.EXP0[(edge, j)]] = lb_j[0]
                    for a in range(1, H):
                        if child < B:
                            nxt[j][a - 1] = lb_j[a]
                        else:
                            vec[self.REM[(edge, j, a)]] = lb_j[a]
                if child < B:
                    lots_node[child] = nxt
        return vec

    def resolve(self, time_limit, free_mask, regular, express, warm):
        """Re-solves with every order outside `free_mask` (B x N) pinned to the plan.

        Returns (regular, express, vector, proven) where `proven` says that the sub-MIP was solved to optimality.
        """
        h = self.h
        h.setOptionValue("time_limit", max(0.2, float(time_limit)))
        lo, up = self.lb0.copy(), self.ub0.copy()
        for b in range(self.B):
            for j in range(self.N):
                if not free_mask[b, j]:
                    lo[self.Q[b, j]] = up[self.Q[b, j]] = regular[b][j]
                    lo[self.Ev[b, j]] = up[self.Ev[b, j]] = express[b][j]
        h.changeColsBounds(self.n, np.arange(self.n, dtype=np.int32), lo, up)
        if warm is not None:
            hs = highspy.HighsSolution()
            hs.col_value = list(map(float, warm))
            h.setSolution(hs)
        h.run()
        info = h.getInfo()
        proven = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            return None
        cv = np.asarray(h.getSolution().col_value)
        regular = [[round(cv[self.Q[b, j]]) for j in range(self.N)] for b in range(self.B)]
        express = [[round(cv[self.Ev[b, j]]) for j in range(self.N)] for b in range(self.B)]
        return regular, express, cv, proven


def improve(d, regular, express, deadline, evaluate, rng=None, threads=1, poll=None):
    """Fix-and-optimize from a plan until `deadline` (monotonic clock). Returns the best (regular, express, cost).

    `poll` is called after every slice; a plan it returns replaces the incumbent when the evaluator confirms it
    is cheaper, and the search continues from there.

    A band whose sub-MIP was solved to optimality without improving the plan is left alone until the plan changes
    elsewhere (that is when its pinned context changes); the time goes to the bands that hit their slice limit.
    """
    B = (1 << int(d["days"])) - 1
    N = len(d["items"])
    if B * N > MAX_NODE_ITEMS or deadline - time.monotonic() < 4.0:
        return regular, express, None
    model = TreeModel(d, threads)
    cost = evaluate(d, regular, express)
    if cost is None:
        return regular, express, None
    warm = model.plan_vector(regular, express)
    if warm is None:
        return regular, express, None
    rng = rng or np.random.default_rng(0)
    T = model.T
    depth = model.depth
    bands = [(k, 1 if k >= T - 3 else 2) for k in range(T - 1)]
    pending = list(bands)
    settled: set = set()
    dry = 0
    cycle_gain = 0
    while deadline - time.monotonic() > 0.5:
        if not pending:
            # Every band proven optimal for this plan: a local optimum. Otherwise two passes in a row over the
            # unproven bands without any improvement end the search as well; a proven-optimal plan or a small
            # instance stops here long before the deadline.
            dry = dry + 1 if cycle_gain == 0 else 0
            cycle_gain = 0
            if set(bands) <= settled or dry >= 2:
                break
            pending = [b for b in bands if b not in settled]
            rng.shuffle(pending)
        band = pending.pop()
        k, width = band
        free = np.zeros((B, N), dtype=bool)
        free[(depth >= k) & (depth < min(T - 1, k + width)), :] = True
        slice_s = min(SLICE_S, deadline - time.monotonic() - 0.3)
        if slice_s < 0.3:
            break
        out = model.resolve(slice_s, free, regular, express, warm)
        if out is not None:
            cand = evaluate(d, out[0], out[1])
            if cand is not None and cand < cost:
                regular, express, warm, cost = out[0], out[1], out[2], cand
                cycle_gain += 1
                settled = {band} if out[3] else set()
            elif out[3]:
                settled.add(band)
        if poll is not None:
            new = poll()
            if new is not None and new[2] < cost:
                regular, express, cost = new
                warm = model.plan_vector(regular, express)
                if warm is None:
                    break
                cycle_gain += 1
                settled = set()
    return regular, express, cost
