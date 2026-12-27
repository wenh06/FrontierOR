import math
import time

import numpy as np

try:
    import highspy

    HIGHS_INF = float(highspy.kHighsInf)
except Exception:
    highspy = None
    HIGHS_INF = 1.0e30


class TransportOracle:
    """
    Transportation LP oracle for a fixed set of open facilities.

    Solves, for each scenario:
        min  sum_ij q_ij y_ij
        s.t. sum_i y_ij = d_j
             sum_j y_ij <= s_i
             y >= 0
    using a transportation simplex with a least-cost greedy initial basis.
    Also returns a globally valid Benders dual (alpha, beta).
    """

    __slots__ = (
        "open_idx",
        "m",
        "J",
        "n",
        "I",
        "caps",
        "q_open",
        "C",
        "Clist",
        "q_all",
        "caps_all",
        "order",
        "rc_tol",
        "flow_tie",
        "qmin_j",
    )

    def __init__(self, open_idx, caps_all, q_all):
        self.open_idx = tuple(int(i) for i in open_idx)
        self.m = len(self.open_idx)
        self.q_all = q_all
        self.caps_all = caps_all
        self.I = int(q_all.shape[0])  # noqa: E741
        self.J = int(q_all.shape[1])
        self.n = self.J + 1  # last column is dummy/unused-capacity destination

        if self.m > 0:
            self.caps = np.asarray([caps_all[i] for i in self.open_idx], dtype=np.float64)
            self.q_open = np.asarray(q_all[list(self.open_idx), :], dtype=np.float64)
        else:
            self.caps = np.zeros(0, dtype=np.float64)
            self.q_open = np.zeros((0, self.J), dtype=np.float64)

        self.C = np.zeros((self.m, self.n), dtype=np.float64)
        if self.m > 0 and self.J > 0:
            self.C[:, : self.J] = self.q_open
        self.C[:, self.J] = 0.0
        self.Clist = self.C.tolist()

        if self.m > 0 and self.J > 0:
            flat_order = np.argsort(self.q_open, axis=None)
            self.order = flat_order.tolist()
            max_cost = float(np.max(self.q_open))
        else:
            self.order = []
            max_cost = 0.0

        max_cap = float(np.max(self.caps)) if self.m > 0 else 1.0
        self.rc_tol = 1.0e-9 * max(1.0, max_cost)
        self.flow_tie = 1.0e-11 * max(1.0, max_cap)

        pos_mask = caps_all > 1.0e-12
        if np.any(pos_mask):
            self.qmin_j = np.asarray(q_all[pos_mask, :].min(axis=0), dtype=np.float64).reshape(-1)
        elif self.J > 0:
            self.qmin_j = np.asarray(q_all.min(axis=0), dtype=np.float64).reshape(-1)
        else:
            self.qmin_j = np.zeros(0, dtype=np.float64)

    def _finish_tree(self, X, basic, edges):
        m = self.m
        n = self.n
        total_nodes = m + n
        if total_nodes <= 1:
            return edges

        parent = list(range(total_nodes))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union_roots(a, b):
            ra = find(a)
            rb = find(b)
            if ra == rb:
                return False
            parent[ra] = rb
            return True

        for i, j in edges:
            if not union_roots(i, m + j):
                return None

        # Anchor every disconnected row to column 0.
        anchor_col_node = m
        for i in range(m):
            if find(i) != find(anchor_col_node):
                if basic[i, 0]:
                    return None
                basic[i, 0] = True
                edges.append((i, 0))
                union_roots(i, anchor_col_node)

        # Anchor every disconnected column to row 0.
        for j in range(n):
            if find(m + j) != find(anchor_col_node):
                if basic[0, j]:
                    return None
                basic[0, j] = True
                edges.append((0, j))
                union_roots(0, m + j)

        if len(edges) != total_nodes - 1:
            return None
        return edges

    def _initial_greedy(self, demand, caps_work):
        m = self.m
        J = self.J
        n = self.n

        X = np.zeros((m, n), dtype=np.float64)
        basic = np.zeros((m, n), dtype=bool)
        edges = []

        a = np.asarray(caps_work, dtype=np.float64).copy()
        b = np.asarray(demand, dtype=np.float64).copy()
        remaining = int(np.count_nonzero(b > 0.0))

        if remaining > 0 and self.order:
            for flat in self.order:
                if remaining <= 0:
                    break
                i = flat // J
                j = flat - i * J
                ai = a[i]
                bj = b[j]
                if ai > 0.0 and bj > 0.0:
                    if ai <= bj:
                        x = ai
                        a[i] = 0.0
                        nb = bj - ai
                        if nb <= 0.0:
                            b[j] = 0.0
                            remaining -= 1
                        else:
                            b[j] = nb
                    else:
                        x = bj
                        b[j] = 0.0
                        remaining -= 1
                        a[i] = ai - bj
                    X[i, j] = x
                    basic[i, j] = True
                    edges.append((i, j))

        if remaining > 0:
            return None

        # Remaining capacity goes to the dummy destination.
        for i in range(m):
            if a[i] > 0.0:
                X[i, J] = a[i]
                basic[i, J] = True
                edges.append((i, J))
                a[i] = 0.0

        edges = self._finish_tree(X, basic, edges)
        if edges is None:
            return None
        return X, basic, edges

    def solve_greedy(self, demand):
        """Fast feasible least-cost greedy flow, without transportation simplex."""
        m = self.m
        J = self.J
        n = self.n
        if m <= 0:
            return None

        X = np.zeros((m, n), dtype=np.float64)
        a = self.caps.copy()
        b = np.asarray(demand, dtype=np.float64).copy()
        remaining = int(np.count_nonzero(b > 0.0))

        if remaining > 0:
            for flat in self.order:
                if remaining <= 0:
                    break
                i = flat // J
                j = flat - i * J
                ai = a[i]
                bj = b[j]
                if ai > 0.0 and bj > 0.0:
                    if ai <= bj:
                        x = ai
                        a[i] = 0.0
                        nb = bj - ai
                        if nb <= 0.0:
                            b[j] = 0.0
                            remaining -= 1
                        else:
                            b[j] = nb
                    else:
                        x = bj
                        b[j] = 0.0
                        remaining -= 1
                        a[i] = ai - bj
                    X[i, j] += x

        if remaining > 0:
            return None

        cost = float(np.sum(self.q_open * X[:, :J])) if J > 0 else 0.0
        if not math.isfinite(cost):
            return None
        return cost, X

    def _solve_internal(self, demand, need_dual=False, want_flow=False):
        m = self.m
        J = self.J
        n = self.n
        I = self.I  # noqa: E741

        if m <= 0:
            return None

        demand_arr = np.asarray(demand, dtype=np.float64)
        sumdem = float(np.sum(demand_arr))
        if sumdem <= 0.0:
            X = np.zeros((m, n), dtype=np.float64)
            if need_dual:
                alpha = self.qmin_j.copy()
                beta = np.zeros(I, dtype=np.float64)
                A = 0.0
                return 0.0, X if want_flow else None, A, beta
            return 0.0, X if want_flow else None, 0.0, None

        caps_work = self.caps
        sumcap = float(np.sum(caps_work))

        if sumdem > sumcap:
            diff = sumdem - sumcap
            if diff <= 1.0e-7 * max(1.0, sumcap):
                caps_work = self.caps.copy()
                idx_max = int(np.argmax(caps_work))
                caps_work[idx_max] += diff
                sumcap = sumdem
            else:
                return None

        slack = sumcap - sumdem
        if slack < 0.0:
            slack = 0.0

        init = self._initial_greedy(demand_arr, caps_work)
        if init is None:
            return None

        X, is_basic, edges = init

        row_adj = [[] for _ in range(m)]
        col_adj = [[] for _ in range(n)]
        for i, j in edges:
            row_adj[i].append(j)
            col_adj[j].append(i)

        total_nodes = m + n
        max_iter = max(500, min(3000, 40 * total_nodes))

        bland = False
        degenerate_count = 0
        u_list = None
        v_list = None

        for iteration in range(max_iter):
            # Compute dual potentials from the current basis tree.
            u_list = [0.0] * m
            v_list = [0.0] * n
            parent = [-1] * total_nodes
            depth = [0] * total_nodes
            visited = [False] * total_nodes
            visited[0] = True
            stack = [0]

            while stack:
                node = stack.pop()
                if node < m:
                    ui = u_list[node]
                    for jj in row_adj[node]:
                        cn = m + jj
                        if not visited[cn]:
                            v_list[jj] = self.Clist[node][jj] - ui
                            visited[cn] = True
                            parent[cn] = node
                            depth[cn] = depth[node] + 1
                            stack.append(cn)
                else:
                    jj = node - m
                    vj = v_list[jj]
                    for ii in col_adj[jj]:
                        if not visited[ii]:
                            u_list[ii] = self.Clist[ii][jj] - vj
                            visited[ii] = True
                            parent[ii] = node
                            depth[ii] = depth[node] + 1
                            stack.append(ii)

            if not all(visited):
                return None

            u_arr = np.asarray(u_list, dtype=np.float64)
            v_arr = np.asarray(v_list, dtype=np.float64)
            rc = self.C - u_arr[:, None] - v_arr[None, :]
            rc[is_basic] = 1.0e100

            if bland:
                neg = np.flatnonzero(rc < -self.rc_tol)
                if neg.size == 0:
                    break
                flat = int(neg[0])
            else:
                flat = int(np.argmin(rc))
                if float(rc.flat[flat]) >= -self.rc_tol:
                    break

            if iteration >= max_iter - 1:
                break

            ei = flat // n
            ej = flat - ei * n

            # Path in the basis tree from row ei to column ej.
            a_node = ei
            b_node = m + ej
            path_a = []
            path_b = []

            while depth[a_node] > depth[b_node]:
                path_a.append(a_node)
                a_node = parent[a_node]
            while depth[b_node] > depth[a_node]:
                path_b.append(b_node)
                b_node = parent[b_node]
            while a_node != b_node:
                path_a.append(a_node)
                path_b.append(b_node)
                a_node = parent[a_node]
                b_node = parent[b_node]

            lca = a_node
            nodes = path_a + [lca] + path_b[::-1]
            if len(nodes) < 2:
                break

            pcells = []
            prev = nodes[0]
            for nxt in nodes[1:]:
                if prev < m:
                    rr = prev
                    cc = nxt - m
                else:
                    rr = nxt
                    cc = prev - m
                if rr < 0 or rr >= m or cc < 0 or cc >= n:
                    return None
                pcells.append((rr, cc))
                prev = nxt

            if len(pcells) < 1:
                break

            theta = float("inf")
            leave_idx = -1
            leave_flat = 10**18

            for eidx in range(0, len(pcells), 2):
                rr, cc = pcells[eidx]
                val = float(X[rr, cc])
                if val < 0.0 and val > -1.0e-9:
                    val = 0.0
                cell_flat = rr * n + cc
                if val < theta - self.flow_tie:
                    theta = val
                    leave_idx = eidx
                    leave_flat = cell_flat
                elif abs(val - theta) <= self.flow_tie and bland:
                    if cell_flat < leave_flat:
                        leave_idx = eidx
                        leave_flat = cell_flat

            if leave_idx < 0:
                break
            if theta < -1.0e-6:
                return None
            if theta < 0.0:
                theta = 0.0

            X[ei, ej] += theta
            for eidx, (rr, cc) in enumerate(pcells):
                if (eidx & 1) == 0:
                    nv = X[rr, cc] - theta
                    if nv < 0.0 and nv > -1.0e-8:
                        nv = 0.0
                    X[rr, cc] = nv
                else:
                    X[rr, cc] += theta

            lr, lc = pcells[leave_idx]
            X[lr, lc] = 0.0

            try:
                row_adj[lr].remove(lc)
                col_adj[lc].remove(lr)
            except ValueError:
                return None

            X[ei, ej] = max(0.0, X[ei, ej])
            is_basic[lr, lc] = False
            is_basic[ei, ej] = True
            row_adj[ei].append(ej)
            col_adj[ej].append(ei)

            if theta <= self.flow_tie:
                degenerate_count += 1
            else:
                degenerate_count = 0

            if degenerate_count >= 25 or iteration >= 500:
                bland = True

        if u_list is None or v_list is None:
            return None

        np.maximum(X, 0.0, out=X)
        if J > 0:
            cost = float(np.sum(self.q_open * X[:, :J]))
        else:
            cost = 0.0
        if not math.isfinite(cost):
            return None

        if not need_dual:
            return cost, X if want_flow else None, 0.0, None

        v_dummy = float(v_list[J])
        alpha = np.asarray(v_list[:J], dtype=np.float64) - v_dummy

        # Zero-demand customers do not affect the dual objective; make them
        # as non-restrictive as possible.
        if J > 0:
            for j in range(J):
                if demand_arr[j] <= 0.0:
                    alpha[j] = float(self.qmin_j[j])

        beta = np.zeros(I, dtype=np.float64)
        for r, fac in enumerate(self.open_idx):
            bval = -(float(u_list[r]) + v_dummy)
            if bval > 0.0 and math.isfinite(bval):
                beta[fac] = bval

        if J > 0:
            viol = np.max(alpha[None, :] - self.q_all, axis=1)
            viol = np.maximum(viol, 0.0)
            beta = np.maximum(beta, viol)

        beta = np.where(np.isfinite(beta) & (beta > 0.0), beta, 0.0)
        A = float(np.dot(demand_arr, alpha)) if J > 0 else 0.0
        if not math.isfinite(A):
            return None

        return cost, X if want_flow else None, A, beta

    def solve(self, demand, need_dual=False, want_flow=False):
        try:
            res = self._solve_internal(demand, need_dual=need_dual, want_flow=want_flow)
            if res is not None:
                return res
        except Exception:
            pass

        # Robust feasible fallback.
        g = self.solve_greedy(demand)
        if g is None:
            return None
        cost, X = g
        if need_dual:
            demand_arr = np.asarray(demand, dtype=np.float64)
            alpha = self.qmin_j.copy()
            beta = np.zeros(self.I, dtype=np.float64)
            # Repair beta for facilities with lower direct costs than alpha.
            if self.J > 0:
                viol = np.max(alpha[None, :] - self.q_all, axis=1)
                beta = np.maximum(viol, 0.0)
                beta = np.where(np.isfinite(beta) & (beta > 0.0), beta, 0.0)
            A = float(np.dot(demand_arr, alpha)) if self.J > 0 else 0.0
            return cost, X if want_flow else None, A, beta
        return cost, X if want_flow else None, 0.0, None


def repair_flow(F, caps_open, demand):
    """
    Ensure row capacities are respected and customer demands are met.
    Fast path handles the usual case where the transportation solution is
    already accurate to floating-point precision.
    """
    m = F.shape[0]
    J = F.shape[1]
    np.maximum(F, 0.0, out=F)

    row_s = F.sum(axis=1)
    col_s = F.sum(axis=0)
    tol = 1.0e-8
    row_ok = bool(np.all(row_s <= caps_open + tol))
    col_ok = bool(np.all(col_s >= demand - tol))
    if row_ok and col_ok:
        return F

    # First remove row-capacity excesses.
    for r in range(m):
        ex = float(row_s[r] - caps_open[r])
        guard = 0
        while ex > 1.0e-14 and guard <= J + 2:
            guard += 1
            j = int(np.argmax(F[r]))
            v = float(F[r, j])
            if v <= 0.0:
                break
            dec = v if v < ex else ex
            F[r, j] = v - dec
            if F[r, j] < 1.0e-15:
                F[r, j] = 0.0
            row_s[r] -= dec
            col_s[j] -= dec
            ex -= dec

    # Remove column oversupply (not required for feasibility, but improves objective).
    for j in range(J):
        ex = float(col_s[j] - demand[j])
        guard = 0
        while ex > 1.0e-14 and guard <= m + 2:
            guard += 1
            i = int(np.argmax(F[:, j]))
            v = float(F[i, j])
            if v <= 0.0:
                break
            dec = v if v < ex else ex
            F[i, j] = v - dec
            if F[i, j] < 1.0e-15:
                F[i, j] = 0.0
            row_s[i] -= dec
            col_s[j] -= dec
            ex -= dec

    # Fill any customer demand deficits from remaining row capacity.
    for j in range(J):
        need = float(demand[j] - col_s[j])
        guard = 0
        while need > 1.0e-14 and guard <= m + 2:
            guard += 1
            residual = caps_open - row_s
            i = int(np.argmax(residual))
            res_i = float(residual[i])
            if res_i <= 1.0e-13:
                break
            add = res_i if res_i < need else need
            F[i, j] += add
            row_s[i] += add
            col_s[j] += add
            need -= add

    F[F < 0.0] = 0.0
    return F


def cut_terms(A, beta, caps, I):  # noqa: E741
    """
    Construct the Benders row theta_k + sum_i (s_i beta_i) x_i >= A.
    Very small positive coefficients are dropped while lowering A by their
    sum, which preserves global validity for x in [0,1].
    """
    try:
        Aadj = float(A)
    except Exception:
        return None
    if not math.isfinite(Aadj):
        return None

    coeffs = []
    if beta is None:
        return Aadj, coeffs

    for i in range(I):
        try:
            b = float(beta[i])
        except Exception:
            return None
        if not math.isfinite(b):
            return None
        if b < 0.0:
            b = 0.0
        a = float(caps[i]) * b
        if not math.isfinite(a):
            return None
        if a > 1.0e-12:
            coeffs.append((i, a))
        elif a > 0.0:
            Aadj -= a
    return Aadj, coeffs


class MasterModel:
    def __init__(self, I, K, open_cost, caps, probs, theta_lb, cap_req):  # noqa: E741
        if highspy is None:
            raise RuntimeError("highspy unavailable")
        self.I = int(I)  # noqa: E741
        self.K = int(K)
        self.caps = np.asarray(caps, dtype=np.float64)
        self.num_vars = self.I + self.K
        self.INF = HIGHS_INF
        self.max_cuts = min(9000, max(2500, 5 * self.K))
        self.num_cuts = 0

        h = highspy.Highs()
        self.h = h

        for opt, val in (
            ("output_flag", False),
            ("threads", 2),
            ("mip_rel_gap", 1.0e-5),
        ):
            try:
                h.setOptionValue(opt, val)
            except Exception:
                pass

        lb = np.zeros(self.num_vars, dtype=np.float64)
        ub = np.full(self.num_vars, self.INF, dtype=np.float64)
        ub[: self.I] = 1.0
        lb[self.I :] = np.asarray(theta_lb, dtype=np.float64)

        try:
            h.addVars(self.num_vars, lb, ub)
        except Exception:
            # Very old highspy compatibility fallback.
            for idx in range(self.num_vars):
                h.addVar(float(lb[idx]), float(ub[idx]))

        costs = np.concatenate(
            [
                np.asarray(open_cost, dtype=np.float64),
                np.asarray(probs, dtype=np.float64),
            ]
        )
        idx_all = np.arange(self.num_vars, dtype=np.int32)
        try:
            h.changeColsCost(self.num_vars, idx_all, costs)
        except Exception:
            for i, c in enumerate(costs):
                h.changeColCost(i, float(c))

        for i in range(self.I):
            try:
                h.changeColIntegrality(i, highspy.HighsVarType.kInteger)
            except Exception:
                pass

        # Capacity cover constraint.
        idx_cap = np.arange(self.I, dtype=np.int32)
        h.addRow(
            float(cap_req),
            float(self.INF),
            self.I,
            idx_cap,
            np.asarray(self.caps, dtype=np.float64),
        )

    def add_cut_terms(self, k, Aadj, coeffs):
        if self.num_cuts >= self.max_cuts:
            return False
        inds = [self.I + int(k)]
        vals = [1.0]
        for i, a in coeffs:
            if a > 0.0:
                inds.append(int(i))
                vals.append(float(a))
        try:
            self.h.addRow(
                float(Aadj),
                float(self.INF),
                len(inds),
                np.asarray(inds, dtype=np.int32),
                np.asarray(vals, dtype=np.float64),
            )
            self.num_cuts += 1
            return True
        except Exception:
            return False

    def run(self, time_limit):
        try:
            self.h.setOptionValue("time_limit", float(max(0.02, time_limit)))
        except Exception:
            pass
        try:
            self.h.run()
        except Exception:
            return None

        try:
            sol = self.h.getSolution()
            cv = getattr(sol, "col_value", None)
            if cv is None:
                return None
            col = np.asarray(cv, dtype=np.float64)
            if col.size < self.num_vars:
                return None
            if not np.all(np.isfinite(col[: self.num_vars])):
                return None
        except Exception:
            return None

        xraw = col[: self.I]
        theta = col[self.I : self.I + self.K]

        obj = None
        lb = None
        status = ""
        try:
            info = self.h.getInfo()
            oval = getattr(info, "objective_function_value", None)
            if oval is not None and math.isfinite(float(oval)):
                obj = float(oval)
            db = getattr(info, "mip_dual_bound", None)
            if db is not None and math.isfinite(float(db)):
                lb = float(db)
        except Exception:
            pass

        try:
            status = str(self.h.getModelStatus())
        except Exception:
            status = ""

        if lb is None and "Optimal" in status and obj is not None:
            lb = obj

        return xraw, theta, obj, lb, status


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    T = float(time_limit_s)
    usable_deadline = t0 + max(0.8, min(T - 1.5, 0.88 * T))

    facilities = instance.get("facilities", [])
    customers = instance.get("customers", [])
    scenarios = instance.get("scenarios", [])

    I = len(facilities)  # noqa: E741
    J = len(customers)
    K = len(scenarios)

    open_cost = np.asarray([float(f["opening_cost"]) for f in facilities], dtype=np.float64)
    caps = np.asarray([float(f["capacity"]) for f in facilities], dtype=np.float64)
    q = np.asarray(instance["transportation_costs"], dtype=np.float64)
    if q.ndim != 2:
        q = q.reshape(I, J)
    if q.shape[0] != I or q.shape[1] != J:
        q = q[:I, :J]

    if K > 0:
        probs = np.asarray([float(s.get("probability", 1.0 / K)) for s in scenarios], dtype=np.float64)
        demands = np.asarray([s["demands"] for s in scenarios], dtype=np.float64)
        if demands.ndim == 1:
            demands = demands.reshape(K, J)
    else:
        probs = np.zeros(0, dtype=np.float64)
        demands = np.zeros((0, J), dtype=np.float64)

    Dk = demands.sum(axis=1) if K > 0 else np.zeros(0, dtype=np.float64)
    Dmax = float(np.max(Dk)) if K > 0 else 0.0

    total_cap = float(caps.sum()) if I > 0 else 0.0
    slack_total = max(0.0, total_cap - Dmax)
    cap_margin = 1.0e-5 if slack_total > 1.0e-4 else 0.0
    cap_target = min(total_cap, Dmax + cap_margin)

    # Strong valid uncapacitated lower bound per scenario.
    if I > 0 and J > 0:
        pos_mask = caps > 1.0e-12
        if np.any(pos_mask):
            qmin_j = q[pos_mask, :].min(axis=0)
        else:
            qmin_j = q.min(axis=0)
    else:
        qmin_j = np.zeros(J, dtype=np.float64)

    if K > 0 and J > 0:
        LBk = demands @ qmin_j
    else:
        LBk = np.zeros(K, dtype=np.float64)
    LBk = np.maximum(LBk, 0.0)

    oracle_cache = {}

    def get_oracle(open_tuple):
        key = tuple(int(i) for i in open_tuple)
        orc = oracle_cache.get(key)
        if orc is None:
            orc = TransportOracle(key, caps, q)
            oracle_cache[key] = orc
        return orc

    # Expected customer demand used for heuristic benefits.
    p_sum_all = float(np.sum(probs)) if K > 0 else 0.0
    if K > 0 and p_sum_all > 0.0:
        mean_d = np.dot(probs / p_sum_all, demands)
    elif K > 0:
        mean_d = demands.mean(axis=0)
    else:
        mean_d = np.zeros(J, dtype=np.float64)

    def opening_sum(open_tuple):
        return float(sum(open_cost[i] for i in open_tuple))

    def ensure_capacity(open_tuple):
        sset = set(int(i) for i in open_tuple if 0 <= int(i) < I)
        capsum = float(sum(caps[i] for i in sset))

        while (len(sset) == 0) or (capsum < cap_target - 1.0e-12):
            need = max(0.0, cap_target - capsum)
            best_i = -1
            best_score = float("inf")
            for i in range(I):
                if i in sset:
                    continue
                if len(sset) == 0 and need <= 0.0:
                    score = float(open_cost[i])
                elif need > 0.0:
                    useful = min(float(caps[i]), need) if caps[i] > 0.0 else 0.0
                    if useful <= 1.0e-15:
                        score = float(open_cost[i] + 1.0e12)
                    else:
                        score = float(open_cost[i]) / useful
                else:
                    score = float(open_cost[i])
                if score < best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                break
            sset.add(best_i)
            capsum += float(caps[best_i])

        return tuple(sorted(sset))

    # Stratified pilot scenarios.
    if K <= 30:
        pilot_idx = list(range(K))
    elif K > 0:
        order_D = np.argsort(-Dk)
        m_pilot = 24
        ranks = np.linspace(0, K - 1, m_pilot).round().astype(int)
        seen_p = set()
        pilot_idx = []
        for r in ranks:
            k = int(order_D[int(r)])
            if k not in seen_p:
                seen_p.add(k)
                pilot_idx.append(k)
        ktop = int(order_D[0])
        if ktop not in seen_p:
            pilot_idx.append(ktop)
    else:
        pilot_idx = []

    def eval_on_indices(open_tuple, idxs, end_time=None):
        if len(open_tuple) == 0:
            return None
        orc = get_oracle(open_tuple)
        weighted = 0.0
        psum = 0.0
        unweighted_sum = 0.0
        unweighted_n = 0

        for kk in idxs:
            if end_time is not None and time.monotonic() > end_time:
                return None
            res = orc.solve(demands[kk], need_dual=False, want_flow=False)
            if res is None:
                return None
            c = float(res[0])
            if not math.isfinite(c):
                return None
            pk = float(probs[kk]) if K > 0 else 1.0
            if pk > 0.0:
                weighted += pk * c
                psum += pk
            unweighted_sum += c
            unweighted_n += 1

        if unweighted_n == 0:
            return None
        if psum > 0.0:
            exp_trans = weighted / psum
        else:
            exp_trans = unweighted_sum / unweighted_n
        return opening_sum(open_tuple) + float(exp_trans)

    # ------------------------------------------------------------------
    # Phase 1: construct and screen several feasible facility sets.
    # ------------------------------------------------------------------
    pilot_phase_end = min(usable_deadline - 2.0, t0 + min(8.0, max(2.0, 0.12 * T)))

    cand_sets = []
    cand_seen = set()

    def add_candidate_from_order(order_vec):
        selected = []
        capsum = 0.0
        for ii in order_vec:
            ii = int(ii)
            if (capsum >= cap_target - 1.0e-12) and len(selected) > 0:
                break
            selected.append(ii)
            capsum += float(caps[ii])
        if len(selected) == 0 and I > 0:
            selected.append(int(order_vec[0]) if len(order_vec) > 0 else 0)
        tup = tuple(sorted(set(selected)))
        tup = ensure_capacity(tup)
        if tup not in cand_seen:
            cand_seen.add(tup)
            cand_sets.append(tup)

    if I > 0:
        eps_cap = 1.0e-9
        add_candidate_from_order(np.argsort(open_cost / np.maximum(caps, eps_cap)))
        add_candidate_from_order(np.argsort(-caps))
        add_candidate_from_order(np.argsort(open_cost))

        # Transport-aware greedy variants.
        base_cur = q.max(axis=0) if J > 0 else np.zeros(0, dtype=np.float64)

        def gains_for(curdist):
            if I == 0 or J == 0:
                return np.zeros(I, dtype=np.float64)
            diff = curdist[None, :] - q
            np.maximum(diff, 0.0, out=diff)
            return diff.dot(mean_d)

        base_f = float(np.median(open_cost)) if I > 0 else 1.0
        if not math.isfinite(base_f) or abs(base_f) < 1.0e-9:
            base_f = 1.0
        g_scale = float(np.mean(gains_for(base_cur))) if I > 0 and J > 0 else 1.0
        if not math.isfinite(g_scale) or abs(g_scale) < 1.0e-9:
            g_scale = 1.0

        for lam in (0.0, 0.25, 0.75, 1.5, 3.0):
            w = float(lam * base_f / g_scale) if lam > 0.0 else 0.0
            selected = []
            selected_mask = np.zeros(I, dtype=bool)
            capsum = 0.0
            curdist = base_cur.copy()

            while (capsum < cap_target - 1.0e-12 or len(selected) == 0) and len(selected) < I:
                gvec = gains_for(curdist)
                denom = np.maximum(caps, 1.0e-9)
                scores = (open_cost - w * gvec) / denom
                scores[selected_mask] = float("inf")
                ii = int(np.argmin(scores))
                if not math.isfinite(float(scores[ii])):
                    break
                selected.append(ii)
                selected_mask[ii] = True
                capsum += float(caps[ii])
                if J > 0:
                    curdist = np.minimum(curdist, q[ii, :])

            # If transport savings justify extra facilities, add them too.
            if w > 0.0:
                while len(selected) < I:
                    gvec = gains_for(curdist)
                    net = open_cost - w * gvec
                    net[selected_mask] = float("inf")
                    ii = int(np.argmin(net))
                    if not math.isfinite(float(net[ii])) or float(net[ii]) >= -1.0e-9:
                        break
                    selected.append(ii)
                    selected_mask[ii] = True
                    capsum += float(caps[ii])
                    if J > 0:
                        curdist = np.minimum(curdist, q[ii, :])

            tup = tuple(sorted(set(selected)))
            tup = ensure_capacity(tup)
            if tup not in cand_seen:
                cand_seen.add(tup)
                cand_sets.append(tup)

        all_open = ensure_capacity(tuple(range(I)))
        if all_open not in cand_seen:
            cand_seen.add(all_open)
            cand_sets.append(all_open)

        if Dmax <= 0.0:
            cheapest = ensure_capacity((int(np.argmin(open_cost)),))
            if cheapest not in cand_seen:
                cand_sets.append(cheapest)

    if len(cand_sets) == 0:
        cand_sets = [ensure_capacity(tuple(range(I)))]

    best_pilot_obj = float("inf")
    best_pilot_open = cand_sets[0]

    pilot_solve_count = 0
    pilot_solve_time = 0.0

    for cand in cand_sets:
        if time.monotonic() > pilot_phase_end and math.isfinite(best_pilot_obj):
            break
        tb = time.monotonic()
        val = eval_on_indices(cand, pilot_idx, end_time=pilot_phase_end)
        elapsed = time.monotonic() - tb
        if val is not None:
            pilot_solve_time += elapsed
            pilot_solve_count += max(1, len(pilot_idx))
            if val < best_pilot_obj:
                best_pilot_obj = val
                best_pilot_open = cand

    if pilot_solve_count > 0:
        per_scen_est = max(1.0e-5, pilot_solve_time / float(pilot_solve_count))
    else:
        per_scen_est = 1.0e-3

    pack_reserve = max(1.5, 1.0 + 0.001 * max(1, K))
    search_end = usable_deadline - pack_reserve

    # ------------------------------------------------------------------
    # Full all-scenario evaluation helper (also emits valid scenario cuts).
    # ------------------------------------------------------------------
    cut_count = np.zeros(K, dtype=np.int32)

    def maybe_add_cut(master, k, A, beta, theta_k, xmaster):
        if master is None:
            return False
        if K > 0 and probs[k] <= 0.0:
            return False
        terms = cut_terms(A, beta, caps, I)
        if terms is None:
            return False
        Aadj, coeffs = terms
        lhs = float(theta_k)
        if not math.isfinite(lhs):
            return False
        for ii, aa in coeffs:
            if xmaster[ii] > 0:
                lhs += aa
        tol = 1.0e-8 * max(1.0, abs(Aadj), abs(lhs))
        if lhs < Aadj - tol:
            ok = master.add_cut_terms(k, Aadj, coeffs)
            if ok:
                cut_count[k] += 1
            return ok
        return False

    def run_full(
        open_tuple,
        need_cuts=False,
        master=None,
        theta_vals=None,
        xmaster=None,
        abort_time=None,
        allow_emergency_greedy=False,
    ):
        orc = get_oracle(open_tuple)
        raw_flows = [None] * K
        exp_transport = 0.0
        collected_cuts = [] if (need_cuts and master is None) else None
        cuts_added = 0
        force_greedy = False

        if allow_emergency_greedy:
            simplex_cutoff = usable_deadline - max(3.0, 0.001 * max(1, K) + 1.0)
        else:
            simplex_cutoff = None

        for kk in range(K):
            if (kk & 3) == 0:
                now = time.monotonic()
                if abort_time is not None and now > abort_time:
                    return None
                if simplex_cutoff is not None and now > simplex_cutoff:
                    force_greedy = True

            used_greedy = False
            if force_greedy:
                g = orc.solve_greedy(demands[kk])
                if g is None:
                    return None
                cost, X = g
                A = 0.0
                beta = None
                used_greedy = True
            else:
                res = orc.solve(
                    demands[kk],
                    need_dual=bool(need_cuts),
                    want_flow=True,
                )
                if res is None:
                    g = orc.solve_greedy(demands[kk])
                    if g is None:
                        return None
                    cost, X = g
                    A = 0.0
                    beta = None
                    used_greedy = True
                else:
                    cost, X, A, beta = res

            cval = float(cost)
            if not math.isfinite(cval):
                return None
            if K > 0:
                exp_transport += float(probs[kk]) * cval

            if X is None:
                return None
            sub = X[:, :J] if J > 0 else np.zeros((orc.m, 0), dtype=np.float64)
            if J > 0:
                rr, cc = np.nonzero(sub > 0.0)
                if rr.size > 0:
                    raw_flows[kk] = [(int(r), int(c), float(sub[r, c])) for r, c in zip(rr, cc)]
                else:
                    raw_flows[kk] = []
            else:
                raw_flows[kk] = []

            if need_cuts and not used_greedy and beta is not None:
                if master is not None:
                    if theta_vals is not None and xmaster is not None:
                        if maybe_add_cut(master, kk, A, beta, theta_vals[kk], xmaster):
                            cuts_added += 1
                else:
                    collected_cuts.append((kk, float(A), np.asarray(beta, dtype=np.float64).copy()))

            if abort_time is not None and (kk & 7) == 7:
                if time.monotonic() > abort_time:
                    return None

        obj = opening_sum(open_tuple) + exp_transport
        if not math.isfinite(obj):
            return None
        return obj, raw_flows, collected_cuts, cuts_added

    # ------------------------------------------------------------------
    # Initial exact evaluation, ensuring a stored all-scenario incumbent.
    # ------------------------------------------------------------------
    best_open = best_pilot_open
    best_obj = float("inf")
    best_raw = None

    init_start = time.monotonic()
    init_res = run_full(
        best_open,
        need_cuts=True,
        master=None,
        theta_vals=None,
        xmaster=None,
        abort_time=None,
        allow_emergency_greedy=True,
    )
    init_elapsed = time.monotonic() - init_start

    initial_cuts = []
    if init_res is not None:
        obj0, raw0, cuts0, _ = init_res
        best_obj = obj0
        best_raw = raw0
        initial_cuts = cuts0 if cuts0 is not None else []
        per_scen_est = max(per_scen_est, init_elapsed / float(max(1, K)))
    else:
        # Emergency direct greedy flows for the pilot-best facility set.
        orc = get_oracle(best_open)
        raw0 = [None] * K
        exp_t = 0.0
        ok = True
        for kk in range(K):
            g = orc.solve_greedy(demands[kk])
            if g is None:
                ok = False
                break
            cost, X = g
            exp_t += float(probs[kk]) * float(cost)
            sub = X[:, :J] if J > 0 else np.zeros((orc.m, 0), dtype=np.float64)
            rr, cc = np.nonzero(sub > 0.0)
            raw0[kk] = [(int(r), int(c), float(sub[r, c])) for r, c in zip(rr, cc)]
        if ok:
            best_obj = opening_sum(best_open) + exp_t
            best_raw = raw0
        else:
            best_open = ensure_capacity(tuple(range(I)))
            orc = get_oracle(best_open)
            raw0 = [None] * K
            exp_t = 0.0
            for kk in range(K):
                g = orc.solve_greedy(demands[kk])
                if g is None:
                    raw0[kk] = []
                    continue
                cost, X = g
                exp_t += float(probs[kk]) * float(cost)
                sub = X[:, :J] if J > 0 else np.zeros((orc.m, 0), dtype=np.float64)
                rr, cc = np.nonzero(sub > 0.0)
                raw0[kk] = [(int(r), int(c), float(sub[r, c])) for r, c in zip(rr, cc)]
            best_obj = opening_sum(best_open) + exp_t
            best_raw = raw0

    # Free large initial cut storage after master gets seeded below.

    # ------------------------------------------------------------------
    # Phase 2/3: L-shaped Benders with lazy scenario multicuts.
    # ------------------------------------------------------------------
    usable_duration = max(1.0, usable_deadline - t0)
    master_time_cap = 0.38 * usable_duration
    benders_phase_end = min(search_end, t0 + 0.62 * usable_duration)

    global_lb = -float("inf")

    if time.monotonic() < benders_phase_end and highspy is not None:
        try:
            master = MasterModel(I, K, open_cost, caps, probs, LBk, cap_target)

            # Seed with cuts obtained from the initial all-scenario solve.
            seed_count = 0
            for kk, A, beta in initial_cuts:
                if K > 0 and probs[kk] <= 0.0:
                    continue
                terms = cut_terms(A, beta, caps, I)
                if terms is None:
                    continue
                Aadj, coeffs = terms
                if Aadj > float(LBk[kk]) + 1.0e-8 * max(1.0, abs(float(LBk[kk]))):
                    if master.add_cut_terms(kk, Aadj, coeffs):
                        cut_count[kk] += 1
                        seed_count += 1
                if seed_count >= master.max_cuts:
                    break
        except Exception:
            master = None
    else:
        master = None

    initial_cuts = []

    if master is not None:
        order_D = np.argsort(-Dk) if K > 0 else np.zeros(0, dtype=np.int32)
        cursor = 0
        master_spent = 0.0
        full_iters_done = 0
        stall_count = 0
        iteration_index = 0

        while True:
            now = time.monotonic()
            if now >= benders_phase_end:
                break
            if master_spent >= master_time_cap:
                break

            tl = min(
                2.0,
                max(0.05, benders_phase_end - now),
                max(0.05, master_time_cap - master_spent),
            )
            tms = time.monotonic()
            out = master.run(tl)
            master_spent += time.monotonic() - tms
            if out is None:
                break

            xraw, theta_vals, master_obj, lb_val, status = out
            if lb_val is not None and math.isfinite(float(lb_val)):
                if float(lb_val) > global_lb:
                    global_lb = float(lb_val)

            if xraw is None or theta_vals is None:
                break
            if len(xraw) < I or len(theta_vals) < K:
                break

            xmaster = np.where(np.asarray(xraw) > 0.5, 1, 0).astype(np.int32)
            open_master = tuple(int(i) for i in np.flatnonzero(xmaster))
            xfeas = ensure_capacity(open_master)

            remaining_phase = benders_phase_end - time.monotonic()
            if remaining_phase <= 0.0:
                break

            full_dual_est = max(0.02, K * per_scen_est * 1.30)
            do_full = full_iters_done < 12 and full_dual_est < remaining_phase * 0.65

            cuts_added_this = 0

            if do_full:
                res_full = run_full(
                    xfeas,
                    need_cuts=True,
                    master=master,
                    theta_vals=theta_vals,
                    xmaster=xmaster,
                    abort_time=benders_phase_end,
                    allow_emergency_greedy=False,
                )
                if res_full is not None:
                    full_iters_done += 1
                    cand_obj, cand_raw, _, added = res_full
                    cuts_added_this += int(added)
                    if cand_obj + 1.0e-9 < best_obj:
                        best_obj = float(cand_obj)
                        best_open = xfeas
                        best_raw = cand_raw
            else:
                if K > 0:
                    batch_budget = min(2.0, max(0.2, remaining_phase * 0.20))
                    per_dual = max(1.0e-5, per_scen_est * 1.25)
                    B = int(batch_budget / per_dual)
                    B = max(20, min(600, B, K))

                    batch = []
                    bset = set()

                    # Prefer scenarios that have never received a cut.
                    if K > 0 and np.any(cut_count == 0):
                        scan_limit = K
                        target_uncut = max(1, B // 2)
                        for tt in range(scan_limit):
                            if len(batch) >= target_uncut:
                                break
                            kk = int(order_D[(cursor + tt) % K])
                            if kk not in bset and cut_count[kk] == 0 and probs[kk] > 0.0:
                                bset.add(kk)
                                batch.append(kk)

                    # Round-robin coverage.
                    sc = 0
                    while len(batch) < B and sc < K * 2:
                        kk = int(order_D[(cursor + sc) % K])
                        sc += 1
                        if kk in bset:
                            continue
                        if K > 0 and probs[kk] <= 0.0:
                            continue
                        bset.add(kk)
                        batch.append(kk)

                    # Add a few currently expensive theta scenarios.
                    if K > 0 and len(batch) < B + 8:
                        try:
                            top_theta = np.argsort(-np.asarray(theta_vals[:K]))[:5]
                            for kk in top_theta:
                                kk = int(kk)
                                if kk not in bset and probs[kk] > 0.0:
                                    bset.add(kk)
                                    batch.append(kk)
                        except Exception:
                            pass

                    batch_start = time.monotonic()
                    orc = get_oracle(xfeas)
                    for kk in batch:
                        if time.monotonic() > benders_phase_end:
                            break
                        if time.monotonic() - batch_start > batch_budget * 1.6:
                            break
                        res = orc.solve(demands[kk], need_dual=True, want_flow=False)
                        if res is None:
                            continue
                        _, _, A, beta = res
                        if maybe_add_cut(master, kk, A, beta, theta_vals[kk], xmaster):
                            cuts_added_this += 1

                    if K > 0:
                        cursor = (cursor + max(1, B)) % K

            iteration_index += 1

            if math.isfinite(global_lb):
                gap = best_obj - global_lb
                tol_gap = max(1.0e-4 * max(1.0, abs(best_obj)), 1.0e-3)
                if gap <= tol_gap:
                    break

            if cuts_added_this == 0:
                stall_count += 1
                if stall_count >= 6:
                    break
            else:
                stall_count = 0

            if time.monotonic() >= benders_phase_end:
                break

    # ------------------------------------------------------------------
    # Phase 4: bounded local swap/close/add polish on a small probe set.
    # Use all-scenario validation before accepting any improvement.
    # ------------------------------------------------------------------
    try:
        now = time.monotonic()
        full_flow_est = max(0.02, K * per_scen_est * 1.05)

        if K > 0 and len(pilot_idx) > 0:
            if len(pilot_idx) <= 12:
                probe_idx = list(pilot_idx)
            else:
                step = max(1, len(pilot_idx) // 12)
                probe_idx = list(pilot_idx[::step])
                if len(probe_idx) < 8:
                    probe_idx = list(pilot_idx[:12])

        else:
            probe_idx = []

        polish_rounds = 0
        max_polish_rounds = 2

        while polish_rounds < max_polish_rounds and K > 0 and probe_idx:
            now = time.monotonic()
            remaining_to_deadline = usable_deadline - pack_reserve - now
            if remaining_to_deadline <= full_flow_est * 1.35 + 0.5:
                break

            probe_end = now + max(0.2, remaining_to_deadline - full_flow_est * 1.25)

            cur_open = best_open
            cur_probe = eval_on_indices(cur_open, probe_idx, end_time=probe_end)
            if cur_probe is None:
                break

            cur_set = set(cur_open)
            cur_cap = float(sum(caps[i] for i in cur_open))

            neighbor_candidates = []

            # 1-close moves.
            for i in list(cur_open):
                if time.monotonic() > probe_end:
                    break
                if len(cur_open) <= 1:
                    continue
                if cur_cap - float(caps[i]) < cap_target - 1.0e-9:
                    continue
                cand = tuple(sorted(j for j in cur_open if j != i))
                v = eval_on_indices(cand, probe_idx, end_time=probe_end)
                if v is not None and v < cur_probe - 1.0e-9 * max(1.0, abs(cur_probe)):
                    neighbor_candidates.append((v, cand))

            # 1-add moves.
            closed_now = [i for i in range(I) if i not in cur_set]
            for i in closed_now:
                if time.monotonic() > probe_end:
                    break
                cand = tuple(sorted(list(cur_open) + [i]))
                v = eval_on_indices(cand, probe_idx, end_time=probe_end)
                if v is not None and v < cur_probe - 1.0e-9 * max(1.0, abs(cur_probe)):
                    neighbor_candidates.append((v, cand))

            # Shortlisted 1-swap moves.
            if remaining_to_deadline > 0.0 and time.monotonic() < probe_end:
                close_rank = sorted(
                    list(cur_open),
                    key=lambda ii: (
                        float(open_cost[ii]) / max(float(caps[ii]), 1.0e-9),
                        float(open_cost[ii]),
                    ),
                    reverse=True,
                )[:8]

                if J > 0 and cur_open:
                    cur_dist = np.min(q[list(cur_open), :], axis=0)
                    diff = cur_dist[None, :] - q
                    np.maximum(diff, 0.0, out=diff)
                    benefit_all = diff.dot(mean_d)
                else:
                    benefit_all = np.zeros(I, dtype=np.float64)

                add_rank_a = sorted(
                    closed_now,
                    key=lambda ii: float(benefit_all[ii]) / (float(open_cost[ii]) + 1.0e-6),
                    reverse=True,
                )[:8]
                add_rank_b = sorted(closed_now, key=lambda ii: float(open_cost[ii]))[:4]
                add_rank = []
                seen_add = set()
                for ii in add_rank_a + add_rank_b:
                    if ii not in seen_add:
                        seen_add.add(ii)
                        add_rank.append(ii)

                for out_i in close_rank[:6]:
                    if time.monotonic() > probe_end:
                        break
                    for in_i in add_rank[:8]:
                        if time.monotonic() > probe_end:
                            break
                        if in_i == out_i:
                            continue
                        if cur_cap - float(caps[out_i]) + float(caps[in_i]) < cap_target - 1.0e-9:
                            continue
                        tmp = [j for j in cur_open if j != out_i]
                        tmp.append(in_i)
                        cand = tuple(sorted(tmp))
                        v = eval_on_indices(cand, probe_idx, end_time=probe_end)
                        if v is not None and v < cur_probe - 1.0e-9 * max(1.0, abs(cur_probe)):
                            neighbor_candidates.append((v, cand))

            if not neighbor_candidates:
                break

            neighbor_candidates.sort(key=lambda z: z[0])
            # Deduplicate and test a couple of the best candidates exactly.
            unified = []
            seen_nb = set()
            for vv, cc in neighbor_candidates:
                if cc not in seen_nb:
                    seen_nb.add(cc)
                    unified.append((vv, cc))

            improved_exact = False
            tested = 0
            for _, cand in unified[:3]:
                tested += 1
                now2 = time.monotonic()
                if now2 + full_flow_est * 1.10 >= usable_deadline - pack_reserve:
                    break
                res_full = run_full(
                    cand,
                    need_cuts=False,
                    master=None,
                    theta_vals=None,
                    xmaster=None,
                    abort_time=usable_deadline - pack_reserve,
                    allow_emergency_greedy=False,
                )
                if res_full is None:
                    continue
                cand_obj, cand_raw, _, _ = res_full
                if cand_obj + 1.0e-9 < best_obj:
                    best_obj = float(cand_obj)
                    best_open = cand
                    best_raw = cand_raw
                    improved_exact = True

            if not improved_exact:
                break
            polish_rounds += 1

    except Exception:
        pass

    # ------------------------------------------------------------------
    # Phase 5: final flow repair, output construction and exact objective.
    # ------------------------------------------------------------------
    if best_raw is None or len(best_open) == 0:
        best_open = ensure_capacity(tuple(range(I)))
        orc = get_oracle(best_open)
        best_raw = [None] * K
        for kk in range(K):
            g = orc.solve_greedy(demands[kk])
            if g is None:
                best_raw[kk] = []
            else:
                _, X = g
                sub = X[:, :J] if J > 0 else np.zeros((orc.m, 0), dtype=np.float64)
                rr, cc = np.nonzero(sub > 0.0)
                best_raw[kk] = [(int(r), int(c), float(sub[r, c])) for r, c in zip(rr, cc)]

    open_ids = [int(i) for i in best_open]
    m_final = len(open_ids)
    caps_final = np.asarray([caps[i] for i in open_ids], dtype=np.float64)
    open_set = set(open_ids)

    y_dict = {}
    expected_transport = 0.0

    for kk in range(K):
        F = np.zeros((m_final, J), dtype=np.float64)
        entries = best_raw[kk] if kk < len(best_raw) and best_raw[kk] is not None else []
        for r, c, val in entries:
            if 0 <= r < m_final and 0 <= c < J:
                F[r, c] += float(val)

        F = repair_flow(F, caps_final, demands[kk])

        scen_dict = {}
        trans_k = 0.0
        for r in range(m_final):
            fac_id = open_ids[r]
            row = F[r]
            if J > 0:
                cols = np.nonzero(row > 0.0)[0]
            else:
                cols = []
            if len(cols) == 0:
                continue
            row_dict = {}
            for jj in cols:
                j = int(jj)
                val = float(row[j])
                if not math.isfinite(val) or val <= 0.0:
                    continue
                row_dict[str(j)] = val
                trans_k += float(q[fac_id, j]) * val
            if row_dict:
                scen_dict[str(fac_id)] = row_dict

        y_dict[str(kk)] = scen_dict
        if K > 0:
            expected_transport += float(probs[kk]) * trans_k

    # Ensure y is nonempty even in a degenerate all-zero scenario set.
    if len(y_dict) == 0:
        y_dict["0"] = {}

    opening_total = float(sum(open_cost[i] for i in open_ids))
    objective_value = float(opening_total + expected_transport)
    if not math.isfinite(objective_value):
        objective_value = opening_total

    x_dict = {}
    for i in range(I):
        x_dict[str(i)] = 1 if i in open_set else 0

    return {
        "objective_value": objective_value,
        "open_facilities": sorted(int(i) for i in open_ids),
        "x": x_dict,
        "y": y_dict,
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
