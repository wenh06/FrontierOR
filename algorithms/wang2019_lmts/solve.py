import bisect
import contextlib
import heapq
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

sys.setrecursionlimit(100000)
INF = 10**60

# ----------------------------------------------------------------------
# Treap for cumulative passenger availability / queue-slack tracking
# ----------------------------------------------------------------------

_rng_state = 2463534242


def _next_prio():
    global _rng_state
    x = _rng_state
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= x >> 17
    x ^= (x << 5) & 0xFFFFFFFF
    _rng_state = x & 0xFFFFFFFF
    return _rng_state


class TNode:
    __slots__ = ("key", "qty", "val", "prio", "left", "right", "sumq", "minv", "lazy")

    def __init__(self, key, qty, val):
        self.key = key
        self.qty = qty
        self.val = val
        self.prio = _next_prio()
        self.left = None
        self.right = None
        self.sumq = qty
        self.minv = val
        self.lazy = 0


def _sumq(n):
    return n.sumq if n is not None else 0


def _minv(n):
    return n.minv if n is not None else INF


def _apply(n, delta):
    if n is not None and delta:
        n.val += delta
        n.minv += delta
        n.lazy += delta


def _push(n):
    if n is not None and n.lazy:
        d = n.lazy
        if n.left is not None:
            _apply(n.left, d)
        if n.right is not None:
            _apply(n.right, d)
        n.lazy = 0


def _pull(n):
    n.sumq = n.qty + _sumq(n.left) + _sumq(n.right)
    m = n.val
    if n.left is not None and n.left.minv < m:
        m = n.left.minv
    if n.right is not None and n.right.minv < m:
        m = n.right.minv
    n.minv = m


def _split(n, key):
    if n is None:
        return None, None
    _push(n)
    if n.key < key:
        a, b = _split(n.right, key)
        n.right = a
        _pull(n)
        return n, b
    else:
        a, b = _split(n.left, key)
        n.left = b
        _pull(n)
        return a, n


def _merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a.prio < b.prio:
        _push(a)
        a.right = _merge(a.right, b)
        _pull(a)
        return a
    else:
        _push(b)
        b.left = _merge(a, b.left)
        _pull(b)
        return b


def _prefix_sum_lt(root, key):
    res = 0
    n = root
    while n is not None:
        if n.key < key:
            res += _sumq(n.left) + n.qty
            n = n.right
        else:
            n = n.left
    return res


def _prefix_sum_le(root, key):
    res = 0
    n = root
    while n is not None:
        if n.key <= key:
            res += _sumq(n.left) + n.qty
            n = n.right
        else:
            n = n.left
    return res


def _query_qty(root, key):
    n = root
    while n is not None:
        if key == n.key:
            return n.qty
        elif key < n.key:
            n = n.left
        else:
            n = n.right
    return 0


def _query_min_ge(n, key):
    if n is None:
        return INF
    if n.key >= key:
        _push(n)
        ans = n.val
        if n.right is not None and n.right.minv < ans:
            ans = n.right.minv
        left_ans = _query_min_ge(n.left, key)
        if left_ans < ans:
            ans = left_ans
        return ans
    else:
        _push(n)
        return _query_min_ge(n.right, key)


def _rightmost_below(n, threshold):
    if n is None or n.minv >= threshold:
        return None
    _push(n)
    if n.right is not None and n.right.minv < threshold:
        r = _rightmost_below(n.right, threshold)
        if r is not None:
            return r
    if n.val < threshold:
        return n.key
    if n.left is not None and n.left.minv < threshold:
        return _rightmost_below(n.left, threshold)
    return None


# ----------------------------------------------------------------------
# Problem structures
# ----------------------------------------------------------------------


class Route:
    __slots__ = ("id", "stops", "rides", "dur", "dmap", "dem_stops", "cov", "avg_ride")

    def __init__(self, rid, stops, rides, dur, total_demand):
        self.id = rid
        self.stops = tuple(stops)
        self.rides = tuple(rides)
        self.dur = int(dur)
        self.dmap = {}
        dem = []
        for d, r in zip(stops, rides):
            if 0 <= d < len(total_demand) and total_demand[d] > 0:
                rd = int(r)
                self.dmap[d] = rd
                dem.append(d)
        self.dem_stops = tuple(dem)
        self.cov = 0
        if dem:
            self.avg_ride = sum(self.dmap[d] for d in dem) / len(dem)
        else:
            self.avg_ride = 0.0


class Trip:
    __slots__ = ("dep", "k", "board", "load", "ridecost", "vid")

    def __init__(self, dep, k, board, routes):
        self.dep = dep
        self.k = k
        self.board = board
        self.load = sum(board.values())
        rm = routes[k].dmap
        rc = 0
        for d, q in board.items():
            rc += q * rm[d]
        self.ridecost = rc
        self.vid = -1


class State:
    def __init__(self, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const, route_candidates):
        self.M = M
        self.C = C
        self.Ww = Ww
        self.Wr = Wr
        self.L = L
        self.J = J
        self.routes = routes
        self.arr_times = arr_times
        self.arr_cum = arr_cum
        self.total_demand = total_demand
        self.A_const = A_const
        self.route_candidates = route_candidates

        self.roots = [None] * J
        self.vehicles = [[] for _ in range(M)]
        self.empty = set(range(M))
        self.active = set()
        self.cover = [None] * J
        self.board_sets = [None] * J

        self.sum_dep_load = 0
        self.sum_ride = 0
        self.log = None

    def _arr_at(self, j, t):
        ts = self.arr_times[j]
        if not ts:
            return 0
        p = bisect.bisect_right(ts, t) - 1
        if p < 0:
            return 0
        return self.arr_cum[j][p]

    def _add_treap(self, j, t, q):
        root = self.roots[j]
        left, ge = _split(root, t)
        eq, right = _split(ge, t + 1)

        b_before = _sumq(left)
        exist = eq.qty if eq is not None else 0
        a_t = self._arr_at(j, t)

        if a_t - b_before < exist + q or _minv(right) < q:
            self.roots[j] = _merge(left, _merge(eq, right))
            return False

        _apply(right, -q)

        if eq is not None:
            eq.qty += q
            eq.val -= q
            eq.sumq = eq.qty
            eq.minv = eq.val
            eq.lazy = 0
            node = eq
        else:
            node = TNode(t, q, a_t - b_before - q)

        self.roots[j] = _merge(_merge(left, node), right)
        return True

    def _remove_treap(self, j, t, q):
        root = self.roots[j]
        left, ge = _split(root, t)
        eq, right = _split(ge, t + 1)

        if eq is None or eq.qty < q:
            self.roots[j] = _merge(left, _merge(eq, right))
            return False

        _apply(right, q)

        if eq.qty == q:
            self.roots[j] = _merge(left, right)
        else:
            eq.qty -= q
            eq.val += q
            eq.sumq = eq.qty
            eq.minv = eq.val
            eq.lazy = 0
            self.roots[j] = _merge(left, _merge(eq, right))
        return True

    def max_add_at(self, j, t):
        root = self.roots[j]
        b_before = _prefix_sum_lt(root, t)
        exist = _query_qty(root, t)
        a_t = self._arr_at(j, t)
        avail = a_t - b_before - exist
        future = _query_min_ge(root, t + 1)
        v = avail
        if future < v:
            v = future
        if v < 0:
            return 0
        return v

    def _earliest_queue_ge(self, j, root, start, q):
        ts = self.arr_times[j]
        if not ts:
            return INF
        cum = self.arr_cum[j]
        t = start if start > 0 else 0
        for _ in range(32):
            a_t = self._arr_at(j, t)
            b = _prefix_sum_le(root, t)
            if a_t - b >= q:
                return t
            target = b + q
            idx = bisect.bisect_left(cum, target)
            if idx >= len(cum):
                return INF
            nt = ts[idx]
            if nt <= t:
                return INF
            t = nt
        return INF

    def earliest_passenger_time(self, board):
        ans = 0
        for j, q in board.items():
            if q <= 0:
                continue
            root = self.roots[j]
            bad = _rightmost_below(root, q)
            start = 0 if bad is None else bad + 1
            if start < 0:
                start = 0
            t = self._earliest_queue_ge(j, root, start, q)
            if t > ans:
                ans = t
            if ans > self.L:
                return ans
        return ans

    def _find_pos(self, vid, dep):
        chain = self.vehicles[vid]
        lo = 0
        hi = len(chain)
        while lo < hi:
            mid = (lo + hi) >> 1
            if chain[mid].dep < dep:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _ensure_cover(self, j):
        s = self.cover[j]
        if s is None:
            s = set()
            self.cover[j] = s
        return s

    def _ensure_board_set(self, j):
        s = self.board_sets[j]
        if s is None:
            s = set()
            self.board_sets[j] = s
        return s

    def _add_raw(self, trip, vid):
        trip.vid = vid
        chain = self.vehicles[vid]
        pos = self._find_pos(vid, trip.dep)
        chain.insert(pos, trip)
        self.empty.discard(vid)
        self.active.add(trip)

        self.sum_dep_load += trip.dep * trip.load
        self.sum_ride += trip.ridecost

        route = self.routes[trip.k]
        for d in route.dem_stops:
            self._ensure_cover(d).add(trip)
        for d, q in trip.board.items():
            self._ensure_board_set(d).add(trip)
            if not self._add_treap(d, trip.dep, q):
                raise RuntimeError("treap insertion failed")

    def _remove_raw(self, trip):
        vid = trip.vid
        chain = self.vehicles[vid]
        pos = self._find_pos(vid, trip.dep)
        if pos < len(chain) and chain[pos] is trip:
            chain.pop(pos)
        else:
            chain.remove(trip)
        if not chain:
            self.empty.add(vid)

        self.active.discard(trip)
        self.sum_dep_load -= trip.dep * trip.load
        self.sum_ride -= trip.ridecost

        route = self.routes[trip.k]
        for d in route.dem_stops:
            s = self.cover[d]
            if s is not None:
                s.discard(trip)
        for d, q in trip.board.items():
            s = self.board_sets[d]
            if s is not None:
                s.discard(trip)
            if not self._remove_treap(d, trip.dep, q):
                raise RuntimeError("treap removal failed")

    def _change_raw(self, trip, j, delta):
        if delta == 0:
            return
        old = trip.board.get(j, 0)
        new = old + delta
        if new < 0:
            raise RuntimeError("negative board quantity")

        if delta > 0:
            if not self._add_treap(j, trip.dep, delta):
                raise RuntimeError("treap board addition failed")
            if old == 0:
                self._ensure_board_set(j).add(trip)
            trip.board[j] = new
        else:
            if not self._remove_treap(j, trip.dep, -delta):
                raise RuntimeError("treap board removal failed")
            if new == 0:
                del trip.board[j]
                s = self.board_sets[j]
                if s is not None:
                    s.discard(trip)
            else:
                trip.board[j] = new

        ride_j = self.routes[trip.k].dmap[j]
        trip.load += delta
        trip.ridecost += delta * ride_j
        self.sum_dep_load += trip.dep * delta
        self.sum_ride += delta * ride_j

    def add_trip_logged(self, dep, k, board, vid):
        trip = Trip(dep, k, board, self.routes)
        self._add_raw(trip, vid)
        if self.log is not None:
            self.log.append((0, trip))
        return trip

    def remove_trip_logged(self, trip):
        self._remove_raw(trip)
        if self.log is not None:
            self.log.append((1, trip))

    def change_board_logged(self, trip, j, delta):
        self._change_raw(trip, j, delta)
        if self.log is not None:
            self.log.append((2, trip, j, -delta))

    def rollback(self):
        if not self.log:
            return
        log = self.log
        for act in reversed(log):
            typ = act[0]
            if typ == 0:
                self._remove_raw(act[1])
            elif typ == 1:
                t = act[1]
                self._add_raw(t, t.vid)
            else:
                self._change_raw(act[1], act[2], act[3])
        log.clear()

    def find_earliest_slot(self, duration, t_min):
        if t_min < 0:
            t_min = 0
        if t_min > self.L:
            return None

        if self.empty:
            v = next(iter(self.empty))
            return (t_min, v)

        best_t = None
        best_v = -1
        L = self.L
        routes = self.routes

        for v in range(self.M):
            chain = self.vehicles[v]
            if not chain:
                return (t_min, v)

            lo = 0
            hi = len(chain)
            while lo < hi:
                mid = (lo + hi) >> 1
                if chain[mid].dep <= t_min:
                    lo = mid + 1
                else:
                    hi = mid
            idx = lo

            if idx > 0:
                p = chain[idx - 1]
                prev_end = p.dep + routes[p.k].dur
                t = t_min if t_min >= prev_end else prev_end
            else:
                t = t_min

            while True:
                if idx < len(chain):
                    nxt = chain[idx]
                    if t + duration <= nxt.dep:
                        cand = t
                        break
                    ne = nxt.dep + routes[nxt.k].dur
                    if ne > t:
                        t = ne
                    idx += 1
                else:
                    if t <= L:
                        cand = t
                    else:
                        cand = None
                    break

            if cand is not None and cand <= L:
                if best_t is None or cand < best_t:
                    best_t = cand
                    best_v = v
                    if best_t == t_min:
                        return (best_t, best_v)

        if best_t is None:
            return None
        return (best_t, best_v)

    def find_latest_slot(self, duration, t_min):
        if t_min < 0:
            t_min = 0
        if t_min > self.L:
            return None

        if self.empty:
            v = next(iter(self.empty))
            return (self.L, v)

        best_t = None
        best_v = -1
        L = self.L
        routes = self.routes

        for v in range(self.M):
            chain = self.vehicles[v]
            if not chain:
                return (L, v)

            last = chain[-1]
            last_end = last.dep + routes[last.k].dur
            if last_end <= L and t_min <= L:
                return (L, v)

            for i in range(len(chain) - 1, -1, -1):
                nxt = chain[i]
                if i > 0:
                    p = chain[i - 1]
                    prev_end = p.dep + routes[p.k].dur
                else:
                    prev_end = 0
                upper = nxt.dep - duration
                lower = prev_end if prev_end >= t_min else t_min
                if lower <= upper:
                    if best_t is None or upper > best_t:
                        best_t = upper
                        best_v = v
                    break

        if best_t is None:
            return None
        return (best_t, best_v)

    def objective_full(self):
        waiting = self.sum_dep_load - self.A_const
        return self.Ww * waiting + self.Wr * self.sum_ride

    def snapshot(self):
        out = []
        for t in self.active:
            out.append((t.dep, t.k, tuple(sorted(t.board.items()))))
        return out

    def compact_trip(self, trip):
        if trip not in self.active:
            return None

        old_dep = trip.dep
        old_vid = trip.vid
        k = trip.k
        board_copy = trip.board.copy()
        dur = self.routes[k].dur

        self._remove_raw(trip)
        t_min = self.earliest_passenger_time(board_copy)
        slot = self.find_earliest_slot(dur, t_min) if t_min <= self.L else None

        if slot is not None and slot[0] < old_dep:
            new_dep, new_vid = slot
            nt = Trip(new_dep, k, board_copy, self.routes)
            self._add_raw(nt, new_vid)
            if self.log is not None:
                self.log.append((1, trip))
                self.log.append((0, nt))
            return nt

        self._add_raw(trip, old_vid)
        return trip

    def route_optimize_trip(self, trip):
        if trip not in self.active:
            return None
        keys = list(trip.board.keys())
        if not keys:
            return trip

        anchor = keys[0]
        for d in keys[1:]:
            if len(self.route_candidates[d]) < len(self.route_candidates[anchor]):
                anchor = d

        chain = self.vehicles[trip.vid]
        pos = self._find_pos(trip.vid, trip.dep)
        next_dep = None
        if pos + 1 < len(chain):
            next_dep = chain[pos + 1].dep

        best_k = trip.k
        best_metric = (trip.ridecost, self.routes[trip.k].dur)

        for k in self.route_candidates[anchor]:
            r = self.routes[k]
            ok = True
            for d in keys:
                if d not in r.dmap:
                    ok = False
                    break
            if not ok:
                continue
            if next_dep is not None and trip.dep + r.dur > next_dep:
                continue
            rc = 0
            for d, q in trip.board.items():
                rc += q * r.dmap[d]
            metric = (rc, r.dur)
            if metric < best_metric:
                best_metric = metric
                best_k = k

        if best_k == trip.k:
            return trip

        old_vid = trip.vid
        old_dep = trip.dep
        board_copy = trip.board.copy()
        self._remove_raw(trip)
        nt = Trip(old_dep, best_k, board_copy, self.routes)
        self._add_raw(nt, old_vid)
        if self.log is not None:
            self.log.append((1, trip))
            self.log.append((0, nt))
        return nt

    def transfer_once(self, rng, max_dest=8):
        dests = []
        for j in range(self.J):
            s = self.board_sets[j]
            if s is not None and len(s) >= 2:
                dests.append(j)
        if not dests:
            return False
        if len(dests) > max_dest:
            dests = rng.sample(dests, max_dest)

        for j in dests:
            s = self.board_sets[j]
            if s is None or len(s) < 2:
                continue
            trips = list(s)
            if len(trips) > 80:
                trips = rng.sample(trips, 80)

            def cost(t):
                return self.Ww * t.dep + self.Wr * self.routes[t.k].dmap[j]

            trips.sort(key=cost)
            for li in range(len(trips)):
                low = trips[li]
                if low not in self.active or low.load >= self.C:
                    continue
                for hi in range(len(trips) - 1, li, -1):
                    src = trips[hi]
                    if src is low or src not in self.active:
                        continue
                    cl = self.Ww * low.dep + self.Wr * self.routes[low.k].dmap[j]
                    ch = self.Ww * src.dep + self.Wr * self.routes[src.k].dmap[j]
                    if cl >= ch:
                        continue
                    spare = self.C - low.load
                    if spare <= 0:
                        continue
                    q_src = src.board.get(j, 0)
                    if q_src <= 0:
                        continue
                    maxa = self.max_add_at(j, low.dep)
                    q = q_src
                    if q > spare:
                        q = spare
                    if q > maxa:
                        q = maxa
                    if q <= 0:
                        continue

                    self.change_board_logged(src, j, -q)
                    if src.load == 0:
                        self.remove_trip_logged(src)
                    self.change_board_logged(low, j, q)
                    return True
        return False

    def merge_once(self, rng, num_pairs=12):
        all_t = list(self.active)
        n = len(all_t)
        if n < 2:
            return False
        if num_pairs > n * 2:
            num_pairs = n * 2

        for _ in range(num_pairs):
            A = all_t[rng.randrange(n)]
            B = all_t[rng.randrange(n)]
            if A is B or A not in self.active or B not in self.active:
                continue
            if A.load + B.load > self.C:
                continue

            union = {}
            for d, q in A.board.items():
                union[d] = union.get(d, 0) + q
            for d, q in B.board.items():
                union[d] = union.get(d, 0) + q
            total_load = A.load + B.load

            keys = list(union.keys())
            anchor = keys[0]
            for d in keys[1:]:
                if len(self.route_candidates[d]) < len(self.route_candidates[anchor]):
                    anchor = d

            cand = []
            for k in self.route_candidates[anchor]:
                r = self.routes[k]
                ok = True
                for d in keys:
                    if d not in r.dmap:
                        ok = False
                        break
                if not ok:
                    continue
                rc = 0
                for d, q in union.items():
                    rc += q * r.dmap[d]
                cand.append((rc, r.dur, k))
            if not cand:
                continue
            cand.sort()
            if len(cand) > 12:
                cand = cand[:12]

            old_score = self.Ww * (A.dep * A.load + B.dep * B.load) + self.Wr * (A.ridecost + B.ridecost)

            avid = A.vid
            bvid = B.vid
            self._remove_raw(A)
            self._remove_raw(B)

            t_min = self.earliest_passenger_time(union)
            best = None
            if t_min <= self.L:
                for rc, dur, k in cand:
                    slot = self.find_earliest_slot(dur, t_min)
                    if slot is None:
                        continue
                    dep, vid = slot
                    score = self.Ww * dep * total_load + self.Wr * rc
                    if best is None or score < best[0]:
                        best = (score, dep, vid, k)

            if best is not None and best[0] < old_score:
                score, dep, vid, k = best
                nt = Trip(dep, k, union, self.routes)
                self._add_raw(nt, vid)
                if self.log is not None:
                    self.log.append((1, A))
                    self.log.append((1, B))
                    self.log.append((0, nt))
                return True

            self._add_raw(A, avid)
            self._add_raw(B, bvid)

        return False

    def split_once(self, rng, max_trips=12):
        all_t = [t for t in self.active if t.load > 1]
        if not all_t:
            return False
        if len(all_t) > max_trips:
            all_t = rng.sample(all_t, max_trips)

        for T in all_t:
            if T not in self.active or T.load <= 1:
                continue

            split_pairs = []
            for j, q in T.board.items():
                if T.load - q >= 1:
                    b1 = {j: q}
                elif q >= 2:
                    b1 = {j: q // 2}
                else:
                    continue
                b2 = T.board.copy()
                rem_q = b2[j] - b1[j]
                if rem_q > 0:
                    b2[j] = rem_q
                else:
                    del b2[j]
                if b1 and b2:
                    split_pairs.append((b1, b2))
                if len(split_pairs) >= 2:
                    break

            if not split_pairs:
                continue

            old_vid = T.vid
            k = T.k
            dur = self.routes[k].dur
            old_score = self.Ww * T.dep * T.load + self.Wr * T.ridecost

            self._remove_raw(T)

            for bfirst, bsecond in split_pairs:
                ok_any = False
                for xboard, yboard in ((bfirst, bsecond), (bsecond, bfirst)):
                    tmin1 = self.earliest_passenger_time(xboard)
                    if tmin1 > self.L:
                        continue
                    slot1 = self.find_earliest_slot(dur, tmin1)
                    if slot1 is None:
                        continue
                    dep1, vid1 = slot1
                    n1 = Trip(dep1, k, xboard.copy(), self.routes)
                    self._add_raw(n1, vid1)

                    tmin2 = self.earliest_passenger_time(yboard)
                    slot2 = self.find_earliest_slot(dur, tmin2) if tmin2 <= self.L else None
                    if slot2 is None:
                        self._remove_raw(n1)
                        continue
                    dep2, vid2 = slot2
                    n2 = Trip(dep2, k, yboard.copy(), self.routes)
                    self._add_raw(n2, vid2)

                    score = self.Ww * (dep1 * n1.load + dep2 * n2.load) + self.Wr * (n1.ridecost + n2.ridecost)
                    if score < old_score:
                        if self.log is not None:
                            self.log.append((1, T))
                            self.log.append((0, n1))
                            self.log.append((0, n2))
                        return True

                    self._remove_raw(n2)
                    self._remove_raw(n1)
                    ok_any = True

                if ok_any:
                    continue

            self._add_raw(T, old_vid)

        return False


# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------


def build_routes(instance, total_demand, J, C):
    raw_routes = instance.get("routes", [])
    routes = []
    for rid, rec in enumerate(raw_routes):
        stops = rec["stops"]
        rides = rec["ride_times"]
        dur = int(rec["duration"])
        routes.append(Route(rid, stops, rides, dur, total_demand))

    unique = []
    seen = {}
    for k, r in enumerate(routes):
        if not r.dem_stops:
            continue
        key = (r.dur, tuple(sorted(r.dmap.items())))
        old = seen.get(key)
        if old is None:
            seen[key] = k
            unique.append(k)

    allowed = list(unique)

    if 0 < len(unique) <= 1500:
        serve = [[] for _ in range(J)]
        for k in unique:
            for d in routes[k].dem_stops:
                serve[d].append(k)

        dominated = set()
        for b in unique:
            rb = routes[b]
            if not rb.dem_stops:
                continue
            first = min(rb.dem_stops, key=lambda d: len(serve[d]))
            for a in serve[first]:
                if a == b:
                    continue
                ra = routes[a]
                if ra.dur > rb.dur:
                    continue
                if len(ra.dem_stops) < len(rb.dem_stops):
                    continue
                ok = True
                for d in rb.dem_stops:
                    rride = ra.dmap.get(d)
                    if rride is None or rride > rb.dmap[d]:
                        ok = False
                        break
                if ok:
                    dominated.add(b)
                    break
        allowed = [k for k in unique if k not in dominated]

    route_candidates = [[] for _ in range(J)]
    for k in allowed:
        r = routes[k]
        cov = 0
        for d in r.dem_stops:
            td = total_demand[d]
            cov += td if td < C else C
        r.cov = cov
        for d in r.dem_stops:
            route_candidates[d].append(k)

    cap_limit = 140
    for j in range(J):
        lst = route_candidates[j]
        if len(lst) <= cap_limit:
            continue
        keep = set()
        by_ride = sorted(lst, key=lambda k: (routes[k].dmap[j], routes[k].dur))
        keep.update(by_ride[:70])
        by_dur = sorted(lst, key=lambda k: (routes[k].dur, routes[k].dmap[j]))
        keep.update(by_dur[:30])
        by_cov = sorted(lst, key=lambda k: (-routes[k].cov, routes[k].dur, routes[k].dmap[j]))
        keep.update(by_cov[:50])
        route_candidates[j] = sorted(keep)

    return routes, allowed, route_candidates


# ----------------------------------------------------------------------
# Snapshot construction / verification
# ----------------------------------------------------------------------


def _disperse(counts, n, capacity):
    if n <= 0:
        return None
    total = sum(counts)
    if total < n or total > capacity * n:
        return None

    length = len(counts)
    remaining = list(counts)
    boards = [[0] * length for _ in range(n)]
    loads = [0] * n

    p = 0
    for b in range(n):
        while p < length and remaining[p] <= 0:
            p += 1
        if p >= length:
            return None
        boards[b][p] += 1
        remaining[p] -= 1
        loads[b] = 1

    b = 0
    for p in range(length):
        while remaining[p] > 0:
            while b < n and loads[b] >= capacity:
                b += 1
            if b >= n:
                return None
            take = min(remaining[p], capacity - loads[b])
            boards[b][p] += take
            loads[b] += take
            remaining[p] -= take
            if loads[b] >= capacity:
                b += 1

    return boards


def _records_to_snapshot(records, routes, capacity):
    groups = {}
    for dep, k, counts in records:
        key = (int(dep), int(k))
        agg = groups.get(key)
        if agg is None:
            agg = {}
            groups[key] = agg
        for d, q in counts.items():
            if q:
                agg[d] = agg.get(d, 0) + q

    out = []
    for (dep, k), agg in groups.items():
        total = sum(agg.values())
        if total <= 0:
            continue
        route = routes[k]
        dem = route.dem_stops
        n_trips = (total + capacity - 1) // capacity
        if n_trips <= 0:
            return None
        active_counts = [agg.get(d, 0) for d in dem]
        boards = _disperse(active_counts, n_trips, capacity)
        if boards is None:
            return None
        for b in boards:
            items = []
            for d, q in zip(dem, b):
                if q > 0:
                    items.append((d, int(q)))
            if not items:
                return None
            items.sort()
            out.append((int(dep), int(k), tuple(items)))
    return out


def assign_vehicles(snapshot, M, routes):
    if M <= 0 and snapshot:
        return None
    items = []
    for idx, (dep, k, bitems) in enumerate(snapshot):
        items.append((dep, k, bitems, idx))
    items.sort(key=lambda x: (x[0], x[1], x[3]))

    heap = []
    free = []
    next_v = 0
    assigned = [0] * len(snapshot)

    for dep, k, bitems, idx in items:
        while heap and heap[0][0] <= dep:
            _, v = heapq.heappop(heap)
            free.append(v)

        if free:
            v = free.pop()
        else:
            v = next_v
            next_v += 1
            if v >= M:
                return None

        assigned[idx] = v
        heapq.heappush(heap, (dep + routes[k].dur, v))

    return assigned


def snapshot_cost(snapshot, routes, Ww, Wr, A_const):
    sum_dep_load = 0
    sum_ride = 0
    for dep, k, bitems in snapshot:
        route = routes[k]
        rm = route.dmap
        load = 0
        for d, q in bitems:
            load += q
            sum_ride += q * rm[d]
        sum_dep_load += dep * load
    waiting = sum_dep_load - A_const
    if waiting < 0:
        return None
    return int(Ww * waiting + Wr * sum_ride)


def materialize_verified(snapshot, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const):
    if snapshot is None:
        return None

    events = {}
    total_boarded = [0] * J

    for dep, k, bitems in snapshot:
        if type(dep) is not int or dep < 0 or dep > L:
            return None
        if type(k) is not int or k < 0 or k >= len(routes):
            return None
        route = routes[k]
        load = 0
        for d, q in bitems:
            if type(d) is not int or type(q) is not int or q <= 0:
                return None
            if d not in route.dmap:
                return None
            load += q
            if d < 0 or d >= J:
                return None
            total_boarded[d] += q
            lst = events.get(d)
            if lst is None:
                lst = []
                events[d] = lst
            lst.append((dep, q))
        if load < 1 or load > C:
            return None

    for j in range(J):
        if total_boarded[j] != total_demand[j]:
            return None

    for j in range(J):
        if total_demand[j] <= 0:
            continue
        ev = events.get(j, [])
        ev.sort()
        cum = 0
        ts = arr_times[j]
        ac = arr_cum[j]
        for dep, qty in ev:
            cum += qty
            if ts:
                p = bisect.bisect_right(ts, dep) - 1
                avail = ac[p] if p >= 0 else 0
            else:
                avail = 0
            if cum > avail:
                return None

    assigned = assign_vehicles(snapshot, M, routes)
    if assigned is None:
        return None

    sum_dep_load = 0
    sum_ride = 0
    out_trips = []

    for idx, (dep, k, bitems) in enumerate(snapshot):
        route = routes[k]
        bdict = {}
        load = 0
        for d, q in bitems:
            bdict[d] = q
            load += q
            sum_ride += q * route.dmap[d]
        sum_dep_load += dep * load

        board_list = [int(bdict.get(d, 0)) for d in route.stops]
        out_trips.append({"vehicle": int(assigned[idx]), "departure": int(dep), "route": int(k), "board": board_list})

    waiting = sum_dep_load - A_const
    if waiting < 0:
        return None
    objective = int(Ww * waiting + Wr * sum_ride)
    if objective < 0:
        return None

    return {"objective_value": objective, "trips": out_trips}


def _verify_trips_cost(instance: dict, trips: list) -> int | None:
    """Independent replay of the checker on a plain trips list: the exact cost, or None if infeasible."""
    arrivals = instance["arrivals"]
    J = len(arrivals[0]["counts"])
    M = int(instance["fleet_size"])
    C = int(instance["capacity"])
    L = int(instance["last_departure"])
    routes = instance["routes"]

    delta_by_t: dict[int, list[int]] = {}
    for rec in arrivals:
        t = int(rec["time"])
        row = delta_by_t.get(t)
        if row is None:
            row = [0] * J
            delta_by_t[t] = row
        for j, c in enumerate(rec["counts"]):
            row[j] += int(c)
    if not isinstance(trips, list):
        return None
    busy: list[list[tuple[int, int]]] = [[] for _ in range(M)]
    riding = 0
    for tr in trips:
        try:
            v = int(tr["vehicle"])
            t = int(tr["departure"])
            k = int(tr["route"])
            board = [int(q) for q in tr["board"]]
        except (KeyError, TypeError, ValueError):
            return None
        if not (0 <= v < M and 0 <= t <= L and 0 <= k < len(routes)):
            return None
        route = routes[k]
        if len(board) != len(route["stops"]) or any(q < 0 for q in board) or not (1 <= sum(board) <= C):
            return None
        busy[v].append((t, t + int(route["duration"])))
        row = delta_by_t.setdefault(t, [0] * J)
        for d, mins, q in zip(route["stops"], route["ride_times"], board, strict=True):
            row[int(d)] -= q
            riding += int(mins) * q
    for sched in busy:
        avail = 0
        for dep, fin in sorted(sched):
            if dep < avail:
                return None
            avail = fin
    queue = [0] * J
    waiting = 0
    prev = 0
    for t in sorted(delta_by_t):
        waiting += sum(queue) * (t - prev)
        for j, ch in enumerate(delta_by_t[t]):
            queue[j] += ch
            if queue[j] < 0:
                return None
        prev = t
    if any(queue):
        return None
    return int(instance["wait_weight"]) * waiting + int(instance["ride_weight"]) * riding


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)


# The MIP children, if any, so that an exception in the solve cannot leave one running.
_AGG_CHILDREN: list = []
# HiGHS thread count for every HiGHS instance in this process. HiGHS 1.15 fixes its global executor at the first
# run() and every later run() with a different count fails at once with kError (no solution, model status
# "Not Set"), so it must never change within a run.
_HIGHS_THREADS = 2


def _start_agg_mip(instance: dict, warm_trips, budget_s: float, threads: int):
    """Launches agg_mip.py (the Sub #1 aggregate time-expanded MIP) in a child process and returns a handle.

    HiGHS cannot be interrupted inside presolve or the root LP, so on big models it overruns its own time
    limit; isolating it in a child that the parent kills at the deadline means the worst case is that it
    contributes nothing and the heuristic decides.
    """
    helper = Path(__file__).resolve().parent / "agg_mip.py"
    if not helper.is_file() or budget_s < 2.5:
        return None
    workdir = Path(tempfile.mkdtemp(prefix="agg_mip_"))
    instance_path = Path(_INSTANCE_PATH) if _INSTANCE_PATH and Path(_INSTANCE_PATH).is_file() else workdir / "instance.json"
    if instance_path.parent == workdir:
        instance_path.write_text(json.dumps(instance))
    out_path = workdir / "agg_out.json"
    cmd = [
        sys.executable,
        str(helper),
        "--instance",
        str(instance_path),
        "--output",
        str(out_path),
        "--time-limit",
        f"{max(0.5, budget_s - 1.0):.3f}",
        "--threads",
        str(threads),
        "--memory-gb",
        "2.0",
    ]
    if warm_trips:
        warm_path = workdir / "agg_warm.json"
        warm_path.write_text(json.dumps({"trips": warm_trips}))
        cmd += ["--warm", str(warm_path)]
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
    except (OSError, ValueError):
        shutil.rmtree(workdir, ignore_errors=True)
        return None
    handle = (proc, out_path, workdir)
    _AGG_CHILDREN.append(handle)
    return handle


def _finish_agg_mip(handles, kill_at: float):
    """Waits for the background MIPs until they have all exited or `kill_at` (monotonic clock), killing the rest there.

    Returns each one's result dict in order (None for a handle that is None or produced nothing). All of them are
    waited for at the same time: a child that overruns its own limit is killed at the deadline and whatever it
    has written so far is used.
    """
    pending = [h for h in handles if h is not None]
    results = [None] * len(handles)
    try:
        while time.monotonic() < kill_at:
            for handle in pending[:]:
                if handle[0].poll() is not None:
                    pending.remove(handle)
            if not pending:
                break
            time.sleep(0.05)
    finally:
        for handle in pending:
            _kill_group(handle[0])
        for handle in pending:
            with contextlib.suppress(subprocess.TimeoutExpired):
                handle[0].wait(timeout=1.0)
        for i, handle in enumerate(handles):
            if handle is None:
                continue
            if handle in _AGG_CHILDREN:
                _AGG_CHILDREN.remove(handle)
            results[i] = _read_agg_result(handle)
    return results


def _read_agg_result(handle):
    proc, out_path, workdir = handle
    result = None
    if out_path.is_file():
        try:
            with out_path.open() as file:
                result = json.load(file)
        except (OSError, ValueError):
            result = None
    shutil.rmtree(workdir, ignore_errors=True)
    return result


def _abandon_agg_mip() -> None:
    """Kills the background MIPs if the foreground pipeline ended without collecting them."""
    if _AGG_CHILDREN:
        with contextlib.suppress(Exception):
            _finish_agg_mip(list(_AGG_CHILDREN), time.monotonic())


def state_from_snapshot(snapshot, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const, route_candidates):
    assigned = assign_vehicles(snapshot, M, routes)
    if assigned is None:
        return None
    st = State(M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const, route_candidates)
    try:
        for idx, (dep, k, bitems) in enumerate(snapshot):
            board = {}
            for d, q in bitems:
                board[d] = q
            tr = Trip(dep, k, board, routes)
            st._add_raw(tr, assigned[idx])
        return st
    except Exception:
        return None


# ----------------------------------------------------------------------
# Backward constructive heuristics
# ----------------------------------------------------------------------


def construct_backward(
    M,
    C,
    L,
    J,
    routes,
    allowed,
    route_candidates,
    arr_times,
    arr_counts,
    total_demand,
    active_dests,
    mode=0,
    pack_mode=0,
    pack_limit=None,
    randomize=False,
    rng=None,
    hard_end=None,
):
    if M <= 0:
        return None

    batch_rel = []
    batch_rem = []
    ids_by_dest = [[] for _ in range(J)]
    global_heap = []

    for a in range(J):
        ts = arr_times[a]
        cs = arr_counts[a]
        for idx in range(len(ts) - 1, -1, -1):
            cnt = cs[idx]
            if cnt <= 0:
                continue
            bid = len(batch_rel)
            batch_rel.append(int(ts[idx]))
            batch_rem.append(int(cnt))
            ids_by_dest[a].append(bid)
            global_heap.append((-int(ts[idx]), bid))

    if not global_heap:
        return None
    heapq.heapify(global_heap)

    ptr = [0] * J
    rem_dest = list(total_demand)
    rem_total = sum(total_demand)

    def current_batch(a):
        ids = ids_by_dest[a]
        p = ptr[a]
        while p < len(ids) and batch_rem[ids[p]] <= 0:
            p += 1
        ptr[a] = p
        if p < len(ids):
            return ids[p]
        return -1

    used_vehicles = 0
    vehicle_bound_heap = []
    trips_by_vehicle = {}
    target_cap = C if pack_limit is None else max(1, min(C, int(pack_limit)))

    iterations = 0
    while rem_total > 0:
        iterations += 1
        if hard_end is not None and (iterations & 31) == 0:
            if time.monotonic() > hard_end:
                return None

        while global_heap and batch_rem[global_heap[0][1]] <= 0:
            heapq.heappop(global_heap)
        if not global_heap:
            return None

        rmax = -global_heap[0][0]
        if rmax > L:
            return None

        if used_vehicles >= M:
            if not vehicle_bound_heap:
                return None
            max_bound = -vehicle_bound_heap[0][0]
        else:
            max_bound = None

        if len(allowed) <= 500:
            pool = allowed
        else:
            uset = set()
            for a in active_dests:
                if rem_dest[a] <= 0:
                    continue
                bid = current_batch(a)
                if bid >= 0 and batch_rel[bid] == rmax:
                    uset.update(route_candidates[a])
            if not uset:
                return None
            pool = list(uset)

        bid_cache = {}

        def get_bid(a):
            b = bid_cache.get(a, -2)
            if b == -2:
                b = current_batch(a)
                bid_cache[a] = b
            return b

        best_score = None
        best_k = -1
        top = [] if randomize else None

        for k in pool:
            route = routes[k]
            duration = route.dur
            if used_vehicles < M:
                t_latest = L
            else:
                t_latest = max_bound - duration
            if t_latest < rmax:
                continue

            urgent = 0
            total_on_route = 0
            for a in route.dem_stops:
                cnt = rem_dest[a]
                if cnt <= 0:
                    continue
                total_on_route += cnt
                bid = get_bid(a)
                if bid >= 0 and batch_rel[bid] == rmax:
                    urgent += batch_rem[bid]

            if urgent <= 0:
                continue

            uc = C if urgent > C else urgent
            fill = C if total_on_route > C else total_on_route
            avg = route.avg_ride

            if mode == 0:
                score = (uc, fill, -duration, -avg)
            elif mode == 1:
                score = (uc, -duration, fill, -avg)
            elif mode == 2:
                score = (fill, uc, -duration, -avg)
            elif mode == 3:
                score = (uc, fill, -avg, -duration)
            elif mode == 4:
                score = (uc, -avg, fill, -duration)
            else:
                score = (uc, -duration, -avg, fill)

            if randomize:
                top.append((score, k))
                top.sort(key=lambda z: z[0], reverse=True)
                if len(top) > 3:
                    top.pop()
            else:
                if best_score is None or score > best_score:
                    best_score = score
                    best_k = k

        if randomize:
            if not top:
                return None
            r = rng.random() if rng is not None else 0.0
            idx_choice = 0
            if len(top) > 1 and r > 0.60:
                idx_choice = 1 if (len(top) < 3 or r < 0.88) else 2
            best_k = top[idx_choice][1]

        if best_k < 0:
            return None

        route = routes[best_k]
        duration = route.dur

        if used_vehicles < M:
            v = used_vehicles
            used_vehicles += 1
            latest_dep = L
        else:
            neg_bound, v = heapq.heappop(vehicle_bound_heap)
            latest_dep = -neg_bound - duration

        counts = {}
        remaining_cap = target_cap
        max_release_selected = -1

        while remaining_cap > 0:
            pick_a = -1
            pick_id = -1
            pick_rel = -1
            pick_ride = 0
            found = False

            for a in route.dem_stops:
                if rem_dest[a] <= 0:
                    continue
                bid = current_batch(a)
                if bid < 0:
                    continue
                rel = batch_rel[bid]
                ride = route.dmap[a]
                if not found or rel > pick_rel or (pack_mode == 1 and rel == pick_rel and ride < pick_ride):
                    found = True
                    pick_a = a
                    pick_id = bid
                    pick_rel = rel
                    pick_ride = ride

            if not found:
                break

            take = remaining_cap
            if take > batch_rem[pick_id]:
                take = batch_rem[pick_id]
            if take <= 0:
                break

            batch_rem[pick_id] -= take
            rem_dest[pick_a] -= take
            rem_total -= take
            counts[pick_a] = counts.get(pick_a, 0) + take
            remaining_cap -= take
            if pick_rel > max_release_selected:
                max_release_selected = pick_rel

        if not counts:
            return None

        trips_by_vehicle.setdefault(v, []).append((latest_dep, best_k, counts, max_release_selected))
        heapq.heappush(vehicle_bound_heap, (-latest_dep, v))

    records = []
    for v, seq in trips_by_vehicle.items():
        seq.sort(key=lambda x: x[0])
        previous_return = 0
        for latest_dep, k, counts, max_release_selected in seq:
            dep = previous_return if previous_return >= max_release_selected else max_release_selected
            if dep < 0 or dep > latest_dep or dep > L:
                return None
            records.append((int(dep), int(k), counts))
            previous_return = dep + routes[k].dur

    return records


def construct_backward_anchor(
    M, C, L, J, routes, route_candidates, arr_times, arr_counts, total_demand, mode, pack_full, randomize, rng, hard_end=None
):
    if M <= 0:
        return None

    rem = [list(arr_counts[j]) for j in range(J)]
    rem_total = list(total_demand)
    ptr = [len(arr_times[j]) - 1 for j in range(J)]
    version = [0] * J

    total_left = sum(rem_total)
    dest_heap = []
    for j in range(J):
        if ptr[j] >= 0:
            dest_heap.append((-arr_times[j][ptr[j]], j, version[j]))
    heapq.heapify(dest_heap)

    chains = [[] for _ in range(M)]
    empty_ids = list(range(M))
    veh_heap = []

    def consume(j, qty):
        nonlocal total_left
        original = qty
        while qty > 0 and ptr[j] >= 0:
            idx = ptr[j]
            avail = rem[j][idx]
            take = avail if avail <= qty else qty
            rem[j][idx] -= take
            qty -= take
            while ptr[j] >= 0 and rem[j][ptr[j]] == 0:
                ptr[j] -= 1
        rem_total[j] -= original
        total_left -= original
        version[j] += 1
        if ptr[j] >= 0:
            heapq.heappush(dest_heap, (-arr_times[j][ptr[j]], j, version[j]))

    iterations = 0
    while total_left > 0:
        iterations += 1
        if hard_end is not None and (iterations & 15) == 0:
            if time.monotonic() > hard_end:
                return None

        anchor = -1
        release_r = -1
        while dest_heap:
            negt, j, ver = heapq.heappop(dest_heap)
            if ptr[j] >= 0 and ver == version[j] and arr_times[j][ptr[j]] == -negt:
                anchor = j
                release_r = -negt
                break
        if anchor < 0:
            return None

        cand_routes = route_candidates[anchor]
        if not cand_routes:
            return None

        chosen_v = -1
        if empty_ids:
            base_dep = L
        else:
            while veh_heap:
                negdep, v = heapq.heappop(veh_heap)
                if chains[v] and chains[v][0][0] == -negdep:
                    chosen_v = v
                    base_dep = -negdep
                    break
            else:
                return None

        candidates = []
        for k in cand_routes:
            route = routes[k]
            dur = route.dur
            t = L if empty_ids else base_dep - dur
            if t < release_r or t < 0:
                continue

            if pack_full:
                avail_qty = 0
                for d in route.dem_stops:
                    avail_qty += rem_total[d]
                    if avail_qty >= C:
                        break
                fill = C if avail_qty >= C else avail_qty
            else:
                fill = C if rem_total[anchor] >= C else rem_total[anchor]

            urg = 0
            if pack_full:
                for d in route.dem_stops:
                    p = ptr[d]
                    if p >= 0 and arr_times[d][p] == release_r:
                        urg += rem[d][p]
                        if urg >= C:
                            urg = C
                            break
            else:
                p = ptr[anchor]
                if p >= 0 and arr_times[anchor][p] == release_r:
                    urg = rem[anchor][p]
                    if urg > C:
                        urg = C

            ride_anchor = route.dmap[anchor]
            if mode == 0:
                key = (fill, urg, t, -dur, -ride_anchor)
            elif mode == 1:
                key = (urg, fill, t, -dur, -ride_anchor)
            elif mode == 2:
                key = (t, fill, urg, -dur, -ride_anchor)
            else:
                key = (-dur, fill, urg, t, -ride_anchor)
            candidates.append((key, k, t))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        pick = 0
        if randomize and len(candidates) > 1 and rng.random() < 0.35:
            pick = rng.randrange(min(3, len(candidates)))

        _, chosen_k, chosen_t = candidates[pick]
        route = routes[chosen_k]

        if ptr[anchor] < 0:
            return None
        q0 = rem[anchor][ptr[anchor]]
        if q0 > C:
            q0 = C
        if q0 <= 0:
            return None

        anchor_rel = arr_times[anchor][ptr[anchor]]
        board = {anchor: q0}
        consume(anchor, q0)
        max_rel = anchor_rel
        cap_left = C - q0

        if pack_full:
            while cap_left > 0:
                best_d = -1
                best_tt = -1
                best_amt = INF
                for d in route.dem_stops:
                    p = ptr[d]
                    if p < 0:
                        continue
                    tt = arr_times[d][p]
                    amt = rem[d][p]
                    if tt > best_tt or (tt == best_tt and amt < best_amt):
                        best_tt = tt
                        best_amt = amt
                        best_d = d
                if best_d < 0:
                    break
                amt = rem[best_d][ptr[best_d]]
                take = cap_left if cap_left < amt else amt
                if take <= 0:
                    break
                board[best_d] = board.get(best_d, 0) + take
                if best_tt > max_rel:
                    max_rel = best_tt
                consume(best_d, take)
                cap_left -= take

        if not board:
            return None

        if empty_ids:
            v = empty_ids.pop()
        else:
            v = chosen_v

        chains[v].insert(0, (chosen_t, chosen_k, board, max_rel))
        heapq.heappush(veh_heap, (-chosen_t, v))

    records = []
    for v in range(M):
        chain = chains[v]
        if not chain:
            continue
        chain.sort(key=lambda x: x[0])
        prev_return = 0
        for chosen_t, k, board, maxrel in chain:
            dep = prev_return if prev_return >= maxrel else maxrel
            if dep < 0 or dep > chosen_t or dep > L:
                return None
            records.append((int(dep), int(k), board))
            prev_return = dep + routes[k].dur

    return records


def optimize_routes_snapshot(snapshot, routes, route_candidates, M, hard_end=None):
    if not snapshot:
        return snapshot
    assigned = assign_vehicles(snapshot, M, routes)
    if assigned is None:
        return snapshot

    n = len(snapshot)
    by_v = [[] for _ in range(M)]
    for idx, v in enumerate(assigned):
        by_v[v].append((snapshot[idx][0], idx))

    next_dep = [None] * n
    for v in range(M):
        lst = by_v[v]
        if len(lst) < 2:
            continue
        lst.sort()
        for p in range(len(lst) - 1):
            next_dep[lst[p][1]] = lst[p + 1][0]

    out = list(snapshot)
    for idx, (dep, k, bitems) in enumerate(snapshot):
        if hard_end is not None and (idx & 255) == 0:
            if time.monotonic() > hard_end:
                break
        if not bitems:
            continue

        anchor = bitems[0][0]
        best_len = len(route_candidates[anchor]) if 0 <= anchor < len(route_candidates) else 0
        for d, _q in bitems[1:]:
            ln = len(route_candidates[d]) if 0 <= d < len(route_candidates) else 0
            if ln < best_len:
                best_len = ln
                anchor = d

        cand_list = route_candidates[anchor] if 0 <= anchor < len(route_candidates) else []
        old_route = routes[k]
        old_rc = 0
        for d, q in bitems:
            old_rc += q * old_route.dmap[d]

        best_k = k
        best_metric = (old_rc, old_route.dur)
        nd = next_dep[idx]

        for kk in cand_list:
            rr = routes[kk]
            if nd is not None and dep + rr.dur > nd:
                continue
            rc = 0
            ok = True
            for d, q in bitems:
                rd = rr.dmap.get(d)
                if rd is None:
                    ok = False
                    break
                rc += q * rd
            if not ok:
                continue
            metric = (rc, rr.dur)
            if metric < best_metric:
                best_metric = metric
                best_k = kk

        if best_k != k:
            out[idx] = (dep, best_k, bitems)

    return out


# ----------------------------------------------------------------------
# Repair / destroy operators and ALNS
# ----------------------------------------------------------------------


def existing_option(st, j, res, rng):
    s = st.cover[j]
    if s is None or not s:
        return None

    if len(s) > 240:
        candidates = rng.sample(list(s), 240)
    else:
        candidates = list(s)

    best = None
    for T in candidates:
        if T not in st.active:
            continue
        spare = st.C - T.load
        if spare <= 0:
            continue
        q_want = res.get(j, 0)
        if q_want <= 0:
            continue
        maxa = st.max_add_at(j, T.dep)
        q = q_want
        if q > spare:
            q = spare
        if q > maxa:
            q = maxa
        if q <= 0:
            continue
        ride_j = st.routes[T.k].dmap[j]
        unit = st.Ww * T.dep + st.Wr * ride_j
        opt = (float(unit), "ex", T, j, q, unit * q, q)
        if best is None or opt[0] < best[0]:
            best = opt
    return best


def build_route_board(st, k, anchor, res, pack_mode):
    route = st.routes[k]
    C = st.C

    if pack_mode == "half":
        rq = res.get(anchor, 0)
        if rq <= 1:
            q = 1
        else:
            q = rq // 2
            if q < 1:
                q = 1
        if q > C:
            q = C
        return {anchor: q} if q > 0 else {}

    q = res.get(anchor, 0)
    if q <= 0:
        return {}
    if q > C:
        q = C
    board = {anchor: q}
    cap = C - q

    if pack_mode == "full" and cap > 0:
        for d in route.dem_stops:
            if d == anchor:
                continue
            qd = res.get(d, 0)
            if qd <= 0:
                continue
            take = qd if qd < cap else cap
            if take > 0:
                board[d] = take
                cap -= take
                if cap <= 0:
                    break
    return board


def new_trip_options(st, anchor, res, pack_mode, slot_mode, rng, eval_count=9, topn=1):
    cands = st.route_candidates[anchor]
    if not cands:
        return []

    if len(cands) > eval_count:
        by_ride = sorted(cands, key=lambda k: (st.routes[k].dmap[anchor], st.routes[k].dur))[: max(4, eval_count // 2)]
        by_dur = sorted(cands, key=lambda k: (st.routes[k].dur, st.routes[k].dmap[anchor]))[:3]

        if pack_mode == "full":

            def cov_score(k):
                s = 0
                for d in st.routes[k].dem_stops:
                    s += res.get(d, 0)
                return s

            by_cov = sorted(cands, key=lambda k: (-cov_score(k), st.routes[k].dur, st.routes[k].dmap[anchor]))[
                : max(4, eval_count // 2)
            ]
            selected = set(by_ride) | set(by_dur) | set(by_cov)
        else:
            selected = set(by_ride) | set(by_dur)
        cands_eval = list(selected)
        if len(cands_eval) > eval_count + 3:
            cands_eval = cands_eval[: eval_count + 3]
    else:
        cands_eval = cands

    options = []
    for k in cands_eval:
        board = build_route_board(st, k, anchor, res, pack_mode)
        if not board:
            continue
        load = sum(board.values())
        if load <= 0 or load > st.C:
            continue

        tmin = st.earliest_passenger_time(board)
        if tmin > st.L:
            continue

        dur = st.routes[k].dur
        if slot_mode == "latest":
            slot = st.find_latest_slot(dur, tmin)
        else:
            slot = st.find_earliest_slot(dur, tmin)
        if slot is None:
            continue

        dep, vid = slot
        rc = 0
        rm = st.routes[k].dmap
        for d, q in board.items():
            rc += q * rm[d]
        num = st.Ww * dep * load + st.Wr * rc
        unit = num / load
        opt = (unit, "new", dep, k, board, vid, num, load)
        options.append(opt)

    options.sort(key=lambda x: (x[0], x[2]))
    if topn > 0:
        return options[:topn]
    return options


def apply_option(st, opt, res):
    if opt[1] == "ex":
        _, _, T, j, q, _, _ = opt
        st.change_board_logged(T, j, q)
        left = res[j] - q
        if left <= 0:
            del res[j]
        else:
            res[j] = left
        return q
    else:
        _, _, dep, k, board, vid, _, _ = opt
        st.add_trip_logged(dep, k, board, vid)
        moved = 0
        for d, q in board.items():
            left = res[d] - q
            if left <= 0:
                del res[d]
            else:
                res[d] = left
            moved += q
        return moved


def repair_residual(st, res, mode, rng, deadline):
    if not res:
        return True

    total_left = sum(res.values())
    loops = 0

    while total_left > 0:
        loops += 1
        if loops > 200000:
            return False
        if (loops & 31) == 0 and time.monotonic() > deadline:
            return False

        keys = list(res.keys())
        if not keys:
            break

        if mode == 5:
            if len(keys) > 6:
                sample_keys = rng.sample(keys, 6)
            else:
                sample_keys = keys

            best_choice = None
            best_regret = -1.0

            for j in sample_keys:
                opts = []
                ex = existing_option(st, j, res, rng)
                if ex is not None:
                    opts.append(ex)
                new_opts = new_trip_options(st, j, res, "full", "earliest", rng, eval_count=7, topn=2)
                opts.extend(new_opts)
                if not opts:
                    continue
                opts.sort(key=lambda x: x[0])
                if len(opts) >= 2:
                    regret = opts[1][0] - opts[0][0]
                else:
                    regret = 10**15
                if regret > best_regret:
                    best_regret = regret
                    best_choice = opts[0]
            if best_choice is None:
                return False
            moved = apply_option(st, best_choice, res)
            total_left -= moved
            continue

        if mode == 3:
            if len(keys) > 20:
                sample_keys = rng.sample(keys, 16)
            else:
                sample_keys = keys
            urgent_j = keys[0]
            urgent_t = -1
            for j in sample_keys:
                q = min(res[j], st.C)
                t = st.earliest_passenger_time({j: q})
                if t > urgent_t:
                    urgent_t = t
                    urgent_j = j
            anchor = urgent_j
        else:
            total_w = 0
            for j in keys:
                total_w += res[j]
            if total_w <= 0:
                return False
            r = rng.randrange(total_w)
            acc = 0
            anchor = keys[-1]
            for j in keys:
                acc += res[j]
                if r < acc:
                    anchor = j
                    break

        ex = existing_option(st, anchor, res, rng) if mode != 4 else None
        if mode == 0:
            new_opts = new_trip_options(st, anchor, res, "full", "earliest", rng, eval_count=9, topn=1)
            new_opt = new_opts[0] if new_opts else None
            opts = [o for o in (ex, new_opt) if o is not None]
            if not opts:
                return False
            opts.sort(key=lambda x: x[0])
            chosen = opts[0]
        elif mode == 1:
            new_opts = new_trip_options(st, anchor, res, "full", "earliest", rng, eval_count=9, topn=1)
            new_opt = new_opts[0] if new_opts else None
            if ex is not None:
                chosen = ex
            elif new_opt is not None:
                chosen = new_opt
            else:
                return False
        elif mode == 2:
            new_opts = new_trip_options(st, anchor, res, "full", "earliest", rng, eval_count=9, topn=1)
            new_opt = new_opts[0] if new_opts else None
            if new_opt is not None:
                chosen = new_opt
            elif ex is not None:
                chosen = ex
            else:
                return False
        elif mode == 3:
            new_opts = new_trip_options(st, anchor, res, "full", "latest", rng, eval_count=9, topn=1)
            new_opt = new_opts[0] if new_opts else None
            if new_opt is not None:
                chosen = new_opt
            elif ex is not None:
                chosen = ex
            else:
                new_early = new_trip_options(st, anchor, res, "full", "earliest", rng, eval_count=7, topn=1)
                if not new_early:
                    return False
                chosen = new_early[0]
        else:
            new_opts = new_trip_options(st, anchor, res, "half", "earliest", rng, eval_count=7, topn=1)
            new_opt = new_opts[0] if new_opts else None
            if new_opt is not None:
                chosen = new_opt
            else:
                ex2 = existing_option(st, anchor, res, rng)
                new2 = new_trip_options(st, anchor, res, "full", "earliest", rng, eval_count=7, topn=1)
                opts = [o for o in (ex2, new2[0] if new2 else None) if o is not None]
                if not opts:
                    return False
                opts.sort(key=lambda x: x[0])
                chosen = opts[0]

        moved = apply_option(st, chosen, res)
        if moved <= 0:
            return False
        total_left -= moved

    return True


def destroy_trips(st, op, q, rng, J):
    all_t = list(st.active)
    n = len(all_t)
    if n == 0:
        return {}
    if q < 1:
        q = 1
    if q > n:
        q = n

    chosen = set()

    if op == 0:
        chosen.update(rng.sample(all_t, q))
    elif op == 1:
        pool_size = min(n, max(q * 3, q + 2))
        ordered = sorted(all_t, key=lambda t: (t.load, t.dep))
        pool = ordered[:pool_size]
        chosen.update(rng.sample(pool, min(q, len(pool))))
    elif op == 2:
        pool_size = min(n, max(q * 3, q + 2))
        ordered = sorted(all_t, key=lambda t: t.dep * t.load, reverse=True)
        pool = ordered[:pool_size]
        chosen.update(rng.sample(pool, min(q, len(pool))))
    elif op == 3:
        pool_size = min(n, max(q * 3, q + 2))
        ordered = sorted(all_t, key=lambda t: t.ridecost, reverse=True)
        pool = ordered[:pool_size]
        chosen.update(rng.sample(pool, min(q, len(pool))))
    elif op == 4:
        center_trip = all_t[rng.randrange(n)]
        center = center_trip.dep
        ordered = sorted(all_t, key=lambda t: (abs(t.dep - center), -t.load))
        chosen.update(ordered[: min(q, n)])
    elif op == 5:
        ordered = sorted(all_t, key=lambda t: t.dep)
        start = rng.randrange(0, max(1, n - q + 1))
        chosen.update(ordered[start : start + q])
    elif op == 6:
        nonempty_vs = [v for v in range(st.M) if st.vehicles[v]]
        if nonempty_vs:
            v = nonempty_vs[rng.randrange(len(nonempty_vs))]
            chain = st.vehicles[v]
            take = min(q, len(chain))
            start = rng.randrange(0, max(1, len(chain) - take + 1))
            chosen.update(chain[start : start + take])
    else:
        board_dests = list(rng.choice(all_t).board.keys())
        if board_dests:
            j = board_dests[rng.randrange(len(board_dests))]
            s = st.board_sets[j]
            if s:
                pool = list(s)
                if len(pool) > q:
                    pool = rng.sample(pool, q)
                chosen.update(pool)

    if len(chosen) < q:
        remaining = [t for t in all_t if t not in chosen]
        need = q - len(chosen)
        if remaining:
            chosen.update(rng.sample(remaining, min(need, len(remaining))))

    chosen = list(chosen)
    rng.shuffle(chosen)

    residual = {}
    for T in chosen:
        if T not in st.active:
            continue
        st.remove_trip_logged(T)
        for j, qty in T.board.items():
            residual[j] = residual.get(j, 0) + qty

    return residual


def weighted_choice(weights, rng):
    total = 0.0
    for w in weights:
        total += w
    if total <= 0:
        return rng.randrange(len(weights))
    x = rng.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if x <= acc:
            return i
    return len(weights) - 1


def compact_schedule(st, passes, deadline, rng=None, max_items=None):
    moved_any = 0
    for _ in range(passes):
        if time.monotonic() > deadline:
            break
        ordered = sorted(st.active, key=lambda t: t.dep)
        if max_items is not None and len(ordered) > max_items:
            take = max(1, max_items)
            first = take // 2
            early = ordered[:first]
            rest = ordered[first:]
            need = take - len(early)
            if rest and need > 0 and rng is not None:
                sample = rng.sample(rest, min(need, len(rest)))
            else:
                sample = rest[:need]
            ordered = early + sample
        moved = 0
        for T in ordered:
            if time.monotonic() > deadline:
                break
            if T not in st.active:
                continue
            old = T.dep
            nt = st.compact_trip(T)
            if nt is not None and nt.dep < old:
                moved += 1
        moved_any += moved
        if moved == 0:
            break
    return moved_any


def initial_vnd(st, rng, deadline, N):
    compact_passes = 3 if N <= 250 else (2 if N <= 800 else 1)
    max_compact = None if N <= 600 else (350 if N <= 2000 else 200)
    compact_schedule(st, compact_passes, deadline, rng, max_compact)

    if time.monotonic() > deadline:
        return

    all_t = list(st.active)
    if len(all_t) <= 400:
        sample = all_t
    else:
        top = sorted(all_t, key=lambda t: t.ridecost, reverse=True)[:240]
        rest = [t for t in all_t if t not in set(top)]
        sample = top + rng.sample(rest, min(120, len(rest)))

    for T in sample:
        if time.monotonic() > deadline:
            break
        if T in st.active:
            st.route_optimize_trip(T)

    max_d = 10 if N <= 500 else 6
    transfer_lim = min(30, max(1, len(st.active)))
    for _ in range(transfer_lim):
        if time.monotonic() > deadline:
            break
        if not st.transfer_once(rng, max_dest=max_d):
            break

    if time.monotonic() < deadline:
        compact_schedule(st, 1, deadline, rng, max_compact)

    merge_lim = min(12, max(1, len(st.active) // 2))
    if N > 1000:
        merge_lim = min(merge_lim, 5)
    for _ in range(merge_lim):
        if time.monotonic() > deadline:
            break
        if not st.merge_once(rng, num_pairs=8 if N > 600 else 10):
            break

    split_lim = min(12, max(1, len(st.active) // 2))
    if N > 1000:
        split_lim = min(split_lim, 5)
    for _ in range(split_lim):
        if time.monotonic() > deadline:
            break
        if not st.split_once(rng, max_trips=8 if N > 600 else 10):
            break

    if time.monotonic() < deadline:
        compact_schedule(st, 1, deadline, rng, max_compact)


def run_alns(
    best_snapshot,
    best_obj,
    phase_end,
    M,
    C,
    Ww,
    Wr,
    L,
    J,
    routes,
    arr_times,
    arr_cum,
    total_demand,
    A_const,
    route_candidates,
    rng,
):
    if best_snapshot is None or time.monotonic() >= phase_end - 0.03:
        return best_snapshot, best_obj

    N = len(best_snapshot)
    entry_count = sum(len(x[2]) for x in best_snapshot)
    if N > 6500 or entry_count > 90000:
        return best_snapshot, best_obj

    st = state_from_snapshot(
        best_snapshot, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const, route_candidates
    )
    if st is None:
        return best_snapshot, best_obj

    best_snap = best_snapshot
    try:
        cur_obj = st.objective_full()
    except Exception:
        return best_snapshot, best_obj

    if cur_obj < best_obj:
        best_obj = cur_obj
        best_snap = st.snapshot()

    try:
        total_phase = max(0.05, phase_end - time.monotonic())
        vnd_deadline = min(phase_end, time.monotonic() + max(0.10, total_phase * (0.35 if N <= 800 else 0.25)))
        initial_vnd(st, rng, vnd_deadline, N)
        cur_obj = st.objective_full()
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_snap = st.snapshot()
    except Exception:
        try:
            st.rollback()
        except Exception:
            pass
        cur_obj = st.objective_full()

    if time.monotonic() >= phase_end - 0.05:
        return best_snap, best_obj

    num_destroy = 7
    num_repair = 6
    destroy_w = [1.0] * num_destroy
    repair_w = [1.0] * num_repair
    destroy_reward = [0.0] * num_destroy
    destroy_uses = [0] * num_destroy
    repair_reward = [0.0] * num_repair
    repair_uses = [0] * num_repair

    alns_start = time.monotonic()
    alns_duration = max(0.05, phase_end - alns_start)
    stall_iters = 180 if N <= 200 else (120 if N <= 800 else 30)
    stall_time = 0.40 if N <= 200 else (0.35 if N <= 800 else 0.30)
    max_iters = 5000 if N <= 200 else (2000 if N <= 800 else 60)

    last_improve_iter = 0
    last_improve_time = time.monotonic()
    iteration = 0

    while True:
        now = time.monotonic()
        if now >= phase_end:
            break
        if iteration >= max_iters:
            break
        if iteration - last_improve_iter >= stall_iters and now - last_improve_time >= stall_time:
            break

        iteration += 1
        Nnow = len(st.active)
        if Nnow == 0:
            break

        frac = 0.05 + 0.20 * rng.random()
        q = int(Nnow * frac)
        if q < 1:
            q = 1
        qcap = 80 if N <= 500 else 60
        if q > qcap:
            q = qcap
        if q > Nnow:
            q = Nnow

        dop = weighted_choice(destroy_w, rng)
        rop = weighted_choice(repair_w, rng)
        destroy_uses[dop] += 1
        repair_uses[rop] += 1

        st.log = []
        prev_cur = cur_obj
        accepted = False
        reward = 0.0

        try:
            residual = destroy_trips(st, dop, q, rng, J)
            ok = repair_residual(st, residual, rop, rng, phase_end)

            if ok and not residual and time.monotonic() < phase_end:
                active_now = list(st.active)
                if active_now:
                    sample_n = min(len(active_now), 8 if len(active_now) > 80 else len(active_now))
                    chosen_local = rng.sample(active_now, sample_n)
                    for T in chosen_local:
                        if time.monotonic() > phase_end:
                            break
                        if T not in st.active:
                            continue
                        nt = st.compact_trip(T)
                        if nt is not None and nt in st.active:
                            st.route_optimize_trip(nt)

                if iteration % 4 == 0 and time.monotonic() < phase_end:
                    st.transfer_once(rng, max_dest=6)
                if iteration % 9 == 0 and time.monotonic() < phase_end:
                    st.merge_once(rng, num_pairs=8)
                if iteration % 11 == 0 and time.monotonic() < phase_end:
                    st.split_once(rng, max_trips=8)

            if ok and not residual:
                new_obj = st.objective_full()
                delta = new_obj - cur_obj
                if delta <= 0:
                    accepted = True
                else:
                    progress = (time.monotonic() - alns_start) / alns_duration
                    if progress < 0.0:
                        progress = 0.0
                    if progress > 1.0:
                        progress = 1.0
                    if N <= 400:
                        scale = max(1, abs(best_obj))
                        temp = max(1.0, 0.012 * scale * (1.0 - progress))
                    else:
                        avg = max(1.0, abs(best_obj) / max(1, N))
                        temp = max(1.0, 0.30 * avg * (1.0 - progress))
                    if delta <= 3.0 * temp:
                        prob = math.exp(-delta / temp)
                        if rng.random() < prob:
                            accepted = True

                if accepted:
                    cur_obj = new_obj
                    if new_obj < best_obj:
                        best_obj = new_obj
                        best_snap = st.snapshot()
                        last_improve_iter = iteration
                        last_improve_time = time.monotonic()
                        reward = 5.0
                    elif new_obj < prev_cur:
                        reward = 2.0
                    else:
                        reward = 0.5
                    st.log.clear()
                else:
                    st.rollback()
            else:
                st.rollback()
        except Exception:
            try:
                st.rollback()
            except Exception:
                pass

        destroy_reward[dop] += reward
        repair_reward[rop] += reward

        if iteration % 50 == 0:
            for i in range(num_destroy):
                if destroy_uses[i] > 0:
                    avg = destroy_reward[i] / destroy_uses[i]
                    destroy_w[i] = max(0.4, 0.75 * destroy_w[i] + 0.25 * (1.0 + avg))
                    destroy_w[i] = min(20.0, destroy_w[i])
                destroy_reward[i] = 0.0
                destroy_uses[i] = 0
            for i in range(num_repair):
                if repair_uses[i] > 0:
                    avg = repair_reward[i] / repair_uses[i]
                    repair_w[i] = max(0.4, 0.75 * repair_w[i] + 0.25 * (1.0 + avg))
                    repair_w[i] = min(20.0, repair_w[i])
                repair_reward[i] = 0.0
                repair_uses[i] = 0

        if cur_obj < best_obj:
            best_obj = cur_obj
            best_snap = st.snapshot()

    # Final short polish from the best found snapshot.
    try:
        if time.monotonic() < phase_end - 0.05:
            st_best = state_from_snapshot(
                best_snap, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const, route_candidates
            )
            if st_best is not None:
                compact_schedule(st_best, 1, phase_end, rng, None if N <= 500 else 250)
                all_t = list(st_best.active)
                if len(all_t) > 180:
                    all_t = rng.sample(all_t, 180)
                for T in all_t:
                    if time.monotonic() > phase_end:
                        break
                    if T in st_best.active:
                        st_best.route_optimize_trip(T)
                for _ in range(min(16, max(1, len(st_best.active)))):
                    if time.monotonic() > phase_end:
                        break
                    if not st_best.transfer_once(rng, max_dest=8):
                        break
                if time.monotonic() < phase_end:
                    compact_schedule(st_best, 1, phase_end, rng, None if N <= 500 else 250)
                cand_obj = st_best.objective_full()
                if cand_obj < best_obj:
                    best_obj = cand_obj
                    best_snap = st_best.snapshot()
    except Exception:
        pass

    return best_snap, best_obj


# ----------------------------------------------------------------------
# MIP preparation and exact recourse helpers
# ----------------------------------------------------------------------


def prepare_mip(routes, allowed, arr_times, arr_counts, total_demand, M, C, L, time_limit_s, hard_end):
    active_dests = [j for j, v in enumerate(total_demand) if v > 0]
    if not active_dests:
        return None
    active_map = {g: a for a, g in enumerate(active_dests)}
    n_dest = len(active_dests)
    totals_a = [total_demand[g] for g in active_dests]

    arr_by_dest = []
    arr_by_time_a = {}
    for a, g in enumerate(active_dests):
        pairs = list(zip(arr_times[g], arr_counts[g]))
        arr_by_dest.append(pairs)
        for t, cnt in pairs:
            if cnt > 0:
                lst = arr_by_time_a.get(t)
                if lst is None:
                    lst = []
                    arr_by_time_a[t] = lst
                lst.append((a, int(cnt)))

    mip_routes = []
    orig_to_mip = {}
    sum_entries = 0
    for orig in allowed:
        r = routes[orig]
        entries = []
        for pos, stop in enumerate(r.stops):
            a = active_map.get(stop)
            if a is not None:
                entries.append((pos, a, int(r.rides[pos])))
        if not entries:
            continue
        a_set = frozenset(a for (_p, a, _ride) in entries)
        mk = len(mip_routes)
        orig_to_mip[orig] = mk
        mip_routes.append({"orig": orig, "duration": r.dur, "entries": entries, "a_set": a_set})
        sum_entries += len(entries)

    n_routes = len(mip_routes)
    if n_routes == 0:
        return None

    base_times = set()
    for t in arr_by_time_a.keys():
        if 0 <= t <= L:
            base_times.add(int(t))
    if not base_times:
        return None

    durations = sorted(set(mr["duration"] for mr in mip_routes))
    per_event_vars = n_routes + sum_entries + n_dest + 1 + len(durations)
    per_event_nnz = 3 * n_dest + 3 * sum_entries + 4 * n_routes + 2 * (1 + len(durations))

    scale = max(0.25, min(1.0, float(time_limit_s) / 60.0))
    max_vars = int(350000 * scale)
    max_nnz = int(2200000 * scale)

    if len(base_times) * per_event_vars > max_vars or len(base_times) * per_event_nnz > max_nnz:
        return None

    departure_set = set(base_times)
    queue_times = list(base_times)
    qi = 0

    while qi < len(queue_times):
        if (qi & 1023) == 0 and hard_end is not None:
            if time.monotonic() > hard_end:
                return None
        s = queue_times[qi]
        qi += 1
        for duration in durations:
            nxt = s + duration
            if nxt > L:
                break
            if nxt not in departure_set:
                departure_set.add(nxt)
                queue_times.append(nxt)
                size = len(departure_set)
                if size * per_event_vars > max_vars or size * per_event_nnz > max_nnz:
                    return None

    events = sorted(departure_set)
    if not events:
        return None

    return {
        "active_dests": active_dests,
        "active_map": active_map,
        "n_dest": n_dest,
        "totals_a": totals_a,
        "arr_by_dest": arr_by_dest,
        "arr_by_time_a": arr_by_time_a,
        "mip_routes": mip_routes,
        "orig_to_mip": orig_to_mip,
        "events": events,
        "max_vars": max_vars,
        "max_nnz": max_nnz,
    }


def _apply_integrality(h, int_cols, highspy):
    if not int_cols:
        return
    idx = np.asarray(int_cols, dtype=np.int32)
    count = len(int_cols)
    kind = highspy.HighsVarType.kInteger
    try:
        h.changeColsIntegrality(count, idx, [kind] * count)
        return
    except Exception:
        pass
    try:
        arr = np.empty(count, dtype=object)
        arr[:] = kind
        h.changeColsIntegrality(count, idx, arr)
        return
    except Exception:
        pass
    try:
        arr = np.ones(count, dtype=np.int32)
        h.changeColsIntegrality(count, idx, arr)
    except Exception:
        pass


def _get_col_solution(h, n_cols):
    try:
        sol = h.getSolution()
        values = list(sol.col_value)
        if len(values) != n_cols:
            return None
        for value in values:
            if not math.isfinite(value):
                return None
        return values
    except Exception:
        return None


def _rounded_n(sol, int_cols, n_cells):
    try:
        n_by_cell = {}
        rounded_values = []
        for col, cell in zip(int_cols, n_cells):
            value = sol[col]
            if not math.isfinite(value):
                return None, None
            rounded = int(round(value))
            if abs(value - rounded) > 0.03:
                return None, None
            if rounded < 0:
                if value >= -0.03:
                    rounded = 0
                else:
                    return None, None
            rounded_values.append(rounded)
            if rounded > 0:
                n_by_cell[cell] = rounded
        return n_by_cell, rounded_values
    except Exception:
        return None, None


def _fix_n_bounds(h, int_cols, rounded_values):
    if not int_cols:
        return False
    try:
        idx = np.asarray(int_cols, dtype=np.int32)
        vals = np.asarray(rounded_values, dtype=np.float64)
        h.changeColsBounds(len(int_cols), idx, vals, vals)
        return True
    except Exception:
        pass
    try:
        for col, value in zip(int_cols, rounded_values):
            vf = float(value)
            h.changeColBounds(int(col), vf, vf)
        return True
    except Exception:
        return False


def _extract_q_from_sol(sol, q_cols, q_cells, q_as, n_by_cell, capacity):
    try:
        q_map = {}
        for idx in range(len(q_cols)):
            col = q_cols[idx]
            value = sol[col]
            if not math.isfinite(value):
                return None
            rounded = int(round(value))
            if abs(value - rounded) > 0.03:
                return None
            if rounded < 0:
                if rounded >= -1 and value >= -0.03:
                    rounded = 0
                else:
                    return None
            if rounded == 0:
                continue

            cell = q_cells[idx]
            if n_by_cell.get(cell, 0) <= 0:
                return None
            a = q_as[idx]
            d = q_map.get(cell)
            if d is None:
                d = {}
                q_map[cell] = d
            d[a] = d.get(a, 0) + rounded

        for cell, n_trips in n_by_cell.items():
            d = q_map.get(cell, {})
            load = sum(d.values())
            if load < n_trips or load > capacity * n_trips:
                return None

        return q_map
    except Exception:
        return None


def _validate_q(q_map, n_by_cell, totals_a, arr_by_time_a, events, n_routes, n_dest, capacity):
    try:
        for cell, n_trips in n_by_cell.items():
            q_cell = q_map.get(cell, {})
            load = 0
            for _a, cnt in q_cell.items():
                if cnt < 0:
                    return False
                load += cnt
            if load < n_trips or load > capacity * n_trips:
                return False

        totals = [0] * n_dest
        boards_by_event = {}
        for cell, q_cell in q_map.items():
            e = cell // n_routes
            ed = boards_by_event.get(e)
            if ed is None:
                ed = {}
                boards_by_event[e] = ed
            for a, cnt in q_cell.items():
                if cnt <= 0:
                    continue
                totals[a] += cnt
                ed[a] = ed.get(a, 0) + cnt

        for a in range(n_dest):
            if totals[a] != totals_a[a]:
                return False

        queue = [0] * n_dest
        for e, t in enumerate(events):
            for a, cnt in arr_by_time_a.get(t, ()):
                queue[a] += cnt
            board_now = boards_by_event.get(e)
            if board_now:
                for a, cnt in board_now.items():
                    queue[a] -= cnt
                    if queue[a] < 0:
                        return False

        for value in queue:
            if value != 0:
                return False
        return True
    except Exception:
        return False


def _mincost_flow_q(
    n_by_cell, events, n_routes, mip_routes, arr_by_dest, n_dest, capacity, wait_weight, ride_weight, total_passengers, hard_end
):
    try:
        if total_passengers <= 0 or not n_by_cell:
            return None

        trip_items = [(cell, cnt) for cell, cnt in n_by_cell.items() if cnt > 0]
        total_mandatory = sum(cnt for _cell, cnt in trip_items)
        if total_mandatory <= 0 or total_mandatory > total_passengers:
            return None

        trips_for_a = [[] for _ in range(n_dest)]
        for ti, (cell, _cnt) in enumerate(trip_items):
            e = cell // n_routes
            k = cell % n_routes
            dep = events[e]
            route = mip_routes[k]
            for _pos, a, ride in route["entries"]:
                trips_for_a[a].append((dep, ti, ride))

        adj = []
        to = []
        caps = []
        edge_cost = []

        def new_node():
            idx = len(adj)
            adj.append([])
            return idx

        def add_edge(u, v, cap_value, cost_value):
            ei = len(to)
            to.append(v)
            caps.append(int(cap_value))
            edge_cost.append(int(cost_value))
            adj[u].append(ei)

            to.append(u)
            caps.append(0)
            edge_cost.append(-int(cost_value))
            adj[v].append(ei + 1)
            return ei

        source = new_node()
        sink = new_node()
        extra_sink = new_node()

        trip_nodes = [new_node() for _ in trip_items]
        assignment_refs = []
        INF_CAP = int(total_passengers)

        for a in range(n_dest):
            times_set = set()
            for t, _cnt in arr_by_dest[a]:
                times_set.add(t)
            for dep, _ti, _ride in trips_for_a[a]:
                times_set.add(dep)
            if not times_set:
                continue

            times = sorted(times_set)
            node_at = {}
            for t in times:
                node_at[t] = new_node()

            for t, cnt in arr_by_dest[a]:
                if cnt > 0:
                    add_edge(source, node_at[t], cnt, 0)

            for i in range(len(times) - 1):
                dt = times[i + 1] - times[i]
                add_edge(node_at[times[i]], node_at[times[i + 1]], INF_CAP, wait_weight * dt)

            for dep, ti, ride in trips_for_a[a]:
                ei = add_edge(node_at[dep], trip_nodes[ti], INF_CAP, ride_weight * ride)
                cell = trip_items[ti][0]
                assignment_refs.append((ei, cell, a))

            if hard_end is not None and time.monotonic() > hard_end:
                return None

        for ti, (_cell, cnt) in enumerate(trip_items):
            add_edge(trip_nodes[ti], sink, cnt, 0)
            extra_cap = capacity * cnt - cnt
            if extra_cap > 0:
                add_edge(trip_nodes[ti], extra_sink, extra_cap, 0)

        extra_total = int(total_passengers) - int(total_mandatory)
        if extra_total < 0:
            return None
        if extra_total > 0:
            add_edge(extra_sink, sink, extra_total, 0)

        n_nodes = len(adj)
        potential = [0] * n_nodes
        flow = 0
        INF_DIST = 10**80

        while flow < total_passengers:
            if hard_end is not None and time.monotonic() > hard_end:
                return None

            dist = [INF_DIST] * n_nodes
            prev_edge = [-1] * n_nodes
            dist[source] = 0
            pq = [(0, source)]
            settled = []
            pop_count = 0

            while pq:
                d, u = heapq.heappop(pq)
                if d != dist[u]:
                    continue
                settled.append(u)
                pop_count += 1
                if (pop_count & 4095) == 0 and hard_end is not None:
                    if time.monotonic() > hard_end:
                        return None

                pu = potential[u]
                for ei in adj[u]:
                    if caps[ei] <= 0:
                        continue
                    v = to[ei]
                    reduced = edge_cost[ei] + pu - potential[v]
                    nd = d + reduced
                    if nd < dist[v]:
                        dist[v] = nd
                        prev_edge[v] = ei
                        heapq.heappush(pq, (nd, v))

            if dist[sink] >= INF_DIST:
                return None

            for u in settled:
                potential[u] += dist[u]

            add = total_passengers - flow
            v = sink
            steps = 0
            while v != source:
                ei = prev_edge[v]
                if ei < 0:
                    return None
                if caps[ei] < add:
                    add = caps[ei]
                v = to[ei ^ 1]
                steps += 1
                if steps > n_nodes + 5:
                    return None

            if add <= 0:
                return None

            v = sink
            while v != source:
                ei = prev_edge[v]
                caps[ei] -= add
                caps[ei ^ 1] += add
                v = to[ei ^ 1]

            flow += add

        q_map = {}
        for ei, cell, a in assignment_refs:
            used_flow = caps[ei ^ 1]
            if used_flow > 0:
                d = q_map.get(cell)
                if d is None:
                    d = {}
                    q_map[cell] = d
                d[a] = d.get(a, 0) + used_flow

        return q_map
    except Exception:
        return None


def _mip_to_snapshot(n_by_cell, q_map, events, mip_routes, active_dests, capacity):
    out = []
    for cell, n_trips in n_by_cell.items():
        if n_trips <= 0:
            continue
        e = cell // len(mip_routes)
        k = cell % len(mip_routes)
        dep = events[e]
        mr = mip_routes[k]
        entries = mr["entries"]
        q_cell = q_map.get(cell, {})
        active_counts = [q_cell.get(a, 0) for (_pos, a, _ride) in entries]

        boards = _disperse(active_counts, n_trips, capacity)
        if boards is None:
            return None

        for b in boards:
            items = []
            for idx, (_pos, a, _ride) in enumerate(entries):
                q = b[idx]
                if q > 0:
                    g = active_dests[a]
                    items.append((g, int(q)))
            if not items:
                return None
            items.sort()
            out.append((int(dep), int(mr["orig"]), tuple(items)))
    return out


def _run_mip_inprocess(h, n_cols: int):
    """Solves the loaded MIP in this process; returns (proved optimal, solution vector or None)."""
    try:
        h.run()
    except Exception:
        pass
    status_str = str(h.getModelStatus()).lower()
    proved = status_str.endswith("optimal") and "infeasible" not in status_str
    return proved, _get_col_solution(h, n_cols)


def _run_mip_killable(h, n_cols: int, kill_at: float):
    """Solves the loaded MIP in a forked child that is killed at `kill_at` (monotonic clock).

    HiGHS checks its time limit only between root cut rounds, and nothing inside a round is interrupted (nor do
    its callbacks fire there): with a 21 s limit this phase ran for 37 s on a benchmark, and on one private
    instance it left the MIP child after it without the time to find anything. The forked child writes every
    improving solution to a file the moment it is found, so the parent can kill it at `kill_at` (this phase's
    own limit plus a short grace) and still use the best one, and the MIP child after this phase keeps its time.
    Without `fork`, or when the file cannot be created, the model is solved in-process as before.

    Returns (proved optimal, solution vector or None).
    """
    try:
        fd, path = tempfile.mkstemp(prefix="wang_mip_", suffix=".bin")
        os.close(fd)
    except OSError:
        return _run_mip_inprocess(h, n_cols)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the fork warning about the BLAS thread pool
            pid = os.fork()
    except (AttributeError, OSError):
        with contextlib.suppress(OSError):
            os.unlink(path)
        return _run_mip_inprocess(h, n_cols)

    if pid == 0:
        # Child: it must never return into the solver's own control flow.
        try:
            import highspy

            def write(proved: bool, sol):
                if sol is None or len(sol) != n_cols:
                    return
                tmp = f"{path}.tmp"
                with open(tmp, "wb") as file:
                    np.array([1 if proved else 0], dtype=np.int32).tofile(file)
                    np.asarray(sol, dtype=np.float64).tofile(file)
                os.replace(tmp, path)

            h.enableCallbacks()
            h.cbMipImprovingSolution.subscribe(lambda event: write(False, event.data_out.mip_solution))
            h.run()
            info = h.getInfo()
            if info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
                write(h.getModelStatus() == highspy.HighsModelStatus.kOptimal, list(h.getSolution().col_value))
        except Exception:
            pass
        finally:
            os._exit(0)

    try:
        while True:
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() >= kill_at:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
                with contextlib.suppress(OSError):
                    os.waitpid(pid, 0)
                break
            time.sleep(0.05)
    except ChildProcessError:
        pass

    proved, vector = False, None
    try:
        with open(path, "rb") as file:
            raw = file.read()
        if len(raw) == 4 + 8 * n_cols:
            proved = bool(np.frombuffer(raw[:4], dtype=np.int32)[0])
            vector = np.frombuffer(raw[4:], dtype=np.float64)
    except (OSError, ValueError):
        proved, vector = False, None
    for stale in (path, f"{path}.tmp"):
        with contextlib.suppress(OSError):
            os.unlink(stale)
    return proved, vector


def solve_mip(ctx, routes, M, C, Ww, Wr, L, snapshot, best_obj, time_limit, hard_end, kill_at=None):
    if ctx is None:
        return None, None, False

    remaining = hard_end - time.monotonic() - 0.05
    if remaining <= 0.10:
        return None, None, False
    time_limit = min(float(time_limit), remaining)
    if time_limit <= 0.05:
        return None, None, False

    try:
        import highspy
    except Exception:
        return None, None, False

    try:
        INF_BOUND = float(getattr(highspy, "kHighsInf", 1e30))

        active_dests = ctx["active_dests"]
        active_map = ctx["active_map"]
        n_dest = ctx["n_dest"]
        totals_a = ctx["totals_a"]
        arr_by_dest = ctx["arr_by_dest"]
        arr_by_time_a = ctx["arr_by_time_a"]
        mip_routes = ctx["mip_routes"]
        orig_to_mip = ctx["orig_to_mip"]
        events = ctx["events"]
        n_routes = len(mip_routes)
        n_events = len(events)
        max_vars = ctx["max_vars"]
        max_nnz = ctx["max_nnz"]

        col_cost = []
        col_lower = []
        col_upper = []
        int_cols = []
        n_meta_cells = []

        row_lower = []
        row_upper = []
        row_start = [0]
        row_index = []
        row_value = []

        def add_col(lower_bound, upper_bound, objective_cost, is_integer=False):
            col = len(col_cost)
            col_lower.append(float(lower_bound))
            col_upper.append(float(upper_bound))
            col_cost.append(float(objective_cost))
            if is_integer:
                int_cols.append(col)
            return col

        def add_row(lower_bound, upper_bound, entries):
            row_lower.append(float(lower_bound))
            row_upper.append(float(upper_bound))
            for col, value in entries:
                if value != 0:
                    row_index.append(int(col))
                    row_value.append(float(value))
            row_start.append(len(row_index))

        n_index = [-1] * (n_events * n_routes)
        q_index = [-1] * (n_events * n_dest)
        q_meta_cols = []
        q_meta_cells = []
        q_meta_as = []

        cumulative_dest = [0] * n_dest

        for e, t in enumerate(events):
            if (e & 511) == 0 and time.monotonic() > hard_end - 0.15:
                return None, None, False

            arriving_here = arr_by_time_a.get(t, ())
            arriving_map = {}
            for a, cnt in arriving_here:
                cumulative_dest[a] += cnt
                arriving_map[a] = cnt

            if e < n_events - 1:
                dt_next = events[e + 1] - t
                for a in range(n_dest):
                    if cumulative_dest[a] > 0:
                        qcol = add_col(0, cumulative_dest[a], Ww * dt_next, False)
                        q_index[e * n_dest + a] = qcol

            board_at = {}

            for k, route in enumerate(mip_routes):
                route_cumulative = 0
                for _pos, a, _ride in route["entries"]:
                    route_cumulative += cumulative_dest[a]

                n_ub = min(M, route_cumulative)
                if n_ub <= 0:
                    continue

                cell = e * n_routes + k
                ncol = add_col(0, n_ub, 0, True)
                n_index[cell] = ncol
                n_meta_cells.append(cell)

                qcols_local = []
                for _pos, a, ride in route["entries"]:
                    if cumulative_dest[a] <= 0:
                        continue
                    q_ub = min(cumulative_dest[a], C * n_ub)
                    if q_ub <= 0:
                        continue
                    qcol = add_col(0, q_ub, Wr * ride, False)
                    qcols_local.append(qcol)
                    q_meta_cols.append(qcol)
                    q_meta_cells.append(cell)
                    q_meta_as.append(a)
                    lst = board_at.get(a)
                    if lst is None:
                        lst = []
                        board_at[a] = lst
                    lst.append(qcol)

                load_entries = [(qcol, 1) for qcol in qcols_local]
                add_row(0, INF_BOUND, load_entries + [(ncol, -1)])
                add_row(-INF_BOUND, 0, load_entries + [(ncol, -C)])

            for a in range(n_dest):
                if cumulative_dest[a] <= 0:
                    continue

                entries = []
                if e < n_events - 1:
                    qcur = q_index[e * n_dest + a]
                    if qcur >= 0:
                        entries.append((qcur, 1))
                if e > 0:
                    qprev = q_index[(e - 1) * n_dest + a]
                    if qprev >= 0:
                        entries.append((qprev, -1))
                for qcol in board_at.get(a, ()):
                    entries.append((qcol, 1))

                rhs = arriving_map.get(a, 0)
                add_row(rhs, rhs, entries)

        time_terms = {}
        for cell, ncol in enumerate(n_index):
            if ncol < 0:
                continue
            e = cell // n_routes
            k = cell % n_routes
            start_time = events[e]
            end_time = start_time + mip_routes[k]["duration"]

            terms = time_terms.get(start_time)
            if terms is None:
                terms = []
                time_terms[start_time] = terms
            terms.append((ncol, -1))

            terms = time_terms.get(end_time)
            if terms is None:
                terms = []
                time_terms[end_time] = terms
            terms.append((ncol, 1))

        active_times = sorted(time_terms.keys())
        active_col_by_time = {}
        previous_active_col = -1

        for t in active_times:
            acol = add_col(0, M, 0, False)
            active_col_by_time[t] = acol
            entries = [(acol, 1)]
            if previous_active_col >= 0:
                entries.append((previous_active_col, -1))
            entries.extend(time_terms[t])
            add_row(0, 0, entries)
            previous_active_col = acol

        n_cols = len(col_cost)
        n_rows = len(row_lower)
        nnz = len(row_index)

        if n_cols > max_vars or nnz > max_nnz:
            return None, None, False

        lp = highspy.HighsLp()
        lp.num_col_ = n_cols
        lp.num_row_ = n_rows
        lp.col_cost_ = np.asarray(col_cost, dtype=np.float64)
        lp.col_lower_ = np.asarray(col_lower, dtype=np.float64)
        lp.col_upper_ = np.asarray(col_upper, dtype=np.float64)
        lp.row_lower_ = np.asarray(row_lower, dtype=np.float64)
        lp.row_upper_ = np.asarray(row_upper, dtype=np.float64)

        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.num_col_ = n_cols
        lp.a_matrix_.num_row_ = n_rows
        lp.a_matrix_.start_ = np.asarray(row_start, dtype=np.int32)
        lp.a_matrix_.index_ = np.asarray(row_index, dtype=np.int32)
        lp.a_matrix_.value_ = np.asarray(row_value, dtype=np.float64)

        try:
            continuous = highspy.HighsVarType.kContinuous
            integer = highspy.HighsVarType.kInteger
            integrality = [continuous] * n_cols
            for col in int_cols:
                integrality[col] = integer
            lp.integrality_ = integrality
        except Exception:
            pass

        h = highspy.Highs()
        try:
            h.setOptionValue("output_flag", False)
        except Exception:
            pass
        try:
            h.setOptionValue("threads", _HIGHS_THREADS)
        except Exception:
            pass
        try:
            h.setOptionValue("mip_rel_gap", 0.0)
        except Exception:
            pass
        try:
            h.setOptionValue("mip_abs_gap", 0.5)
        except Exception:
            pass

        h.passModel(lp)
        _apply_integrality(h, int_cols, highspy)

        try:
            h.changeObjectiveSense(highspy.ObjSense.kMinimize)
        except Exception:
            pass

        time_to_event = {t: e for e, t in enumerate(events)}

        # Warm start from the best heuristic snapshot.
        if snapshot is not None and n_cols <= 180000 and time.monotonic() < hard_end - 0.25:
            try:
                hint = [0.0] * n_cols
                n_hint = {}
                q_hint = {}
                board_by_dep = {}
                starts = {}
                ends = {}
                valid = True

                for dep, k_orig, bitems in snapshot:
                    e = time_to_event.get(dep)
                    mk = orig_to_mip.get(k_orig)
                    if e is None or mk is None:
                        valid = False
                        break
                    cell = e * n_routes + mk
                    n_hint[cell] = n_hint.get(cell, 0) + 1

                    mr = mip_routes[mk]
                    bd = board_by_dep.get(dep)
                    if bd is None:
                        bd = {}
                        board_by_dep[dep] = bd

                    for g, q in bitems:
                        a = active_map.get(g)
                        if a is None or a not in mr["a_set"]:
                            valid = False
                            break
                        key = cell * n_dest + a
                        q_hint[key] = q_hint.get(key, 0) + q
                        bd[a] = bd.get(a, 0) + q
                    if not valid:
                        break

                    starts[dep] = starts.get(dep, 0) + 1
                    end_t = dep + mr["duration"]
                    ends[end_t] = ends.get(end_t, 0) + 1

                if valid:
                    for cell, cnt in n_hint.items():
                        col = n_index[cell] if 0 <= cell < len(n_index) else -1
                        if col < 0:
                            valid = False
                            break
                        hint[col] = float(cnt)

                if valid:
                    represented = set()
                    for i in range(len(q_meta_cols)):
                        col = q_meta_cols[i]
                        key = q_meta_cells[i] * n_dest + q_meta_as[i]
                        val = q_hint.get(key, 0)
                        if val:
                            hint[col] = float(val)
                            represented.add(key)
                    if len(represented) != len(q_hint):
                        valid = False

                if valid:
                    queue = [0] * n_dest
                    for e, t in enumerate(events):
                        for a, cnt in arr_by_time_a.get(t, ()):
                            queue[a] += cnt
                        bd = board_by_dep.get(t)
                        if bd:
                            for a, q in bd.items():
                                queue[a] -= q
                                if queue[a] < 0:
                                    valid = False
                                    break
                        if not valid:
                            break
                        if e < n_events - 1:
                            base = e * n_dest
                            for a in range(n_dest):
                                col = q_index[base + a]
                                if queue[a] > 0 and col < 0:
                                    valid = False
                                    break
                                if col >= 0:
                                    hint[col] = float(queue[a])
                            if not valid:
                                break
                    if valid:
                        for v in queue:
                            if v != 0:
                                valid = False
                                break

                if valid:
                    active = 0
                    for t in active_times:
                        active += starts.get(t, 0)
                        active -= ends.get(t, 0)
                        if active < 0 or active > M:
                            valid = False
                            break
                        col = active_col_by_time[t]
                        hint[col] = float(active)
                    if active != 0:
                        valid = False

                if valid:
                    try:
                        start_solution = highspy.HighsSolution()
                        start_solution.col_value = hint
                        h.setSolution(start_solution)
                    except Exception:
                        pass
            except Exception:
                pass

        try:
            del lp
            row_index.clear()
            row_value.clear()
            row_start.clear()
            row_lower.clear()
            row_upper.clear()
            col_cost.clear()
            col_lower.clear()
            col_upper.clear()
        except Exception:
            pass

        run_rem = min(time_limit, hard_end - time.monotonic() - 0.12)
        if run_rem <= 0.05:
            return None, None, False
        try:
            h.setOptionValue("time_limit", float(run_rem))
        except Exception:
            pass

        if kill_at is None:
            kill_at = time.monotonic() + run_rem + 1.5
        status_optimal, sol_vector = _run_mip_killable(h, n_cols, kill_at)
        n_by_cell = None
        rounded_n_values = None
        valid_solution_found = False
        ret_snap = None
        ret_obj = None

        def try_candidate(q_map_arg):
            nonlocal valid_solution_found, ret_snap, ret_obj
            if q_map_arg is None:
                return False
            if not _validate_q(q_map_arg, n_by_cell, totals_a, arr_by_time_a, events, n_routes, n_dest, C):
                return False
            cand_snap = _mip_to_snapshot(n_by_cell, q_map_arg, events, mip_routes, active_dests, C)
            if cand_snap is None:
                return False
            if assign_vehicles(cand_snap, M, routes) is None:
                return False
            obj = snapshot_cost(cand_snap, routes, Ww, Wr, A_const_holder[0])
            if obj is None:
                return False
            valid_solution_found = True
            if ret_obj is None or obj < ret_obj:
                ret_obj = obj
                ret_snap = cand_snap
            return True

        # A_const is not in ctx; derive it from arrivals and totals.
        A_const_holder = [0]
        for pairs in arr_by_dest:
            A_const_holder[0] += sum(t * c for t, c in pairs)

        if sol_vector is not None:
            n_by_cell, rounded_n_values = _rounded_n(sol_vector, int_cols, n_meta_cells)
            if n_by_cell is not None:
                q_map = _extract_q_from_sol(sol_vector, q_meta_cols, q_meta_cells, q_meta_as, n_by_cell, C)
                if q_map is not None:
                    try_candidate(q_map)

        if (
            not valid_solution_found
            and n_by_cell is not None
            and rounded_n_values is not None
            and time.monotonic() < hard_end - 0.25
        ):
            fixed = _fix_n_bounds(h, int_cols, rounded_n_values)
            if fixed:
                try:
                    h.setOptionValue("solver", "simplex")
                except Exception:
                    pass
                rem = min(3.0, hard_end - time.monotonic() - 0.15)
                if rem > 0.08:
                    try:
                        h.setOptionValue("time_limit", float(rem))
                    except Exception:
                        pass
                    try:
                        h.run()
                    except Exception:
                        pass
                    sol2 = _get_col_solution(h, n_cols)
                    if sol2 is not None:
                        q2 = _extract_q_from_sol(sol2, q_meta_cols, q_meta_cells, q_meta_as, n_by_cell, C)
                        if q2 is not None:
                            try_candidate(q2)

        if not valid_solution_found and n_by_cell is not None and time.monotonic() < hard_end - 0.20:
            total_passengers = sum(totals_a)
            q3 = _mincost_flow_q(
                n_by_cell, events, n_routes, mip_routes, arr_by_dest, n_dest, C, Ww, Wr, total_passengers, hard_end - 0.08
            )
            if q3 is not None:
                try_candidate(q3)

        if ret_snap is not None:
            return ret_snap, ret_obj, bool(status_optimal and valid_solution_found)
        return None, None, False

    except Exception:
        return None, None, False


# ----------------------------------------------------------------------
# Main solver
# ----------------------------------------------------------------------


def solve(instance: dict, time_limit_s: int) -> dict:
    t0 = time.monotonic()
    T = float(time_limit_s)
    # The heuristic pipeline runs with both CPUs for as long as it needs (its exact MIP phase included), and the
    # Sub #1 aggregate time-expanded MIP then takes whatever is left, warm-started from the pipeline's trips.
    # Sub #3 gave the pipeline 55 % of the minute; with the whole minute its exact phase gets 21 s instead of 13
    # and its final plan is 0-11 % cheaper on every benchmark but two, where the MIP child makes up for it.
    hard = t0 + max(0.8, min(T - 1.5, T * 0.88))
    Tf = T
    if Tf >= 5.0:
        budget = max(0.8, min(Tf - 1.5, Tf * 0.88))
    else:
        budget = max(0.05, min(Tf * 0.75, Tf - 0.05))
    deadline = t0 + budget

    def empty_solution():
        return {"objective_value": 0, "trips": []}

    def solve_inner():
        M = int(instance["fleet_size"])
        C = int(instance["capacity"])
        Ww = int(instance["wait_weight"])
        Wr = int(instance["ride_weight"])
        L = int(instance["last_departure"])
        arrivals = instance.get("arrivals", [])
        if not arrivals:
            return empty_solution()

        J = len(arrivals[0]["counts"])
        tmp = [None] * J
        A_const = 0

        for rec in arrivals:
            tt = int(rec["time"])
            counts = rec["counts"]
            row_sum = 0
            for j, c in enumerate(counts):
                ci = int(c)
                if ci > 0:
                    row_sum += ci
                    d = tmp[j]
                    if d is None:
                        d = {}
                        tmp[j] = d
                    d[tt] = d.get(tt, 0) + ci
            A_const += tt * row_sum

        arr_times = []
        arr_counts = []
        arr_cum = []
        total_demand = [0] * J

        for j in range(J):
            dct = tmp[j]
            if not dct:
                arr_times.append([])
                arr_counts.append([])
                arr_cum.append([])
                continue
            items = sorted(dct.items())
            ts = []
            cs = []
            cc = []
            run = 0
            for tt, q in items:
                ts.append(tt)
                cs.append(q)
                run += q
                cc.append(run)
            arr_times.append(ts)
            arr_counts.append(cs)
            arr_cum.append(cc)
            total_demand[j] = run

        grand_total = sum(total_demand)
        if grand_total == 0:
            return empty_solution()

        routes, allowed, route_candidates = build_routes(instance, total_demand, J, C)
        if not allowed:
            return empty_solution()

        for j in range(J):
            if total_demand[j] > 0 and not route_candidates[j]:
                return empty_solution()

        active_dests = [j for j in range(J) if total_demand[j] > 0]
        rng = random.Random(1234567)

        best_snapshot = None
        best_obj = None
        baseline_snapshot = None
        snapshot_pool = []

        def consider_snapshot(snap, validate=False):
            nonlocal best_snapshot, best_obj, baseline_snapshot
            if snap is None:
                return False
            try:
                obj = snapshot_cost(snap, routes, Ww, Wr, A_const)
            except Exception:
                return False
            if obj is None:
                return False
            if validate:
                if assign_vehicles(snap, M, routes) is None:
                    return False
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_snapshot = snap
                if baseline_snapshot is None:
                    baseline_snapshot = snap
                if len(snapshot_pool) < 6:
                    snapshot_pool.append(snap)
                else:
                    snapshot_pool[1 + (len(snapshot_pool) % 5)] = snap
                return True
            return False

        # Baseline fallback first: c01-style urgent-first backward constructor.
        base_records = construct_backward(
            M,
            C,
            L,
            J,
            routes,
            allowed,
            route_candidates,
            arr_times,
            arr_counts,
            total_demand,
            active_dests,
            mode=0,
            pack_mode=0,
            pack_limit=None,
            randomize=False,
            rng=None,
            hard_end=deadline - 0.20,
        )
        if base_records is not None:
            snap = _records_to_snapshot(base_records, routes, C)
            if snap is not None:
                consider_snapshot(snap, validate=True)

        if baseline_snapshot is None:
            for mode0 in (2, 1, 3):
                rec = construct_backward(
                    M,
                    C,
                    L,
                    J,
                    routes,
                    allowed,
                    route_candidates,
                    arr_times,
                    arr_counts,
                    total_demand,
                    active_dests,
                    mode=mode0,
                    pack_mode=0,
                    pack_limit=None,
                    randomize=False,
                    rng=None,
                    hard_end=deadline - 0.20,
                )
                if rec is not None:
                    snap = _records_to_snapshot(rec, routes, C)
                    if snap is not None and consider_snapshot(snap, validate=True):
                        if baseline_snapshot is None:
                            baseline_snapshot = snap
                        break

        # Additional deterministic and randomized constructors.
        extra_end = min(deadline - 0.25, time.monotonic() + max(0.25, min(2.0, budget * 0.14)))
        if best_snapshot is None:
            extra_end = deadline - 0.25

        c01_cases = [
            (1, 0, None),
            (2, 0, None),
            (3, 0, None),
            (4, 0, None),
            (5, 0, None),
            (0, 1, None),
            (1, 1, None),
        ]
        for md, pmode, plim in c01_cases:
            if time.monotonic() >= extra_end:
                break
            rec = construct_backward(
                M,
                C,
                L,
                J,
                routes,
                allowed,
                route_candidates,
                arr_times,
                arr_counts,
                total_demand,
                active_dests,
                mode=md,
                pack_mode=pmode,
                pack_limit=plim,
                randomize=False,
                rng=None,
                hard_end=extra_end,
            )
            if rec is not None:
                snap = _records_to_snapshot(rec, routes, C)
                consider_snapshot(snap, validate=True)

        anchor_cases = [
            (1, True, False),
            (0, True, False),
            (2, True, False),
            (3, True, False),
            (1, True, True),
        ]
        for md, pfull, rnd in anchor_cases:
            if time.monotonic() >= extra_end:
                break
            rec = construct_backward_anchor(
                M,
                C,
                L,
                J,
                routes,
                route_candidates,
                arr_times,
                arr_counts,
                total_demand,
                md,
                pfull,
                rnd,
                rng,
                hard_end=extra_end,
            )
            if rec is not None:
                snap = _records_to_snapshot(rec, routes, C)
                consider_snapshot(snap, validate=True)

        if best_snapshot is not None and time.monotonic() < deadline - 0.25:
            opt_end = min(deadline - 0.25, time.monotonic() + max(0.15, min(0.8, budget * 0.04)))
            opt_snap = optimize_routes_snapshot(best_snapshot, routes, route_candidates, M, opt_end)
            consider_snapshot(opt_snap, validate=False)

        # Prepare exact event-MIP structure if size permits.
        mip_ctx = None
        if time.monotonic() < deadline - 0.30:
            prep_end = min(deadline - 0.25, time.monotonic() + max(0.08, min(0.8, budget * 0.05)))
            mip_ctx = prepare_mip(routes, allowed, arr_times, arr_counts, total_demand, M, C, L, T, prep_end)

        # State-based VND + ALNS on the best constructive incumbent.
        if best_snapshot is not None and time.monotonic() < deadline - 0.30:
            N = len(best_snapshot)
            run_state = True
            if N <= 2:
                run_state = False
            if N <= 15 and mip_ctx is not None:
                run_state = False

            if run_state:
                now = time.monotonic()
                if mip_ctx is not None:
                    if N <= 400:
                        cap = min(4.0, budget * 0.22)
                        if cap < 0.8:
                            cap = 0.8
                    elif N <= 1200:
                        cap = min(2.0, budget * 0.12)
                    else:
                        cap = min(1.2, budget * 0.08)
                else:
                    if N <= 400:
                        cap = min(5.0, budget * 0.25)
                    elif N <= 1500:
                        cap = min(3.5, budget * 0.20)
                    else:
                        cap = min(2.2, budget * 0.12)

                alns_end = min(deadline - 0.30, now + max(0.15, cap))
                new_snap, new_obj = run_alns(
                    best_snapshot,
                    best_obj,
                    alns_end,
                    M,
                    C,
                    Ww,
                    Wr,
                    L,
                    J,
                    routes,
                    arr_times,
                    arr_cum,
                    total_demand,
                    A_const,
                    route_candidates,
                    rng,
                )
                if new_snap is not None and new_obj is not None and new_obj < best_obj:
                    consider_snapshot(new_snap, validate=False)

        # Exact MIP phase (warm-started from the best heuristic). HiGHS honours its time limit only between root
        # cut rounds, and one LP re-solve of a big model takes 10-15 s: this phase can end about 15 s after its
        # limit (35 s into the minute at worst on a benchmark), which the rest of the minute still absorbs.
        proved_optimal = False
        if mip_ctx is not None and time.monotonic() < deadline - 0.30:
            now = time.monotonic()
            Ncur = len(best_snapshot) if best_snapshot is not None else 0

            if best_snapshot is None:
                mip_allow = deadline - 0.25 - now
            elif Ncur <= 15:
                mip_allow = deadline - 0.25 - now
            elif Ncur <= 80:
                # Few trips: the earlier schedule stays; the long run below has only been shown to pay on models
                # with hundreds of trips (A2), and it costs the MIP child its seconds.
                mip_allow = min(deadline - 0.25 - now, max(3.0, budget * 0.35))
            elif Ncur <= 400:
                mip_allow = min(deadline - 0.25 - now, max(3.0, budget * 0.58))
            elif Ncur <= 1200:
                mip_allow = min(deadline - 0.25 - now, max(2.5, budget * 0.50))
            elif Ncur <= 2500:
                mip_allow = min(deadline - 0.25 - now, max(1.5, budget * 0.20))
            else:
                mip_allow = 0.0

            if mip_allow > 0.15:
                mip_end = min(deadline - 0.25, now + mip_allow)
                # A_const and arrival arrays are captured through closure below.
                ctx_local = mip_ctx
                # Inject the local arrival arrays into helper scope via globals
                # avoided; use a tiny wrapper object replacement.
                global _MIP_ARR_TIMES_CACHE
                _MIP_ARR_TIMES_CACHE = (arr_times, arr_counts)
                # The exact phase may run up to 14 s past its limit (the cut round in progress then is where the
                # big models improve), but never past 0.615 of the limit: the MIP child keeps its seconds.
                cand_snap, cand_obj, proved_optimal = solve_mip(
                    ctx_local,
                    routes,
                    M,
                    C,
                    Ww,
                    Wr,
                    L,
                    best_snapshot,
                    best_obj,
                    mip_end - time.monotonic(),
                    deadline - 0.12,
                    kill_at=min(mip_end + 14.0, t0 + 0.615 * T),
                )
                if cand_snap is not None and cand_obj is not None:
                    if best_obj is None or cand_obj < best_obj:
                        consider_snapshot(cand_snap, validate=True)

        # If MIP was not provably optimal, use remaining time for a short polish.
        if not proved_optimal and best_snapshot is not None and time.monotonic() < deadline - 0.45:
            Ncur = len(best_snapshot)
            if Ncur <= 900:
                remain = deadline - 0.25 - time.monotonic()
                polish_cap = min(1.5, max(0.15, remain * 0.45))
                polish_end = min(deadline - 0.25, time.monotonic() + polish_cap)
                new_snap, new_obj = run_alns(
                    best_snapshot,
                    best_obj,
                    polish_end,
                    M,
                    C,
                    Ww,
                    Wr,
                    L,
                    J,
                    routes,
                    arr_times,
                    arr_cum,
                    total_demand,
                    A_const,
                    route_candidates,
                    rng,
                )
                if new_snap is not None and new_obj is not None and new_obj < best_obj:
                    consider_snapshot(new_snap, validate=False)

        # Final independent materialization and exact objective recomputation.
        candidates = []
        if best_snapshot is not None:
            candidates.append(best_snapshot)
        if baseline_snapshot is not None and baseline_snapshot is not best_snapshot:
            candidates.append(baseline_snapshot)
        for snap in reversed(snapshot_pool):
            candidates.append(snap)

        seen_ids = set()
        best_sol = None
        for snap in candidates:
            ident = id(snap)
            if ident in seen_ids:
                continue
            seen_ids.add(ident)
            try:
                sol = materialize_verified(snap, M, C, Ww, Wr, L, J, routes, arr_times, arr_cum, total_demand, A_const)
            except Exception:
                continue
            if sol is not None:
                best_sol = sol
                break

        # The MIP child starts from the pipeline's trips and runs until the deadline; its plan is re-verified
        # here, and the cheaper of the two verified solutions wins. Its result follows its warm start far more
        # than its seconds: started from the heuristic's trips before the exact phase, with 47 s, it ended 7-12 %
        # above what it reaches from the exact phase's trips with 13 s (benchmarks A2 and S4).
        handles = []
        if best_sol is not None and best_sol["trips"]:
            left = hard - time.monotonic()
            if left >= 6.0:
                handles.append(_start_agg_mip(instance, best_sol["trips"], left - 1.5, threads=2))
        for result in _finish_agg_mip(handles, hard - 0.8):
            if isinstance(result, dict) and isinstance(result.get("trips"), list):
                agg_obj = _verify_trips_cost(instance, result["trips"])
                if agg_obj is not None and (best_sol is None or agg_obj < best_sol["objective_value"]):
                    best_sol = {"objective_value": int(agg_obj), "trips": result["trips"]}
        if best_sol is not None:
            return best_sol

        return empty_solution()

    try:
        return solve_inner()
    except Exception:
        return empty_solution()
    finally:
        _abandon_agg_mip()


# Arrival-array handoff used only by the internal MIP routine.
_MIP_ARR_TIMES_CACHE = None

# Path of the instance file when run from the command line; lets the agg_mip child reuse it instead of a copy.
_INSTANCE_PATH = None

if __name__ == "__main__":
    import argparse

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    _INSTANCE_PATH = args.instance
    with open(args.instance) as file:
        instance = json.load(file)

    solution = solve(instance, int(args.time_limit))

    with open(args.output, "w") as file:
        json.dump(solution, file, default=_plain, allow_nan=False)
