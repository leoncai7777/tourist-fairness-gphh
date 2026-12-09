"""
Multi-visitor simulation of one day in Verona, and its scoring.

A day holds every visitor of a date. Visitors with two or more observed stops are evaluated and,
in this study, all of them follow a policy: their first stop is the observed one, and each later
stop is chosen by the policy when a visit ends. Everyone else (one-stop visitors) keeps the observed
entries as background. Crowding, route value V, the relative value R_v and the daily Gini G_hat
follow the problem definition.

    world = World.load()                     # prepared tables of data.py
    day = world.day(date)
    result = simulate(day, policy, replicate)
    result.mean_r, result.g_hat
"""

import heapq
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import data

ALPHA, BETA = 0.25, 0.5      # weights on crowding and on walking hours
STAY_SD = 0.2                # stay = d (1 + 0.2 z), at least 1 minute
STAYS, CHOICES = 101, 202    # stream labels of the random generators
VISIT_END, ARRIVAL, START, DECISION = 0, 1, 2, 3   # event order at equal times


# ---------------------------------------------------------------- the inputs of a day

class World:
    """Prepared tables shared by every day: sites, hours, availability, visitors and their entries."""

    def __init__(self, sites, hours, visitors, visits, available, walk):
        self.ids = np.array(sorted(sites.index))                 # site ids ascending = site index order
        s = sites.loc[self.ids]
        self.A, self.d, self.peak = s.A.to_numpy(float), s.d.to_numpy(float), s.usual_peak.to_numpy(float)
        self.yearly = dict(zip(self.ids, zip(s.o, s.c)))
        self.hours = {(i, m): (o, c) for i, m, o, c in zip(hours.site, hours.month, hours.o, hours.c)}
        self.walk = np.array([[walk[(a, b)] for b in self.ids] for a in self.ids], float)
        self.index = {i: k for k, i in enumerate(self.ids)}
        self.available = available
        self.visitors = {date: g for date, g in visitors.groupby("date")}
        self.visits = {date: g for date, g in visits.groupby("date")}

    @classmethod
    def load(cls, folder=data.OUT):
        sites = pd.read_csv(folder / "sites.csv", index_col="site")
        hours = pd.read_csv(folder / "site_hours.csv")
        visitors = pd.read_csv(folder / "visitors.csv.gz", parse_dates=["date"])
        visits = pd.read_csv(folder / "visits.csv.gz", parse_dates=["date"])
        av = pd.read_csv(folder / "available_sites.csv", parse_dates=["date"])
        available = {date: list(g.site) for date, g in av.groupby("date")}
        return cls(sites, hours, visitors, visits, available, data.load_walk())

    def day(self, date):
        return Day(self, pd.Timestamp(date))


class Day:
    """One date: site arrays for its month, the visitors in a fixed order, and their observed entries."""

    def __init__(self, world, date):
        self.world, self.date = world, date
        w = world
        self.n_sites = len(w.ids)
        hours = [w.hours.get((i, date.month), w.yearly[i]) for i in w.ids]
        self.o = np.array([h[0] for h in hours], float)
        self.c = np.array([h[1] for h in hours], float)
        self.available = np.isin(w.ids, w.available.get(date, []))
        people = w.visitors[date].sort_values("visitor").reset_index(drop=True)   # index = visitor index
        self.n = len(people)
        self.start = people.start.to_numpy(float)
        self.budget = people.budget.to_numpy(float)
        self.limit = people.stops.to_numpy(int)
        self.evaluated = self.limit >= 2
        position = dict(zip(people.visitor, range(self.n)))
        v = w.visits[date].sort_values(["visitor", "stop"])
        k = v.visitor.map(position).to_numpy()
        site = v.site.map(w.index).to_numpy()
        t = v.t.to_numpy(float)
        end = data.occupancy_intervals(v, pd.Series(w.d, index=w.ids)).end.to_numpy(float)
        self.routes = [[] for _ in range(self.n)]          # observed (site index, entry, interval end)
        for kk, ss, tt, ee in zip(k, site, t, end):
            self.routes[kk].append((int(ss), tt, ee))
        self.observed = self._replay()

    def _replay(self):
        """Observed day: hourly crowding of all intervals, and each visitor's A, C and walking hours."""
        intervals = [(s, t, e) for route in self.routes for (s, t, e) in route]
        crowd = Crowding(intervals, self.world.peak)
        A, C, T = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        for v, route in enumerate(self.routes):
            sites = [s for s, _, _ in route]
            A[v] = self.world.A[sites].sum()
            C[v] = sum(crowd.at(s, t) for s, t, _ in route)
            T[v] = sum(self.world.walk[a, b] for a, b in zip(sites, sites[1:])) / 60
        x = np.bincount([s for s, _, _ in intervals], minlength=self.n_sites)
        return Components(A, C, T, x)


# ---------------------------------------------------------------- scoring

class Crowding:
    """C[i, h] = person-minutes at site i in hour h / 60 / usual peak of i."""

    def __init__(self, intervals, peak):
        self.table = {}
        for s, start, end in intervals:
            for h in range(int(start // 60), int(np.ceil(end / 60)) + 1):
                minutes = min(end, 60 * (h + 1)) - max(start, 60 * h)
                if minutes > 0:
                    self.table[(s, h)] = self.table.get((s, h), 0.0) + minutes
        self.peak = peak

    def at(self, site, t):
        """Crowding at the hour in which time t falls."""
        return self.table.get((site, int(t // 60)), 0.0) / 60 / self.peak[site]


@dataclass
class Components:
    A: np.ndarray      # attractiveness of the route
    C: np.ndarray      # crowding met, summed over the visits
    T: np.ndarray      # walking hours
    x: np.ndarray      # entries per site over the day

    def value(self, alpha=ALPHA, beta=BETA):
        return self.A - alpha * self.C - beta * self.T


def gini_hat(x):
    return data.gini_hat(x)


@dataclass
class Result:
    r: np.ndarray            # R_v of every evaluated visitor (0 = own route)
    g_hat: float             # G_hat of the day's entries over the available sites
    new: Components
    stops: np.ndarray        # stops on the new route, per visitor
    end_reason: list

    @property
    def mean_r(self):
        return float(self.r.mean())


# ---------------------------------------------------------------- the engine

class State:
    """What a policy may read at a decision: the clock, site counts so far and the visitor's own state."""

    def __init__(self, day):
        self.day = day
        self.inside = np.zeros(day.n_sites)
        self.on_way = np.zeros(day.n_sites)
        self.entries = np.zeros(day.n_sites)
        self.now = 0.0
        self.visitor = None
        self.here = None
        self.stops = 0

    def feasible(self, v, here, visited):
        """Available, not yet visited, the expected visit ends before closing and within the budget."""
        day = self.day
        start = np.maximum(self.now + day.world.walk[here], day.o)
        finish = start + day.world.d
        ok = day.available & (finish <= day.c) & (finish <= day.start[v] + day.budget[v])
        ok[list(visited)] = False
        return np.flatnonzero(ok)


def stay_table(day, replicate):
    """Standard normal values z[v, j], drawn before the day from (date, replicate)."""
    rng = np.random.default_rng([STAYS, day.date.toordinal(), replicate])
    return rng.standard_normal((day.n, day.n_sites))


def simulate(day, policy, replicate=0, alpha=ALPHA, beta=BETA):
    """Run one day with a policy for every evaluated visitor. policy(state, candidates) returns
    one candidate site index; the observed-order control may return None to end the visitor's day."""
    w = day.world
    z = stay_table(day, replicate)
    state = State(day)
    if hasattr(policy, "reset"):
        policy.reset(day, replicate)
    heap, intervals = [], []
    route = [[] for _ in range(day.n)]             # (site, start of visit, stay)
    walked = np.zeros(day.n)
    place = np.full(day.n, -1)
    visited = [set() for _ in range(day.n)]
    reason = [""] * day.n

    for v in range(day.n):
        if day.evaluated[v]:
            s, t, _ = day.routes[v][0]                    # the first stop is given
            heapq.heappush(heap, (t, START, v, 0, s, True))
        else:
            for k, (s, t, e) in enumerate(day.routes[v]):   # background: fixed entries and exits
                heapq.heappush(heap, (t, START, v, k, s, False))
                if e > t:
                    heapq.heappush(heap, (e, VISIT_END, v, k, s, False))
                intervals.append((s, t, e))
            reason[v] = "background"

    while heap:
        t, kind, v, k, s, follower = heapq.heappop(heap)
        state.now = t
        if not follower:
            if kind == START:
                state.entries[s] += 1
                if day.routes[v][k][2] > t:
                    state.inside[s] += 1
            else:
                state.inside[s] -= 1
            continue
        if kind == START:
            stay = max(1.0, w.d[s] * (1 + STAY_SD * z[v, s]))
            state.inside[s] += 1
            state.entries[s] += 1
            visited[v].add(s)
            place[v] = s
            route[v].append((s, t, stay))
            heapq.heappush(heap, (t + stay, VISIT_END, v, k, s, True))
        elif kind == VISIT_END:
            state.inside[s] -= 1
            heapq.heappush(heap, (t, DECISION, v, k, s, True))
        elif kind == ARRIVAL:
            state.on_way[s] -= 1
            heapq.heappush(heap, (max(t, day.o[s]), START, v, k, s, True))
        else:  # DECISION
            if len(route[v]) >= day.limit[v]:
                reason[v] = "limit"
                continue
            state.visitor, state.here, state.stops = v, place[v], len(route[v])
            candidates = state.feasible(v, place[v], visited[v])
            if candidates.size == 0:
                reason[v] = "none feasible"
                continue
            j = policy(state, candidates)
            if j is None:
                reason[v] = "no observed stop left"
                continue
            state.on_way[j] += 1
            walked[v] += w.walk[place[v], j]
            heapq.heappush(heap, (t + w.walk[place[v], j], ARRIVAL, v, k + 1, int(j), True))

    # every visitor has left and no one is on the way at the end of the day
    assert np.all(np.abs(state.inside) < 1e-9) and np.all(state.on_way == 0), "counts not conserved"
    assert all(len(route[v]) <= day.limit[v] for v in range(day.n) if day.evaluated[v]), "stop limit exceeded"
    for v in range(day.n):
        for s, start, stay in route[v]:
            intervals.append((s, start, start + stay))
    crowd = Crowding(intervals, w.peak)
    A, C = np.zeros(day.n), np.zeros(day.n)
    for v in range(day.n):
        if day.evaluated[v]:
            A[v] = sum(w.A[s] for s, _, _ in route[v])
            C[v] = sum(crowd.at(s, start) for s, start, _ in route[v])
    new = Components(A, C, walked / 60, state.entries.copy())
    old = day.observed
    ev = day.evaluated
    # R_v = (V(new) - V(old)) / A(old): 0 = as good as the visitor's own route (no +1 since 9 Dec 2026)
    r = (new.value(alpha, beta)[ev] - old.value(alpha, beta)[ev]) / old.A[ev]
    g = gini_hat(state.entries[day.available])
    stops = np.array([len(x) for x in route])
    return Result(r, g, new, stops, reason)


# ---------------------------------------------------------------- reference policies

def pop(state, candidates):
    """POP: the most attractive feasible site (ties: lowest site id)."""
    return candidates[np.argmax(state.day.world.A[candidates])]


def least(state, candidates):
    """LEAST: the feasible site with the fewest entries so far (ties: lowest site id)."""
    return candidates[np.argmin(state.entries[candidates])]


class ObservedOrder:
    """Control: the next observed stop that is feasible now; stops passed over are dropped."""

    def reset(self, day, replicate):
        self.day, self.position = day, {}

    def __call__(self, state, candidates):
        v, route = state.visitor, self.day.routes[state.visitor]
        k = self.position.get(v, 1)
        allowed = set(candidates.tolist())
        while k < len(route):
            s = route[k][0]
            k += 1
            if s in allowed:
                self.position[v] = k
                return s
        self.position[v] = k
        return None


class RandomNext:
    """A random feasible site, from its own stream keyed by (date, replicate)."""

    def reset(self, day, replicate):
        self.rng = np.random.default_rng([CHOICES, day.date.toordinal(), replicate])

    def __call__(self, state, candidates):
        return candidates[self.rng.integers(candidates.size)]
