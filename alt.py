"""ALT (A*, Landmarks, Triangle inequality) and related search tools.

Built on top of the CS 5100 Problem Set 3 framework (util.py, mapUtil.py).
Every search below runs through the same UniformCostSearch class via the
AStarProblem reweighting, so "nodes expanded" is measured identically
for all methods.
"""
import heapq
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from mapUtil import CityMap, computeDistance, createSanJoseMap
from util import Heuristic, SearchProblem, State, UniformCostSearch


# ----------------------------------------------------------------------------
# Graph helpers

def dijkstra_all(cityMap: CityMap, source: str) -> Dict[str, float]:
    """Exact shortest distance from `source` to every reachable location."""
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in cityMap.distances[u].items():
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def largest_component(cityMap: CityMap) -> List[str]:
    seen, best = set(), []
    for s in cityMap.distances:
        if s in seen:
            continue
        comp, stack = [s], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            for v in cityMap.distances[u]:
                if v not in seen:
                    seen.add(v)
                    comp.append(v)
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    # sorted: node order from the map parser depends on Python's hash seed
    return sorted(best)


# ----------------------------------------------------------------------------
# Landmark preprocessing

class Landmarks:
    """Exact distances from k landmark nodes to every node of the component."""

    def __init__(self, cityMap: CityMap, nodes: Sequence[str], strategy: str, seed: int = 0):
        self.cityMap = cityMap
        self.strategy = strategy
        t0 = time.perf_counter()
        pool = list(nodes)
        self.k = 0
        self.dist: List[Dict[str, float]] = []
        self.ids: List[str] = []
        self._build(pool, seed)
        self.preprocess_seconds = time.perf_counter() - t0

    def _build(self, pool, seed):
        raise NotImplementedError

    def add(self, node: str):
        self.ids.append(node)
        self.dist.append(dijkstra_all(self.cityMap, node))

    @property
    def memory_entries(self) -> int:
        return sum(len(d) for d in self.dist)

    def lower_bound(self, v: str, t: str) -> float:
        """max_L |d(L,t) - d(L,v)|  (triangle inequality, undirected graph)."""
        best = 0.0
        for d in self.dist:
            diff = d[t] - d[v]
            if diff < 0:
                diff = -diff
            if diff > best:
                best = diff
        return best


def make_landmarks(cityMap, nodes, k, strategy, seed=0) -> Landmarks:
    """strategy: 'random' or 'farthest' (farthest-point selection)."""
    class _L(Landmarks):
        def _build(self, pool, seed):
            rng = random.Random(seed)
            if strategy == "random":
                for n in rng.sample(pool, k):
                    self.add(n)
            elif strategy == "farthest":
                first = rng.choice(pool)
                # start from the node farthest from a random seed node
                d0 = dijkstra_all(cityMap, first)
                cur = max(pool, key=lambda n: d0[n])
                self.add(cur)
                mind = dict(self.dist[0])
                while len(self.ids) < k:
                    cur = max(pool, key=lambda n: mind[n])
                    self.add(cur)
                    for n, dd in self.dist[-1].items():
                        if dd < mind[n]:
                            mind[n] = dd
            else:
                raise ValueError(strategy)
    return _L(cityMap, nodes, strategy, seed)


# ----------------------------------------------------------------------------
# Search problems / heuristics

class PointToPoint(SearchProblem):
    """Shortest path between two specific locations."""

    def __init__(self, start: str, goal: str, cityMap: CityMap):
        self.start, self.goal, self.cityMap = start, goal, cityMap

    def startState(self):
        return State(self.start)

    def isEnd(self, state):
        return state.location == self.goal

    def successorsAndCosts(self, state):
        return [(n, State(n), d) for n, d in self.cityMap.distances[state.location].items()]


class ZeroHeuristic(Heuristic):
    def evaluate(self, state):
        return 0.0


class StraightLine(Heuristic):
    def __init__(self, goal: str, cityMap: CityMap):
        self.g = cityMap.geoLocations[goal]
        self.cityMap = cityMap

    def evaluate(self, state):
        return computeDistance(self.cityMap.geoLocations[state.location], self.g)


class ALT(Heuristic):
    def __init__(self, goal: str, lm: Landmarks):
        self.goal, self.lm = goal, lm

    def evaluate(self, state):
        return self.lm.lower_bound(state.location, self.goal)


class Scaled(Heuristic):
    """Weighted A*: h' = w * h  (w > 1 is inadmissible, fast, suboptimal)."""

    def __init__(self, base: Heuristic, w: float):
        self.base, self.w = base, w

    def evaluate(self, state):
        return self.w * self.base.evaluate(state)


class Waypoints(SearchProblem):
    """Start -> goal visiting every waypoint location, in any order.

    State = (location, frozenset of visited waypoint indices as a sorted tuple).
    """

    def __init__(self, start, waypoints: Sequence[str], goal, cityMap):
        self.start, self.goal, self.cityMap = start, goal, cityMap
        self.waypoints = tuple(waypoints)
        self.index = {w: i for i, w in enumerate(self.waypoints)}

    def _cover(self, loc, covered):
        i = self.index.get(loc)
        if i is None or i in covered:
            return covered
        return tuple(sorted(covered + (i,)))

    def startState(self):
        return State(self.start, self._cover(self.start, ()))

    def isEnd(self, state):
        return state.location == self.goal and len(state.memory) == len(self.waypoints)

    def successorsAndCosts(self, state):
        return [(n, State(n, self._cover(n, state.memory)), d)
                for n, d in self.cityMap.distances[state.location].items()]


class WaypointALT(Heuristic):
    """Admissible even though the visiting order is unknown.

    For every unvisited waypoint w the path must pass through w, so
        h_w(v) = LB(v, w) + LB(w, goal)
    is a lower bound on the remaining cost; the heuristic is the max over w
    (and over the plain LB(v, goal)).  A max of admissible bounds is admissible.
    """

    def __init__(self, problem: Waypoints, lm: Landmarks):
        self.p, self.lm = problem, lm
        # LB(w, goal) never changes, precompute once per query
        self.w2g = {w: lm.lower_bound(w, problem.goal) for w in problem.waypoints}

    def evaluate(self, state):
        v = state.location
        best = self.lm.lower_bound(v, self.p.goal)
        for i, w in enumerate(self.p.waypoints):
            if i in state.memory:
                continue
            val = self.lm.lower_bound(v, w) + self.w2g[w]
            if val > best:
                best = val
        return best


class WaypointStraight(Heuristic):
    """Same construction as WaypointALT but with straight-line bounds."""

    def __init__(self, problem: Waypoints, cityMap):
        self.p, self.m = problem, cityMap
        g = lambda x: cityMap.geoLocations[x]
        self.d = lambda a, b: computeDistance(g(a), g(b))
        self.w2g = {w: self.d(w, problem.goal) for w in problem.waypoints}

    def evaluate(self, state):
        v = state.location
        best = self.d(v, self.p.goal)
        for i, w in enumerate(self.p.waypoints):
            if i in state.memory:
                continue
            val = self.d(v, w) + self.w2g[w]
            if val > best:
                best = val
        return best


# ----------------------------------------------------------------------------
# A* as uniform cost search on reweighted edges

class AStarProblem(SearchProblem):
    """Wraps `problem` so that UCS on it behaves like A* with `heuristic`.

    Edge cost c(s, s') becomes c(s, s') + h(s') - h(s); along any path the extra
    terms telescope to h(end) - h(start), so UCS pops states in order of g + h.
    """

    def __init__(self, problem: SearchProblem, heuristic: Heuristic):
        self.problem, self.h = problem, heuristic

    def startState(self):
        return self.problem.startState()

    def isEnd(self, state):
        return self.problem.isEnd(state)

    def successorsAndCosts(self, state):
        here = self.h.evaluate(state)
        return [(a, nxt, c + self.h.evaluate(nxt) - here)
                for a, nxt, c in self.problem.successorsAndCosts(state)]


# ----------------------------------------------------------------------------
# Running a search

def run(problem: SearchProblem, heuristic: Optional[Heuristic] = None):
    """Run UCS (heuristic None) or A* (via the PS3 reduction).  Returns dict."""
    ucs = UniformCostSearch(verbose=0)
    p = problem if heuristic is None else AStarProblem(problem, heuristic)
    t0 = time.perf_counter()
    ucs.solve(p)
    dt = time.perf_counter() - t0
    if ucs.actions is None:
        return dict(nodes=ucs.numStatesExplored, seconds=dt, cost=None, path=None, explored=set())
    # With the reduction, pathCost includes heuristic telescoping; recompute true cost.
    path = [problem.startState().location] + list(ucs.actions)
    cm = problem.cityMap
    cost = sum(cm.distances[a][b] for a, b in zip(path, path[1:]))
    return dict(nodes=ucs.numStatesExplored, seconds=dt, cost=cost, path=path,
                explored=set(ucs.pastCosts))
