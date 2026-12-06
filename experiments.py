"""Run all experiments; writes results/*.json.  Usage: python experiments.py"""
import json, random, statistics as st, sys, time
from alt import *

m = createSanJoseMap()
comp = largest_component(m)
N_Q = 200
rng = random.Random(2026)
queries = [tuple(rng.sample(comp, 2)) for _ in range(N_Q)]
OUT = {}

def summarize(rows):
    return dict(nodes_mean=st.mean(r["nodes"] for r in rows),
                nodes_median=st.median(r["nodes"] for r in rows),
                sec_mean=st.mean(r["seconds"] for r in rows))

# ---- E1: main comparison (k=8, farthest-point)
lm8 = make_landmarks(m, comp, 8, "farthest", seed=0)
rows = {"UCS": [], "A* straight-line": [], "A* ALT (k=8)": []}
for a, b in queries:
    p = PointToPoint(a, b, m)
    r = [run(p), run(p, StraightLine(b, m)), run(p, ALT(b, lm8))]
    for key, x in zip(rows, r):
        assert abs(x["cost"] - r[0]["cost"]) < 1e-6, "not optimal!"
        rows[key].append(dict(nodes=x["nodes"], seconds=x["seconds"], cost=x["cost"]))
OUT["E1"] = {k: summarize(v) for k, v in rows.items()}
OUT["E1_raw"] = rows
OUT["E1_preprocess_s"] = lm8.preprocess_seconds
OUT["E1_memory_entries"] = lm8.memory_entries
print("E1", json.dumps(OUT["E1"], indent=1), flush=True)

# ---- E2: k and selection strategy
E2 = []
sub = queries[:100]
for strat in ("random", "farthest"):
    for k in (2, 4, 8, 16):
        seeds = (0, 1, 2) if strat == "random" else (0,)
        per_seed = []
        pre = []
        for sd in seeds:
            lm = make_landmarks(m, comp, k, strat, seed=sd)
            pre.append(lm.preprocess_seconds)
            rr = [run(PointToPoint(a, b, m), ALT(b, lm)) for a, b in sub]
            per_seed.append(st.mean(x["nodes"] for x in rr))
        E2.append(dict(strategy=strat, k=k, nodes_mean=st.mean(per_seed),
                       nodes_seeds=per_seed, preprocess_s=st.mean(pre),
                       memory_entries=k * len(comp)))
        print("E2", E2[-1], flush=True)
OUT["E2"] = E2

# ---- E3: weighted A*
E3 = []
for hname in ("straight-line", "ALT (k=8)"):
    for w in (1.0, 1.2, 1.5, 2.0, 3.0):
        rr, gaps = [], []
        for a, b in sub:
            p = PointToPoint(a, b, m)
            base = StraightLine(b, m) if hname == "straight-line" else ALT(b, lm8)
            opt = run(p, base)["cost"] if w == 1.0 else None
            x = run(p, Scaled(base, w))
            rr.append(x)
            gaps.append(x)
        # optimal cost reference from E1 (first 100 queries)
        ref = [OUT["E1_raw"]["UCS"][i]["cost"] for i in range(len(sub))]
        gap = [100 * (x["cost"] - r) / r for x, r in zip(rr, ref)]
        E3.append(dict(heuristic=hname, w=w, nodes_mean=st.mean(x["nodes"] for x in rr),
                       gap_mean_pct=st.mean(gap), gap_max_pct=max(gap)))
        print("E3", E3[-1], flush=True)
OUT["E3"] = E3

# ---- E4: tag query (nearest amenity=food)
food = [n for n, t in m.tags.items() if "amenity=food" in t and n in set(comp)]
class MultiGoal(PointToPoint):
    def __init__(self, start, goals, cityMap):
        super().__init__(start, None, cityMap); self.goals = set(goals)
    def isEnd(self, s): return s.location in self.goals
class MultiALT(Heuristic):
    def __init__(self, goals, lm): self.g, self.lm = goals, lm
    def evaluate(self, s): return min(self.lm.lower_bound(s.location, g) for g in self.g)
class MultiSL(Heuristic):
    def __init__(self, goals): self.g = goals
    def evaluate(self, s): return min(computeDistance(m.geoLocations[s.location], m.geoLocations[g]) for g in self.g)
E4 = {"UCS": [], "A* straight-line": [], "A* ALT (k=8)": []}
for a, _ in queries[:100]:
    p = MultiGoal(a, food, m)
    r = [run(p), run(p, MultiSL(food)), run(p, MultiALT(food, lm8))]
    for key, x in zip(E4, r):
        assert abs(x["cost"] - r[0]["cost"]) < 1e-6
        E4[key].append(x)
OUT["E4"] = {k: summarize(v) for k, v in E4.items()}
print("E4", OUT["E4"], flush=True)

# ---- E5: unordered waypoints
lms = [n for n, t in m.tags.items() if any(x.startswith("landmark=") for x in t) and n in set(comp)]
print("landmark locations in component:", len(lms))
rng5 = random.Random(7)
E5 = {"UCS": [], "A* waypoint straight-line": [], "A* waypoint ALT (k=8)": []}
for _ in range(30):
    start = rng5.choice(comp)
    pts = rng5.sample(lms, 4)
    p = Waypoints(start, pts[:3], pts[3], m)
    r = [run(p), run(p, WaypointStraight(p, m)), run(p, WaypointALT(p, lm8))]
    for key, x in zip(E5, r):
        assert abs(x["cost"] - r[0]["cost"]) < 1e-6
        E5[key].append(x)
OUT["E5"] = {k: summarize(v) for k, v in E5.items()}
print("E5", OUT["E5"], flush=True)

json.dump(OUT, open("results/experiments.json", "w"), indent=1)
print("done")
