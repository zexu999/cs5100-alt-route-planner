"""Compare against NetworkX (an existing, widely used implementation) on the same graph/queries."""
import json, random, statistics as st, time
import networkx as nx
from alt import *
m = createSanJoseMap(); comp = largest_component(m); cs = set(comp)
G = nx.Graph()
for u in comp:
    for v, d in m.distances[u].items():
        if v in cs: G.add_edge(u, v, weight=d)
rng = random.Random(2026)
queries = [tuple(rng.sample(comp, 2)) for _ in range(200)][:100]
lm = make_landmarks(m, comp, 8, "farthest", seed=0)
geo = m.geoLocations
sl = lambda t: (lambda u, _t=t: computeDistance(geo[u], geo[_t]))
def timed(f):
    t = time.perf_counter(); r = f(); return r, time.perf_counter() - t
rows = {k: [] for k in ["networkx dijkstra", "networkx bidirectional dijkstra", "networkx A* straight-line", "networkx A* ALT (k=8)", "ours A* ALT (k=8)"]}
for a, b in queries:
    ref, t0 = timed(lambda: nx.dijkstra_path_length(G, a, b))
    rows["networkx dijkstra"].append(t0)
    r, t = timed(lambda: nx.bidirectional_dijkstra(G, a, b)[0]); assert abs(r-ref)<1e-6
    rows["networkx bidirectional dijkstra"].append(t)
    p, t = timed(lambda: nx.astar_path_length(G, a, b, heuristic=lambda u, v: computeDistance(geo[u], geo[v]))); assert abs(p-ref)<1e-6
    rows["networkx A* straight-line"].append(t)
    p, t = timed(lambda: nx.astar_path_length(G, a, b, heuristic=lambda u, v: lm.lower_bound(u, v))); assert abs(p-ref)<1e-6
    rows["networkx A* ALT (k=8)"].append(t)
    x = run(PointToPoint(a, b, m), ALT(b, lm)); assert abs(x["cost"]-ref)<1e-6
    rows["ours A* ALT (k=8)"].append(x["seconds"])
out = {k: dict(ms_mean=1000*st.mean(v), ms_median=1000*st.median(v)) for k, v in rows.items()}
json.dump(out, open("results/nx_compare.json", "w"), indent=1); print(json.dumps(out, indent=1))
