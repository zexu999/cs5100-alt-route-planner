import json, random, statistics as st
from alt import *
m = createSanJoseMap(); comp = largest_component(m); cs=set(comp)
lm = make_landmarks(m, comp, 8, "farthest", seed=0)
lms = [n for n, t in m.tags.items() if any(x.startswith("landmark=") for x in t) and n in cs]
rng = random.Random(11); out = {}
for k in (3, 5):
    U, S, A = [], [], []
    for _ in range(10):
        pts = rng.sample(lms, k + 2)
        p = Waypoints(pts[0], pts[1:k+1], pts[-1], m)
        r = [run(p), run(p, WaypointStraight(p, m)), run(p, WaypointALT(p, lm))]
        assert all(abs(x["cost"]-r[0]["cost"])<1e-6 for x in r)
        U.append(r[0]); S.append(r[1]); A.append(r[2])
    f = lambda L, key: st.mean(x[key] for x in L)
    out[k] = dict(ucs_nodes=f(U,"nodes"), sl_nodes=f(S,"nodes"), alt_nodes=f(A,"nodes"),
                  ucs_ms=1000*f(U,"seconds"), alt_ms=1000*f(A,"seconds"), route_m=f(U,"cost"))
print(json.dumps(out, indent=1)); json.dump(out, open("results/usecases.json","w"), indent=1)
