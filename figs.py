import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
R = json.load(open("results/experiments.json"))
C = {"UCS": "#7f7f7f", "sl": "#e08214", "alt": "#1b4f9c", "g": "#4d9221"}

# Fig 1: main comparison (mean nodes + boxplot of per-query nodes)
E1, raw = R["E1"], R["E1_raw"]
names = list(E1)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
cols = [C["UCS"], C["sl"], C["alt"]]
means = [E1[n]["nodes_mean"] for n in names]
b = ax[0].bar(range(3), means, color=cols)
for i, v in enumerate(means):
    ax[0].text(i, v + 80, f"{v:,.0f}" + ("" if i == 0 else f"\n(-{100*(1-v/means[0]):.0f}%)"), ha="center", fontsize=9)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["UCS", "A*\nstraight-line", "A*\nALT (k=8)"])
ax[0].set_ylabel("nodes expanded (mean of 200 queries)"); ax[0].set_ylim(0, max(means) * 1.25)
bp = ax[1].boxplot([[r["nodes"] for r in raw[n]] for n in names], patch_artist=True, showfliers=False)
for p, c in zip(bp["boxes"], cols): p.set_facecolor(c); p.set_alpha(0.85)
ax[1].set_xticklabels(["UCS", "A*\nstraight-line", "A*\nALT (k=8)"]); ax[1].set_ylabel("nodes expanded per query")
ax[1].set_yscale("log")
fig.tight_layout(); fig.savefig("figs/fig1_main.png", dpi=200)

# Fig 2: k and strategy
E2 = R["E2"]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
for strat, col, lab in (("random", C["sl"], "random"), ("farthest", C["alt"], "farthest-point")):
    rows = [e for e in E2 if e["strategy"] == strat]
    ks = [e["k"] for e in rows]; mu = [e["nodes_mean"] for e in rows]
    ax[0].plot(ks, mu, "o-", color=col, label=lab)
    if strat == "random":
        lo = [min(e["nodes_seeds"]) for e in rows]; hi = [max(e["nodes_seeds"]) for e in rows]
        ax[0].fill_between(ks, lo, hi, color=col, alpha=0.2, label="random: min-max of 3 seeds")
ax[0].set_xscale("log", base=2); ax[0].set_xticks([2, 4, 8, 16]); ax[0].set_xticklabels([2, 4, 8, 16])
ax[0].set_xlabel("number of landmarks k"); ax[0].set_ylabel("mean nodes expanded"); ax[0].legend(frameon=False, fontsize=8)
rows = [e for e in E2 if e["strategy"] == "farthest"]
ax[1].plot([e["memory_entries"] / 1e3 for e in rows], [e["preprocess_s"] for e in rows], "s-", color=C["g"])
for e in rows:
    ax[1].annotate(f"k={e['k']}", (e["memory_entries"] / 1e3, e["preprocess_s"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
ax[1].set_xlabel("memory (thousand stored distances)"); ax[1].set_ylabel("preprocessing time (s)")
fig.tight_layout(); fig.savefig("figs/fig2_k_strategy.png", dpi=200)

# Fig 3: weighted A*
E3 = R["E3"]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
for h, col in (("straight-line", C["sl"]), ("ALT (k=8)", C["alt"])):
    rows = [e for e in E3 if e["heuristic"] == h]
    ax[0].plot([e["w"] for e in rows], [e["nodes_mean"] for e in rows], "o-", color=col, label=h)
    ax[1].plot([e["w"] for e in rows], [e["gap_mean_pct"] for e in rows], "o-", color=col, label=h + " (mean)")
    ax[1].plot([e["w"] for e in rows], [e["gap_max_pct"] for e in rows], "x--", color=col, alpha=0.6, label=h + " (max)")
ax[0].set_xlabel("weight w"); ax[0].set_ylabel("mean nodes expanded"); ax[0].set_yscale("log"); ax[0].legend(frameon=False, fontsize=8)
ax[1].set_xlabel("weight w"); ax[1].set_ylabel("route longer than optimal (%)"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig3_weighted.png", dpi=200)

# Fig 4: waypoints + tag query
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
for a, key, ttl, lab in ((ax[0], "E4", "nearest food (tag query)", ["UCS", "A*\nstraight-line", "A*\nALT (k=8)"]),
                         (ax[1], "E5", "3 unordered waypoints", ["UCS", "A*\nstraight-line", "A*\nALT (k=8)"])):
    d = R[key]; vals = [v["nodes_mean"] for v in d.values()]
    a.bar(range(3), vals, color=cols)
    for i, v in enumerate(vals):
        a.text(i, v * 1.02, f"{v:,.0f}" + ("" if i == 0 else f"\n(-{100*(1-v/vals[0]):.0f}%)"), ha="center", fontsize=9)
    a.set_xticks(range(3)); a.set_xticklabels(lab); a.set_title(ttl, fontsize=10); a.set_ylim(0, max(vals) * 1.28)
    a.set_ylabel("mean nodes expanded")
fig.tight_layout(); fig.savefig("figs/fig4_tag_waypoints.png", dpi=200)
print("ok")
