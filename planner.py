"""Landmark Route Planner: the application layer of the final project.

Input : start / goal (landmark name, "lat,lon", or node id), optional waypoints
        (any order), choice of method, number of landmarks k, weight w.
Output: route length, turn list, nodes expanded / time per method, optimality
        check, and a map picture of the search area.
"""
import math
from typing import Dict, List, Optional, Sequence

import matplotlib
import sys
if "ipykernel" not in sys.modules:  # scripts: no window; notebooks keep inline plots
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alt import (ALT, PointToPoint, Scaled, StraightLine, WaypointALT,
                 WaypointStraight, Waypoints, largest_component, make_landmarks, run)
from mapUtil import GeoLocation, computeDistance, createSanJoseMap

MAX_WAYPOINTS = 5  # state space grows as n * 2^k


class PlannerError(ValueError):
    """User-facing input error (shown instead of a stack trace)."""


class Planner:
    def __init__(self, k: int = 8, strategy: str = "farthest"):
        self.map = createSanJoseMap()
        self.comp = set(largest_component(self.map))
        self.names: Dict[str, str] = {}
        for node, tags in self.map.tags.items():
            for t in tags:
                if t.startswith("landmark="):
                    self.names[t.split("=", 1)[1]] = node
        self.set_landmarks(k, strategy)

    # ---- preprocessing -------------------------------------------------
    def set_landmarks(self, k: int, strategy: str = "farthest"):
        if k < 1:
            raise PlannerError("k must be at least 1.")
        self.lm = make_landmarks(self.map, sorted(self.comp), k, strategy)
        self.k, self.strategy = k, strategy

    # ---- input handling ------------------------------------------------
    def resolve(self, place: str) -> str:
        """Landmark name, 'lat,lon' (snapped to nearest road node) or node id."""
        p = place.strip()
        key = p.lower().replace(" ", "_")
        if key in self.names:
            node = self.names[key]
        elif p in self.map.geoLocations:
            node = p
        elif "," in p:
            try:
                lat, lon = (float(x) for x in p.split(","))
            except ValueError:
                raise PlannerError(f"Could not read coordinates '{place}'. Use 'lat,lon'.")
            g = GeoLocation(lat, lon)
            node = min(self.comp, key=lambda n: computeDistance(self.map.geoLocations[n], g))
            if computeDistance(self.map.geoLocations[node], g) > 500:
                raise PlannerError(f"'{place}' is more than 500 m from any mapped road "
                                   "(the map covers downtown San Jose only).")
        else:
            close = [n for n in self.names if key[:3] in n][:4] or list(self.names)[:4]
            raise PlannerError(f"Unknown place '{place}'. Try one of: {', '.join(close)} ...")
        if node not in self.comp:
            raise PlannerError(f"'{place}' is on a disconnected piece of the map; "
                               "no route can reach it.")
        return node

    # ---- planning ------------------------------------------------------
    def plan(self, start: str, goal: str, waypoints: Sequence[str] = (),
             w: float = 1.0, compare: bool = True) -> dict:
        s, g = self.resolve(start), self.resolve(goal)
        wps = [self.resolve(x) for x in waypoints]
        if s == g and not wps:
            raise PlannerError("Start and goal are the same place; there is nothing to plan.")
        if len(wps) > MAX_WAYPOINTS:
            raise PlannerError(f"At most {MAX_WAYPOINTS} waypoints are supported "
                               f"(search space grows as n*2^{len(wps)}).")
        wps = [x for x in dict.fromkeys(wps) if x not in (s, g)]
        if w < 1:
            raise PlannerError("Weight w must be >= 1 (w = 1 keeps the route optimal).")
        m = self.map
        if wps:
            prob = Waypoints(s, wps, g, m)
            methods = {"UCS": None,
                       "A* straight-line": WaypointStraight(prob, m),
                       f"A* ALT (k={self.k})": WaypointALT(prob, self.lm)}
        else:
            prob = PointToPoint(s, g, m)
            methods = {"UCS": None,
                       "A* straight-line": StraightLine(g, m),
                       f"A* ALT (k={self.k})": ALT(g, self.lm)}
        if w > 1:
            base = methods[f"A* ALT (k={self.k})"]
            methods[f"weighted A* ALT (w={w})"] = Scaled(base, w)
        if not compare:
            methods = {k: v for k, v in methods.items() if k.startswith("A* ALT")}
        results = {name: run(prob, h) for name, h in methods.items()}
        ref = next(iter(results.values()))["cost"]
        for name, r in results.items():
            r["gap_pct"] = 0.0 if ref is None or r["cost"] is None else 100 * (r["cost"] - ref) / ref
        best = results[f"A* ALT (k={self.k})"] if not compare else results["UCS"]
        return dict(start=s, goal=g, waypoints=wps, results=results,
                    optimal_cost=best["cost"], path=best["path"])

    # ---- reporting -----------------------------------------------------
    def report(self, out: dict) -> str:
        res = out["results"]
        lines = [f"Route length: {out['optimal_cost']:.0f} m "
                 f"({out['optimal_cost'] / 80:.1f} min walking at 80 m/min), "
                 f"{len(out['path']) - 1} road segments"]
        if out["waypoints"]:
            order = " -> ".join([self.label(out["start"])] + [self.label(n) for n in self.visit_order(out)]
                                + [self.label(out["goal"])])
            lines.append(f"Best order: {order}")
        lines.append("")
        lines.append(f"{'method':<26}{'nodes expanded':>16}{'time (ms)':>12}{'route (m)':>12}{'gap':>8}")
        base = next(iter(res.values()))["nodes"]
        for name, r in res.items():
            save = "" if r["nodes"] == base else f"  ({100 * (1 - r['nodes'] / base):.0f}% fewer)"
            lines.append(f"{name:<26}{r['nodes']:>16,}{r['seconds'] * 1000:>12.1f}"
                         f"{r['cost']:>12.0f}{r['gap_pct']:>7.1f}%{save}")
        lines.append(f"\nPreprocessing: {self.k} landmarks ({self.strategy}), "
                     f"{self.lm.preprocess_seconds * 1000:.0f} ms, "
                     f"{self.lm.memory_entries:,} stored distances.")
        return "\n".join(lines)

    def label(self, node: str) -> str:
        """Readable place name for a node (landmark name, else coordinates)."""
        for name, n in self.names.items():
            if n == node:
                return name.replace("_", " ").title()
        g = self.map.geoLocations[node]
        return f"{g.latitude:.4f},{g.longitude:.4f}"

    def visit_order(self, out: dict) -> List[str]:
        """Waypoints in the order the optimal route first reaches them."""
        first = {n: i for i, n in reversed(list(enumerate(out["path"])))}
        return sorted(out["waypoints"], key=lambda n: first.get(n, 1e9))

    def draw(self, out: dict, path_png: Optional[str] = None, show_methods=None):
        res = out["results"]
        names = show_methods or list(res)
        fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 4.6), squeeze=False)
        geo = self.map.geoLocations
        xs = {n: geo[n].longitude for n in self.comp}
        ys = {n: geo[n].latitude for n in self.comp}
        pts = set()
        for nm in names:
            pts |= set(res[nm]["explored"]) | set(res[nm]["path"])
        pts = [n for n in pts if n in xs]
        ax_, ay_ = [xs[n] for n in pts], [ys[n] for n in pts]
        padx, pady = (max(ax_) - min(ax_)) * 0.06 + 1e-4, (max(ay_) - min(ay_)) * 0.06 + 1e-4
        lim_x = (min(ax_) - padx, max(ax_) + padx)  # same window for every panel
        lim_y = (min(ay_) - pady, max(ay_) + pady)
        for ax, name in zip(axes[0], names):
            r = res[name]
            ax.scatter([xs[n] for n in self.comp], [ys[n] for n in self.comp],
                       s=0.6, c="#d9d9d9", linewidths=0)
            ex = [n for n in r["explored"] if n in xs]
            ax.scatter([xs[n] for n in ex], [ys[n] for n in ex], s=2.2, c="#d95f02", linewidths=0)
            p = r["path"]
            ax.plot([xs[n] for n in p], [ys[n] for n in p], c="#1b4f9c", lw=1.8)
            ax.scatter([xs[out["start"]]], [ys[out["start"]]], s=55, c="#1a9850", zorder=5, edgecolors="k", linewidths=0.6)
            ax.scatter([xs[out["goal"]]], [ys[out["goal"]]], s=55, c="#c51b7d", zorder=5, edgecolors="k", linewidths=0.6)
            for node in out["waypoints"]:
                ax.scatter([xs[node]], [ys[node]], s=45, c="#fdae61", marker="D",
                           zorder=5, edgecolors="k", linewidths=0.6)
            tags = [(out["start"], "S", "#1a9850", (5, 4)), (out["goal"], "G", "#c51b7d", (-13, -13))]
            tags += [(n, str(k), "#8c4a00", (5, 4)) for k, n in enumerate(self.visit_order(out), 1)]
            for n, code, col, off in tags:
                ax.annotate(code, (xs[n], ys[n]), xytext=off, textcoords="offset points",
                            fontsize=9, color=col, fontweight="bold", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            ax.set_title(f"{name}\n{r['nodes']:,} nodes expanded", fontsize=10)
            ax.set_aspect(1 / math.cos(math.radians(37.33)))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlim(*lim_x)
            ax.set_ylim(*lim_y)
        key = [f"S = {self.label(out['start'])}"]
        key += [f"{k} = {self.label(n)}" for k, n in enumerate(self.visit_order(out), 1)]
        key += [f"G = {self.label(out['goal'])}"]
        import textwrap
        fig.text(0.5, 0.01, "\n".join(textwrap.wrap("   ·   ".join(k.replace(" ", "\u00a0") for k in key), 95)),
                 ha="center", va="bottom", fontsize=9.5)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        if path_png:
            fig.savefig(path_png, dpi=170)
        return fig
