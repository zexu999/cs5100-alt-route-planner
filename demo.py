"""Generate the demo screenshots (text output + map) used in the report."""
import sys, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from planner import Planner, PlannerError

P = Planner(k=8, strategy="farthest")

def shot(title, call, fname, maps=None):
    cmd = call
    try:
        out = eval(call.replace("plan(", "P.plan(", 1))
        text = P.report(out)
        fig = P.draw(out, None, maps)
        n = len(out["results"])
        fig.set_size_inches(2.75 * n, 3.4)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        nlines = text.count("\n") + 1
        th = 0.2 * (nlines + 2) + 0.15
        w, h = fig.get_size_inches()
        fig2 = plt.figure(figsize=(w, h + th))
        fig2.text(0.005, 1 - 0.03 / (h + th), f">>> {cmd}", family="monospace", fontsize=9.5, va="top", color="#1b4f9c")
        fig2.text(0.005, 1 - 0.38 / (h + th), text, family="monospace", fontsize=9.5, va="top")
        ax = fig2.add_axes([0, 0, 1, h / (h + th)]); ax.axis("off")
        fig.canvas.draw()
        import numpy as np
        ax.imshow(np.asarray(fig.canvas.buffer_rgba()))
        fig2.savefig(fname, dpi=150); plt.close("all")
    except PlannerError as e:
        fig2 = plt.figure(figsize=(7.5, 0.95))
        fig2.text(0.01, 0.9, f">>> {cmd}", family="monospace", fontsize=9, va="top", color="#1b4f9c")
        fig2.text(0.01, 0.5, "PlannerError: " + textwrap.fill(str(e), 78), family="monospace", fontsize=9, va="top", color="#b2182b")
        fig2.savefig(fname, dpi=150); plt.close("all")
    print("saved", fname)

shot("basic", "plan('northeastern_building', 'san_jose_state')", "figs/demo1_basic.png")
shot("waypoints", "plan('northeastern_building', 'bus_station', ['philz', 'grocery_outlet', 'city_hall'])",
     "figs/demo2_waypoints.png")
shot("coords", "plan('37.3375,-121.8901', '37.3342,-121.8815', w=1.5)", "figs/demo3_coords_weighted.png")
shot("err1", "plan('philz', 'Pizza Hut')", "figs/demo4_error_unknown.png")
shot("err2", "plan('philz', '37.7749,-122.4194')", "figs/demo5_error_far.png")
shot("err3", "plan('philz', 'bus_station', ['starbucks','city_hall','seven_eleven','olla_cocina','dac_phunk','san_pedro_market'])", "figs/demo6_error_waypoints.png")
shot("same", "plan('philz', 'philz')", "figs/demo7_same_place.png")
