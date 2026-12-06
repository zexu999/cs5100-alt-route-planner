# Landmark (ALT) heuristics for A* route planning — CS 5100 final project

Zexu Wang. Builds on the Problem Set 3 framework (UCS, A* as a reweighted UCS, straight-line heuristic) and the downtown San Jose OpenStreetMap map.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Use the application
    jupyter notebook route_planner.ipynb      # interactive demo
    python demo.py                            # regenerate demo screenshots in figs/

## Reproduce the experiments
    python experiments.py   # ~2 min, writes results/experiments.json (every method is checked against UCS cost)
    python figs.py          # figs/fig1..fig4

## Files
- `alt.py` — landmark preprocessing (random / farthest-point), ALT heuristic, weighted A*, unordered-waypoint heuristics
- `nx_compare.py`, `usecases.py` — comparison with NetworkX, use-case numbers
- `planner.py` — application layer: input handling, error messages, report, search-area maps
- `experiments.py`, `figs.py`, `demo.py` — experiments, plots, screenshots
- `util.py`, `mapUtil.py`, `data/` — search framework and San Jose OpenStreetMap extract provided with CS 5100 Problem Set 3 (homework solutions are not included)
- `report/report.html` → `report/report.pdf` — final report

## Troubleshooting
- `ModuleNotFoundError: osmium` → activate the virtual environment and run `pip install -r requirements.txt`.
- `PlannerError: Unknown place` → use a landmark name (printed by the first notebook cell), `lat,lon`, or a node id.
- Results are deterministic: the component is sorted, landmarks and queries use fixed seeds.
