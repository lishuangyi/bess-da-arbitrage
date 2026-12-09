# README figures

Light and dark SVGs of the five README figures, with their HTML pages in `src/`. The SVGs use system fonts only,
so GitHub renders them as images without network access.

```bash
python tools/figures/make_figures.py            # all SVGs and src/*.html from data/*.csv (standard library only)
PYTHONPATH=src python tools/figures/data.py     # refresh data/*.csv from the local replays (needs a full model run)
```

`data/` holds the summaries behind the three charts (recovery at ID-AEP, k = 0): quarterly mean net revenue per arm,
the month-end cumulative paired difference of the RL candidate, and the yearly counts of the chosen day-end levels;
`data/source.json` names the run. The layout follows the diagram-design skill (checked with its geometry and
self-check scripts).
