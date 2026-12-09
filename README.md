# Reinforcement Learning over a MILP for a Battery on German FCR, aFRR and Day-Ahead Markets

[![ci](https://img.shields.io/github/actions/workflow/status/lishuangyi/bess-da-arbitrage/ci.yml?branch=main&label=ci&logo=github)](https://github.com/lishuangyi/bess-da-arbitrage/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![env](https://img.shields.io/badge/env-uv-7e3ff2)](https://docs.astral.sh/uv/)
[![license](https://img.shields.io/badge/license-MIT-97ca00)](LICENSE)

`bess` is a Python package that plans a 1 MW / 2 MWh battery on the German FCR, aFRR and day-ahead (DA) markets
and replays the delivery second by second. A MILP plans each delivery day, but it sees only that day: energy left at
midnight is worth nothing to it, so it empties the battery almost every night. A **fitted-Q-iteration (FQI) value
layer** turns that level into a decision: each day it chooses one of seven day-end energy targets from gate-time
state, and the MILP plans the day to it. The layer is trained offline on one-day replays of MILP plans and refitted
walk-forward every year. All revenue figures come from the delivery replay with a cash ledger.

[Installation](#installation) · [Data sources](#data-sources) · [Quick start](#quick-start-from-the-data-to-both-models) ·
[Code structure](#code-structure) · [Method and full results](docs/METHOD.md)

> Problem setting inspired by the Huawei Nuremberg Tech Arena 2025 (EMS/BESS track); independent personal project,
> not a competition submission.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture-dark.svg">
  <img src="docs/figures/architecture.svg" alt="Architecture: published market data feeds an XGBoost price forecast and learned aFRR capacity bids; the FQI day-end value layer, fitted offline on one-day replays of 7x7 grid plans over past prices and realised data, sends a day-end target to the gate-order MILP; the plan is scored in a second-by-second delivery replay with realised data, then in a cash ledger and the evaluation." width="100%">
</picture>

Two separate models share this pipeline:

| Model | Markets | Config | Results |
|:--|:--|:--|:--|
| two-market | aFRR capacity + aFRR energy + DA | `configs/two_market.yaml` | `results/two_market/` |
| three-market | FCR + aFRR capacity + aFRR energy + DA | `configs/three_market.yaml` | `results/three_market/` |

## Results at a glance

Historical replay, 2023-01-01 to 2026-11-22 (1,413 days per model). Mean net revenue per day, recovery priced at the
intraday index ID-AEP; brackets are 95 % block-bootstrap intervals.

| EUR/day | two-market | three-market |
|:--|--:|--:|
| **RL candidate (FQI layer)** | **531.2** | **530.3** |
| RL minus the incumbent rule | +79.3 [68.4, 90.7] | +87.6 [75.6, 99.4] |
| RL minus the same MILP without the layer | +37.5 [30.0, 46.0] | +34.9 [27.9, 42.1] |
| RL minus a fixed day end of 1.00 MWh | **-13.1** [-19.3, -7.9] | **-11.0** [-15.1, -7.2] |

**The RL layer is the owner's choice, not the best arm.** Leaving energy overnight pays: the layer beats the MILP
without it by 35-38 EUR/day. But a fixed rule that ends every day at 1.00 MWh earns 11-13 EUR/day more over all days.
In 2026 the layer trails the MILP without it (-5.4 / -7.9 EUR/day) and is close to the fixed rule. In the
pre-registered day-end study, the frozen policies (two-market FQI, three-market one-step value) did not establish
non-inferiority to the 1.00 MWh rule in 2026; the 2026 numbers here are a retrospective replay. The layer is kept to show the RL method, within an accepted gap
of 20 EUR/day to the best non-RL arm. Full tables, simultaneous checks and the study: [docs/METHOD.md](docs/METHOD.md).

**Mean daily net revenue by quarter**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/quarterly-net-dark.svg">
  <img src="docs/figures/quarterly-net.svg" alt="Quarterly mean net revenue per day, 2023 to 2026, for the RL candidate, the fixed 1.00 MWh day-end rule, the MILP without the layer and the incumbent rule, in both models; strong seasonality, the RL candidate is above the MILP without the layer and the incumbent in most quarters and below the fixed 1.00 MWh rule in 2024." width="100%">
</picture>

**Cumulative paired difference of the RL candidate**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cumulative-difference-dark.svg">
  <img src="docs/figures/cumulative-difference.svg" alt="Cumulative paired difference of the RL candidate: against the MILP without the layer it gains about 53 (two-market) and 49 (three-market) thousand EUR, of which about 21 and 20 thousand in 2023 under the fixed 1.00 MWh fallback, the rest mostly in 2024 and 2025, and it flattens in 2026; against the fixed 1.00 MWh rule it loses about 19 and 16 thousand EUR, mostly in 2024." width="100%">
</picture>

## How the RL layer works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fqi-layer-dark.svg">
  <img src="docs/figures/fqi-layer.svg" alt="FQI layer: every delivery day the gate-time state is scored by the fitted Q model for seven day-end levels, the best level is picked and the MILP plans the day to it; the chosen level is the next day's planned start. Offline, once a year, 7x7 grid plans are replayed for one day from five start gaps to give rewards, and fitted Q iteration (30 iterations, discount 0.9, ExtraTrees) refits the Q model." width="100%">
</picture>

- **Action:** the day-end stored energy, one of 0.15, 0.30, 0.60, 1.00, 1.40, 1.70, 1.85 MWh.
- **State:** planned start level, calendar, and 7-day means of the DA price level, spread and volatility, the aFRR
  capacity prices and (three-market) the FCR price, all published before the first gate.
- **Reward:** one-day replay of the MILP plan for each start/end pair from five start gaps: day cash plus the change
  of stored energy at the mean price x 0.95.
- **Fit:** fitted Q iteration with ExtraTrees (three seeds, mean Q), 30 iterations, discount 0.9; refitted per year
  on labels up to 31 October of the previous year. 2023 has no labels and falls back to 1.00 MWh.
- Code: `src/bess/rl/value_layer.py` (step `rl` of each model).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/day-end-levels-dark.svg">
  <img src="docs/figures/day-end-levels.svg" alt="Share of planned days on which the RL layer chose each day-end target per year: 1.00 MWh is the most frequent target from 2024 (29-47 percent), except three-market 2024 where 0.60 MWh (111 days) edges out 1.00 MWh (108 days); 0.30 and 0.60 MWh follow; 2023 is the fixed fallback." width="100%">
</picture>

## Installation

**Requirements.** Python 3.12, through [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended:
it installs Python 3.12 and the exact locked versions) or a plain Python 3.12 with pip. Developed and tested on
Linux / WSL2. No external solver: the MILPs use HiGHS through `scipy.optimize.milp`.

```bash
uv sync                      # .venv with Python 3.12, the locked dependencies and the package itself
uv run python -m bess        # lists every command
make test                    # unit tests (synthetic data, no download needed)
```

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .             # newest versions allowed by pyproject.toml
python -m bess
make test PYTHON=python
```

**Dependencies** (minimum versions from `pyproject.toml`; `uv.lock` holds the exact versions with which all tests pass)

| Package | Minimum | Used for |
|:--|:--|:--|
| numpy | 1.26 | arrays, schedules, replay |
| polars | 1.0 | tables, parquet and CSV I/O (no pandas anywhere) |
| scipy | 1.12 | MILP solver (HiGHS via `scipy.optimize.milp`), sparse matrices |
| xgboost | 2.0 | DA price forecaster, quantile model of the capacity bids |
| holidays | 0.50 | German public holidays (forecast and bid features) |
| pyyaml | 6 | configuration files |
| requests | 2.31 | downloads (SMARD, Energy-Charts, regelleistung.net, netztransparenz) |
| fastexcel | 0.11 | FCR result files (Excel) |
| scikit-learn | 1.5 | ExtraTrees of the RL day-end value layer (fitted Q iteration) |
| joblib | 1.3 | storing the fitted Q models |
| pytest | 8 | tests only |

## Data sources

The raw data is downloaded by the commands below and not redistributed.

| Source | Data | Command | Access |
|:--|:--|:--|:--|
| [SMARD](https://www.smard.de) (Bundesnetzagentur) | day-ahead prices | `python -m bess download` | open, CC BY 4.0 |
| [Energy-Charts](https://www.energy-charts.info) (Fraunhofer ISE) | gaps of the DA prices; grid frequency, 1 s | `download`, `frequency fetch` | open |
| [regelleistung.net](https://www.regelleistung.net) | FCR and aFRR capacity results; anonymous aFRR energy bids | `fcr fetch`, `afrr fetch`, `afrr-energy bids` | open |
| [netztransparenz.de](https://www.netztransparenz.de) | aFRR activations (quality-assured and operational) | `afrr-energy activated`, `afrr-energy operational` | open (CSV download) |
| [netztransparenz.de Web API](https://api-portal.netztransparenz.de) | ID-AEP (recovery price), reBAP | `intraday download` | free registration: set `NTP_CLIENT_ID`, `NTP_CLIENT_SECRET` |

Decision features use only data published before the respective gate (tests `tests/test_no_lookahead.py`,
`tests/test_gate_info.py`). A day is replayed only when its DA prices and FCR / aFRR capacity results are complete
and at most 3,600 seconds of its frequency data are missing.

## Quick start: from the data to both models

Set `NTP_CLIENT_ID` and `NTP_CLIENT_SECRET` first (netztransparenz Web API, for ID-AEP and reBAP).

```bash
make data inputs        # all market data of the table above
make forecaster         # forward-fold XGBoost DA price forecaster (models/)
make models             # learned capacity bids, then both models end to end, RL layer included
make -j4 margin-sweep   # optional: reruns the FCR planning-margin selection of the three-market model
```

With pip, add `PYTHON=python` to each `make`; with uv, prefix single `python -m bess` commands with `uv run`. The
sources publish more days and sometimes revise published ones, so a rebuild can differ slightly from the published
results; the `run.json` files record the commits and file hashes of this release.

## Code structure

```
configs/       two_market.yaml, three_market.yaml (models), isea.yaml + battery_isea.yaml (1 MW / 2 MWh battery),
               experiment.yaml (data source, gate closure), markets.yaml
src/bess/
  input/       downloads and readers: prices, fcr, afrr, afrr_energy, frequency, intraday
  forecasting/ forward-fold XGBoost DA price forecaster, 15-min shape
  bidding/     learned aFRR capacity bids (quantile XGBoost)
  milp/        scheduling MILP (HiGHS)
  planning.py  gate-order day plans
  rl/          value_layer.py: FQI day-end value layer (grid plans, reward cache, fitted Q iteration)
  delivery/    second-by-second replay, aFRR activation, cash ledger
  evaluation.py  paired block bootstrap, max-t check
  models/      registry, common steps, two_market.py, three_market.py
  core/        calendar, config, contracts, market rules
  release.py   run records and release manifest
tests/         unit tests on synthetic data
tools/figures/ README figures (data.py from the local replays, make_figures.py)
docs/          METHOD.md (method and full results), figures/
```

### Commands

| Command | Does |
|:--|:--|
| `python -m bess download` | DA prices (SMARD, gaps from Energy-Charts) |
| `python -m bess fcr fetch`, `afrr fetch` | FCR and aFRR capacity results (regelleistung.net) |
| `python -m bess afrr-energy activated`, `afrr-energy operational`, `afrr-energy bids` | aFRR activated volumes (quality-assured and operational, netztransparenz), anonymous energy bids (regelleistung.net) |
| `python -m bess frequency fetch` | grid frequency, 1 s (Energy-Charts) |
| `python -m bess intraday download` | ID-AEP and reBAP (netztransparenz API) |
| `python -m bess train xgb --config isea.yaml` | forward-fold XGB forecaster |
| `python -m bess forecast` | gate-closure DA forecast of the next delivery day |
| `python -m bess bids dataset`, `bids walkforward` | learned aFRR capacity bids |
| `python -m bess two-market plan \| rl \| replay \| evaluate \| all` | two-market model |
| `python -m bess three-market plan-reference \| replay-reference \| calibrate \| plan \| rl \| replay \| evaluate \| all` | three-market model (calibrate needs the two-market replay) |
| `python -m bess run --model <name> <step>` | any model of the registry (`models` lists them) |
| `python -m bess three-market margin` | choose the FCR planning margin from the sweep (`make -j4 margin-sweep`) |
| `python -m bess manifest write \| verify [--scope inputs] \| snapshot` | release manifest, strict hash check (inputs only after a restore), local input snapshot |
| `python -m bess pipeline models` | bids, then every model in dependency order |

Options of the model commands: `--config`, `--start`, `--end`, `--results`, `--n-procs`, `--plans` (plan step only),
`--set KEY=VALUE` (any config value; `--set rl=false` runs a model without the RL layer, its free-end arm as
candidate, as the margin sweep does). Each step writes `<results>/run.json`: settings, commit, SHA-256 of the
upstream artifacts (learned bids, forecaster, run records of the models it reads) and of every result file, and the
replayed days per path; `all` starts without a record and every output is replaced atomically. Only a full run
(`all`) vouches for a result set: a single step run afterwards drops `all` from the record. The three-market model
refuses two-market results that do not come from a full run, whose record does not match their config, artifacts or
result files, or that lack any of its replayed days; `manifest write` and `verify` refuse records that are not from a full run, whose output hashes differ from the listed
result files, whose recorded input files or shared artifacts (forecaster, learned bids) differ from the listed ones,
or that are bound to another model's record not in the manifest. Model names may not clash with built-in commands.

### Data, models and results

| Location | Content | In git |
|:--|:--|:--|
| `data/`, `models/` | downloaded market data, forecaster | no |
| `results/bidding/`, `results/<model>/plans/`, `replay.parquet`, `rl/` | capacity bids, day plans, daily replay rows, RL layer (grid plans, reward cache, Q models, actions) | no |
| `results/<model>/summary.csv`, `paired.csv`, `maxt.csv`, `run.json` | mean net per arm and segment, paired differences, simultaneous check, run record | yes |
| `results/three_market_margin/` | FCR margin sweep: run records, `margin_table.csv`, `margin_choice.json` | yes |
| `docs/figures/` | README figures (SVG), their HTML sources and data tables | yes |

### Tests

`make test` runs the unit tests on synthetic data: no look-ahead and gate information, DST days, MILP feasibility,
FCR and aFRR market rules, aFRR energy activation, ledger, K calibration, RL layer (ties, walk-forward cut,
fallbacks, chain terminal value), models, bootstrap and max-t statistics, CLI and market registry. Checks on real
data are skipped when the data is missing.

## Limitations

- Historical replay only, no prospective test; plan variants, energy bids and the K rule were chosen after looking at
  replays of the same days, so the intervals do not cover that selection.
- The RL candidate trails the fixed 1.00 MWh rule. The pre-registered two-market FQI and three-market one-step value
  policies did not reach the non-inferiority margin against the fixed 1.00 MWh rule; the 2026 results of the two FQI
  models in this release come from a retrospective replay.
- aFRR activation comes from the German merit order and activated volumes, not from a unit's own signal; recovery
  trades are priced at ID-AEP plus a 50 EUR/MWh spread, without an order book.
- Price taker; the 10 % pool fee and the aggregator's minimum bid sizes are assumptions.
- More in [docs/METHOD.md](docs/METHOD.md#limitations).

## Licence and data credits

Code: MIT licence. Data: Bundesnetzagentur | SMARD.de (CC BY 4.0); Energy-Charts, Fraunhofer ISE; regelleistung.net;
netztransparenz.de.
