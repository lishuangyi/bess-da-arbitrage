# One-command reproduction. Every recipe goes through the unified CLI `python -m bess` (bess/cli.py);
# `python -m bess` alone lists all commands. PYTHON runs in the uv environment (.venv, created by `uv sync`);
# override with `make PYTHON=python ...` to use the active interpreter instead.
PYTHON ?= uv run python
BESS = $(PYTHON) -m bess

.PHONY: test data inputs forecaster bids model two-market three-market models margin-sweep manifest snapshot verify verify-inputs release-rebuild

test:
	$(PYTHON) -m pytest

data:                                ## day-ahead prices (SMARD; gaps filled from Energy-Charts after an overlap check)
	$(BESS) download

inputs:                              ## FCR and aFRR capacity results, aFRR energy bids and activations, frequency, ID-AEP / reBAP
	$(BESS) fcr fetch
	$(BESS) afrr fetch
	$(BESS) afrr-energy activated
	$(BESS) afrr-energy operational   # operational series alone (point-in-time K of the three-market model)
	$(BESS) afrr-energy bids
	$(BESS) frequency fetch
	$(BESS) intraday download --start 2023-01-01   # needs NTP_CLIENT_ID / NTP_CLIENT_SECRET (netztransparenz API)

forecaster:                          ## forward-fold XGB price forecaster of both models (models/, not committed)
	$(BESS) train xgb --config isea.yaml

bids:                                ## learned aFRR capacity bids, walk-forward from 2023 Q1 (shared by both models)
	$(BESS) bids dataset
	$(BESS) bids walkforward

MODEL ?= two_market
STEP ?= all
model:                               ## one model of the registry: make model MODEL=three_market [STEP=evaluate]
	$(BESS) run --model $(MODEL) $(STEP)

two-market:                          ## two-market model (aFRR + DA): plans, delivery replay, evaluation
	$(MAKE) model MODEL=two_market

three-market:                        ## three-market model (FCR + aFRR + DA); needs two-market (K calibration)
	$(MAKE) model MODEL=three_market

models:                              ## bids, then every model of the registry in dependency order
	$(BESS) pipeline models

# FCR planning margin of the three-market model: one full run per margin (primary path), then the selection rule
# (bess.models.three_market.MARGIN_GRID / select_margin); needs two-market. Runs in parallel under make -j.
MARGINS = 0.0 0.125 0.25 0.375
SWEEP = results/three_market_margin
margin-sweep: $(addprefix margin-run-,$(MARGINS))
	$(BESS) three-market margin --sweep $(SWEEP)
margin-run-%:
	$(BESS) three-market all --set fcr_margin_h=$* --set rl=false --set 'paths=[mid_bid_rid]' --results $(SWEEP)/m$* --n-procs 3

manifest:                            ## results/manifest.json + manifest_files.csv (code, inputs, artifacts, results)
	$(BESS) manifest write

snapshot:                            ## data/snapshots/<commit>.tar: inputs and artifacts of the manifest (local only)
	$(BESS) manifest snapshot

verify-inputs:                       ## after restoring a snapshot (tar -xf data/snapshots/<commit>.tar -C .): inputs and artifacts
	$(BESS) manifest verify --scope inputs

verify:                              ## after the rebuild: code, inputs, artifacts and every result file against the manifest
	$(BESS) manifest verify

release-rebuild:                     ## from restored inputs: bids, both models, the margin sweep, then verify
	$(MAKE) verify-inputs
	$(MAKE) models
	$(MAKE) -j4 margin-sweep
	$(MAKE) verify

