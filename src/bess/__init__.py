"""Battery storage on German FCR, aFRR and day-ahead markets: two separate models on shared infrastructure.

Modules (each depends only on the ones above it):
  core         configuration, delivery-day calendar, contracts (DayContext, Schedule), market rules (DA, FCR, aFRR)
  input        market registry, price sources, cached prices and information sets, FCR / aFRR / frequency /
               intraday data
  forecasting  gate-closure DA price forecaster (forward-fold XGB with a quarter-hour shape), training, prediction
  milp         battery scheduling MILP (HiGHS) with pluggable markets
  bidding      learned aFRR capacity bids (walk-forward quantile XGB)
  planning     gate-order day plans (FCR 08:00, aFRR 09:00, DA 12:00) of a plan spec
  delivery     second-by-second delivery replay (FCR activation, aFRR energy, SoC recovery) and the cash ledger
  evaluation   paired block-bootstrap intervals and the simultaneous (max-t) check
  models       two_market (aFRR + DA) and three_market (FCR + aFRR + DA), each with its own config and command
Entry point: `python -m bess` (bess/cli.py).
"""
