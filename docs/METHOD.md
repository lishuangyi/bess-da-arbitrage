# Method and full results

Companion to the [README](../README.md): timing rules, the method of every component, the arms of both models, the full
result tables and the limitations. Numbers: release v0.5.0, recovery at ID-AEP (primary path), k = 0 unless stated;
the CSV files are in `results/two_market/` and `results/three_market/`.

## Problem setting and timing rules

Gate order for delivery day D (Europe/Berlin):

| Time | Market | Decision | Information used |
|:--|:--|:--|:--|
| D-1 08:00 | FCR capacity (symmetric, six 4-hour blocks, pay-as-cleared) | FCR share of P_VL per block | FCR prices of days <= D-1, DA prices of days <= D-1 |
| D-1 09:00 | aFRR capacity (per direction and block, pay-as-bid) | MW and bid price per direction and block | capacity results of days <= D-1 |
| D-1 ~10:00 | aFRR capacity results | accepted iff bid <= marginal price | |
| D-1 12:00 | DA auction (15-min products since 2025-10-01) | schedule, with the FCR share and the accepted aFRR MW fixed | DA forecast at gate closure |
| T-25 min | aFRR energy (per quarter hour) | energy bid price of the accepted MW | DA prices of D (published D-1 13:00), stored energy now |
| T-30 min | recovery trade (intraday) | grid energy that brings the stored energy back to the plan | stored energy now, orders in flight |

Every input is cut at its publication time (`MarketData.known_at`, `FCRPrices.known_for`, `lag_prices`); tests in
`tests/test_no_lookahead.py` and `tests/test_gate_info.py`. Price taker: the battery's bids do not move clearing
prices; minimum bid sizes are left to a pool or aggregator.

**Battery** (`configs/battery_isea.yaml`): 1 MW / 2 MWh, 95 % charge and 95 % discharge efficiency, SoC 0-100 %.
FCR: P_VL = 0.8 MW (P_max >= 1.25 P_VL), energy band P_VL x 0.25 h (1/3 h for delivery days from 2026-10-07, PQ v1.06).
aFRR: 60 minutes of full activation per direction must be covered by the stored energy.

## Method

**DA price forecast** (shared). Forward-fold XGBoost per delivery year, fitted on earlier years only, with lagged
prices and calendar features; the 15-min values add a quarter-hour shape driven by the hourly slopes, fitted on the last
56 published 15-min days (`bess.forecasting`).

**Learned aFRR capacity bids** (shared, `bess.bidding.capacity`). Quantile XGBoost of log(marginal / lag-1 average
price) per direction and block at 19 levels; the bid maximises the plug-in expected revenue bid x (1 - tau);
walk-forward refit every calendar quarter from 2023 Q1 on all earlier delivery days.

**Day plan** (shared engine `bess.planning`, per model a set of plan specs). Stage 1 (08:00 / 09:00) solves one MILP
over the DA forecast, FCR (lag-1 price x P_VL, net of a delivery cost K per block in the three-market candidate) and
aFRR (bid price, assumed accepted); stage 2 (12:00) re-solves the DA schedule with the FCR share and the accepted aFRR
MW fixed. Power: p + c_pos + P y <= P per step; energy: the aFRR 60-minute reservation, plus the FCR band (whole
blocks: the block is FCR only; FCR share: the reservations add up).

**RL day-end value layer** (shared, `bess.rl.value_layer`; step `rl`). A day plan of the MILP leaves the battery at
some stored energy at midnight; the free-end MILP gives it no value (the ledger settles the chain-end energy at one
mean price afterwards), so it empties the battery almost every night. The layer makes that level an action:
each day D it chooses the day-end level from {0.15, 0.30, 0.60, 1.00, 1.40, 1.70, 1.85} MWh and the MILP plans D
from the previous day's level to it (grid plans `g{i}_{j}`, 7 x 7). State at the first gate of D: planned start level,
calendar of D, and 7-day means (D-8..D-2) of the DA price level, spread and volatility, the aFRR capacity marginal
prices and (three-market) the FCR price, all published before the gate. Reward: one-day replays of every grid plan
from five start gaps (day cash + change of stored energy x mean price x 0.95; recovery orders and withdrawal
state reset at the start of each one-day replay). Fitted Q iteration (ExtraTrees, three
seeds, mean Q; 30 iterations, discount 0.9; the next action is chosen at zero start gap and valued at the
discretised actual start gap of the next day) is refitted per calendar year on labels up to 31 October of the previous
year (the quality-assured aFRR activation is published about a month later); the first year falls back to 1.00 MWh.
The chosen path is assembled into plan `rl_fqi` and scored in the same chained replay as the controls. Daily
means of the state features use exact sums over sorted observations (independent of the thread count); for each
model, two local builds of this release chose the same target on all 1,057 planning days from 2024. In an unpublished development comparison, two-market fits on reward
caches differing by about 1e-12 EUR chose the same 2026 level on only 125 of 326 planning days, while the 2026 gap to the
free-end arm stayed similar (-6.0 vs -5.4 EUR/day).

**Delivery replay** (shared, `bess.delivery`). One continuous chain over the days with frequency data, stored energy
carried across days. Per second: FCR request from the frequency (deadband 10 mHz, full at 200 mHz) x P_VL x share.
Per quarter hour: aFRR energy activation of the accepted MW at the unit's energy bid in the anonymous German merit order
(volume of the mid path, paid at the bid); planned DA power; recovery order for the quarter 30 minutes ahead in 0.1 MW
lots, within the power left by FCR and aFRR. An energy bid is withdrawn for a quarter whose projected stored energy
violates that direction's 60-minute reservation. Energy bids: fixed markup on the DA price (`m<x>`) or the
recovery-window bid (`sv75_0.3`: break-even value of stored energy from the projected gap to the plan, deadband
0.3 MWh, markup 75 EUR/MWh).

**Ledger** (`bess.delivery.ledger`). net = DA + FCR + aFRR capacity (plan settlement) + aFRR energy receipts -
recovery cost (at ID-AEP, primary, or DA) + stored energy (actual closing minus opening of each replay chain, at one
price mark for all compared arms x 0.95) - 50 EUR/MWh x recovery turnover - 10 % pool fee on balancing revenue - DA
shortfall x (mean price + 50) [- k x aFRR capacity pay x unbacked awarded MWh - k x FCR pay of the seconds outside
the PQ band, per quarter of its block; k = 1 as availability penalty scenario]. At k = 0 FCR is paid in full for the
offered share; FCR shortfalls and seconds outside the FCR energy band are reported in `summary.csv`.

**Evaluation** (`bess.evaluation`). Paired daily differences on common days, 95 % moving-block bootstrap intervals
(7-day blocks), and a simultaneous max-t check of the candidate against all its controls (primary path, k = 0): it
passes if the mean gain is
at least 5 EUR/day and the adjusted lower bound is above 0 against every control.

### Two-market model

| Arm | Plan | Energy bid | Role |
|:--|:--|:--|:--|
| `rl_fqi\|sv75_0.3` | learned capacity bids, day end chosen by the RL layer | recovery-window bid | candidate |
| `learned\|sv75_0.3` | learned capacity bids, no FCR, free day end | recovery-window bid | control (MILP under the layer) |
| `end_L100\|sv75_0.3` | as `learned`, day end fixed at 1.00 MWh | recovery-window bid | control (fixed day-end rule) |
| `bid80\|m50` | bids at 0.8 x lag-1 average price | fixed markup 50 | control (incumbent) |
| `learned\|m75` | learned capacity bids | fixed markup 75 | control (same plan) |

### Three-market model

| Arm | Plan | Energy bid | Role |
|:--|:--|:--|:--|
| `rl_fqi\|sv75_0.3` | FCR share with K, learned bids, day end chosen by the RL layer | recovery-window bid | candidate |
| `fcr_share\|sv75_0.3` | FCR share per block (0.1 MW steps) with rolling K, learned bids, free day end | recovery-window bid | control (MILP under the layer) |
| `end_L100\|sv75_0.3` | as `fcr_share`, day end fixed at 1.00 MWh | recovery-window bid | control (fixed day-end rule) |
| `fcr_blocks\|sv75_0.3` | whole FCR blocks, learned bids, no K | recovery-window bid | control and K reference |
| `bid80\|m50` | whole FCR blocks, bids at 0.8 x lag-1 average | fixed markup 50 | control (incumbent three-market) |

K (EUR per FCR block, per delivery day D): delivery cash lost per FCR block of the reference plan against the
two-market arm `learned|sv75_0.3` (free day end; a technical input pinned in the model, not a control) over the 365
days D-367 .. D-3 (a day's replay is complete only with the next day's frequency data), shrunk to a prior of 8 EUR with
the weight of 30 blocks (`python -m bess three-market calibrate`). **Point-in-time:** a window day whose
quality-assured aFRR activation is not yet published at the gate of D (calendar month of the gate on D-1 minus the month of the window day < 2) is
replayed with the operational activation series (`python -m bess afrr-energy operational`, alone; a quarter it
lacks has no activation), older days with the quality-assured series.

### Day-end study (pre-registered)

A pre-registration and an addendum, both committed before any fit, fixed stages 0-4; they are kept in the
development repository and not published here. The frozen policies were two-market FQI and a three-market one-step
value policy; v0.5.0 reports retrospective replays with FQI in both models.
Stages 1-3 on 2023-25 nominated the fixed level 1.00 MWh and the RL layer (two-market FQI, three-market one-step); the one-shot
2026 confirmation (322 days, frozen arms) failed for both: 1.00 MWh was not better than the free end (-6.3 / -8.0
EUR/day) and the layer was not shown non-inferior to 1.00 MWh within 5 EUR/day (adjusted lower bounds -6.34 /
-10.70). The 1.00 MWh
advantage of 2023-25 faded from November 2025, together with the aFRR capacity prices (hypotheses: ALPACA from
September 2025, 15-min DA from October 2025). This release adopts the layer by the owner's decision ([Full results](#full-results-2023-01-01---2026-11-22-1413-common-replay-days)), with FQI
in both models; the 2026 numbers of this release are therefore not a confirmation.

## Full results (2023-01-01 - 2026-11-22, 1,413 common replay days)

Release v0.5.0 (historical replay research release). The candidate of both models is the **RL day-end value layer** (`rl_fqi|sv75_0.3`): each
day a fitted-Q policy, refitted walk-forward per year, chooses one of seven day-end energy levels and the model's MILP
plans the day to it. The three-market plans keep the stored energy 0.125 h x y x P_VL inside the PQ FCR band of an
offer of share y (`fcr_margin_h`, chosen on 2023-25 without the RL layer by a rule fixed before the runs,
`results/three_market_margin/`).

**Why the RL layer is the candidate although it is not the best arm.** The layer comes from a pre-registered
exploration of the day-end energy (see [Day-end study](#day-end-study-pre-registered)). The frozen policies failed to
establish non-inferiority to the 1.00 MWh rule in that study's 2026 confirmation, and on these replays a fixed rule (end every day at 1.00 MWh, `end_L100`) earns more on
average. The project owner adopted the RL layer anyway (2026-12-08): the project's aim includes showing the RL
method, and a gap of up to 20 EUR/day to the best non-RL arm is accepted. All gaps are reported below; nothing is
hidden by the choice.

Mean net revenue per day after delivery (recovery at ID-AEP, primary; `results/<model>/summary.csv`). The two models
are separate; each is judged only against its own controls, and this table puts them side by side for display only:

| Arm | EUR/day | 2023-24 | 2025 | 2026 H1 | 2026 H2 |
|:--|--:|--:|--:|--:|--:|
| two-market, day end 1.00 MWh (`end_L100\|sv75_0.3`) | 544.4 | 586.5 | 578.7 | 406.5 | 415.5 |
| three-market, day end 1.00 MWh (`end_L100\|sv75_0.3`) | 541.3 | 582.0 | 577.5 | 402.8 | 415.7 |
| **two-market candidate, RL layer (`rl_fqi\|sv75_0.3`)** | **531.2** | 567.3 | 565.2 | 400.4 | 425.2 |
| **three-market candidate, RL layer (`rl_fqi\|sv75_0.3`)** | **530.3** | 565.1 | 568.8 | 395.2 | 425.3 |
| three-market, free day end (`fcr_share\|sv75_0.3`) | 495.4 | 510.6 | 534.8 | 410.1 | 424.3 |
| two-market, free day end (`learned\|sv75_0.3`) | 493.8 | 507.5 | 534.5 | 410.7 | 424.3 |
| three-market, whole FCR blocks (`fcr_blocks\|sv75_0.3`) | 491.4 | 506.6 | 533.5 | 402.3 | 418.9 |
| two-market, fixed markup (`learned\|m75`) | 481.8 | 500.8 | 518.8 | 394.6 | 400.5 |
| two-market incumbent (`bid80\|m50`) | 451.9 | 482.4 | 473.0 | 361.0 | 357.1 |
| three-market incumbent (`bid80\|m50`) | 442.7 | 463.3 | 470.0 | 354.6 | 378.6 |

Paired differences of each candidate (mean EUR/day, 95 % block-bootstrap interval, k = 0; simultaneous check on the
ID-AEP path: gain >= 5 EUR/day and max-t adjusted lower bound > 0, on all days, development 2023-25 and validation
2026; `paired.csv`, `maxt.csv`):

| RL candidate vs control | ID-AEP recovery | DA recovery | Simultaneous check (all / dev / val) |
|:--|:--|:--|:--|
| two-market vs its incumbent | +79.3 [68.4, 90.7] | +62.8 [52.8, 73.3] | passes / passes / passes |
| two-market vs fixed markup | +49.4 [41.9, 57.8] | +39.7 [33.8, 46.2] | passes / passes / passes |
| two-market vs free day end | +37.5 [30.0, 46.0] | +30.1 [24.9, 35.7] | passes / passes / **fails** (2026: -5.4) |
| two-market vs day end 1.00 MWh | **-13.1** [-19.3, -7.9] | -7.7 [-10.5, -5.3] | fails / fails / fails (2026: +0.8) |
| three-market vs its incumbent | +87.6 [75.6, 99.4] | +71.0 [60.9, 80.7] | passes / passes / passes |
| three-market vs whole FCR blocks | +38.9 [32.3, 45.4] | +34.0 [28.7, 39.4] | passes / passes / fails (2026: -1.1) |
| three-market vs free day end | +34.9 [27.9, 42.1] | +29.1 [24.2, 34.4] | passes / passes / **fails** (2026: -7.9) |
| three-market vs day end 1.00 MWh | **-11.0** [-15.1, -7.2] | -7.3 [-10.2, -4.7] | fails / fails / fails (2026: -0.0) |

Reading:
- The gain over the free-end MILP (+37.5 two-market, +34.9 three-market EUR/day over all days) comes from keeping energy over midnight in 2023-25,
  and 2023 has no training labels: the layer ends at 1.00 MWh there (its fallback). In 2026 the free-end MILP
  is ahead (two-market -5.4, three-market -7.9 EUR/day; neither interval excludes 0 on its own, the max-t check
  fails).
- The simple rule "end at 1.00 MWh" beats the RL layer by 11-13 EUR/day over all days and is close to it on average in 2026 (+0.8 / -0.0, both
  intervals include 0; first half -6.1 / -7.6, second half +9.7 / +9.6 for the layer). This is within the owner's 20 EUR/day tolerance.
- At the availability penalty scenario k = 1 the ordering holds (vs free end +23.4 / +21.2; vs 1.00 MWh -6.3 / -6.9).
- Segment intervals (2023-24, 2025, 2026 H1, 2026 H2) are in `paired.csv`. The 2026 full-year intervals and the
  comparisons between controls were computed from the daily replays, which are generated locally and not published.
- Without the layer: two-market `learned|sv75_0.3` beats the fixed markup by +11.9; three-market `fcr_share|sv75_0.3`
  is +4.0 over whole FCR blocks, not reliably better.

## Limitations

- **Historical evaluation only.** All numbers use data up to 2026-11-22; there is no prospective test. The plan
  variants, energy bids and K rule were chosen after looking at replays of the same 2023-2026 days, so the intervals
  do not cover that selection.
- **The RL candidate is an owner's choice, not a winner.** The pre-registered two-market FQI and three-market one-step value policies did not reach the non-inferiority
  margin against the fixed 1.00 MWh rule in 2026 (this release's 2026 results are a retrospective replay); it trails the
  fixed 1.00 MWh rule by 11-13 EUR/day over all days, and trails the free-end MILP in 2026 (-5.4 / -7.9). Its
  training reward is a one-day replay (recovery orders and withdrawal state reset each morning); its policy sees only gate-time state and seven
  levels; two fits on almost identical reward caches chose different levels on most 2026 days (see [RL day-end value layer](#method)).
  2023 is the fallback level, not a learned policy.
- **FCR band.** The PQ band is enforced in planning with a margin of 0.125 h x y x P_VL; in the replay the candidate is
  more than 10 kWh outside the band in 0.06 % of its FCR seconds (0.22 % at any depth; whole blocks 0.25 % / 0.39 %).
  At k = 0 the ledger pays FCR in full; the k = 1 scenario withholds the FCR pay of the seconds outside the band
  (each quarter at the pay of its block).
- Delivery days need published FCR and aFRR results and frequency data; days without them are dropped (the chain
  restarts) rather than planned from gate-known inputs only, and the capacity-bid model skips products whose marginal
  price is missing. Both affect few days.
- The aFRR activation volume is modelled from the German merit order and activated volumes (mid path), not from the
  unit's own activation signal; cross-border PICASSO effects are approximated by the German merit order.
- Recovery trades are priced at the ID-AEP index plus a 50 EUR/MWh spread; no order book.
- Availability penalties for awarded but unbacked aFRR MW are reported as a scenario (k = 1), not as a rule.
- Price taker; the pool fee (10 %) and minimum bid sizes of an aggregator are assumptions.
