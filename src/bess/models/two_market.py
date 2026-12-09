"""Two-market model: aFRR capacity + day-ahead (no FCR), ISEA index battery (1 MW / 2 MWh).

Day plan (bess.planning, gate order D-1 09:00 aFRR capacity, 12:00 DA):
  learned   learned aFRR capacity bids (bess.bidding.capacity): quantile XGB per direction and 4-hour block, bid at
            the plug-in expected-revenue optimum; the MILP offers c_pos / c_neg against DA arbitrage with the
            60 min energy reservation; rejected MW go back to DA at 12:00
  bid80     control: bids at 0.8 x the lag-1 average accepted price
Delivery (bess.delivery): aFRR energy activation in the German merit order (mid_bid path: volume of the mid path,
paid at the unit's bid), SoC recovery 30 min ahead, recovery at ID-AEP (primary) or DA, 1 s FCR not applicable.
Energy bids:
  sv75_0.3  candidate: recovery-window bid (value of stored energy from the projected gap to the plan, deadband
            0.3 MWh, markup 75 EUR/MWh)
  m75, m50  controls: fixed markup on the DA price
RL layer (bess.rl.value_layer, step rl): fitted Q iteration chooses the day-end stored energy of every day's MILP
plan (learned, end fixed at the chosen level) from gate-time features; plan rl_fqi.
  end_L100  control: the same MILP with the day end fixed at 1.00 MWh (best fixed rule of the exploration)
Candidate: rl_fqi|sv75_0.3 (the RL layer; adopted by the project owner to show RL, accepting a gap of up to 20
EUR/day to the free-end MILP). Controls: learned|sv75_0.3 (free-end MILP, the base of the layer and the K input of
the three-market model), end_L100|sv75_0.3, bid80|m50 (incumbent), learned|m75 (same plan, fixed markup).

Usage: python -m bess run --model two_market plan | rl | replay | evaluate | all  [--config two_market.yaml]
       (same as python -m bess two-market <step>)
Results: results/two_market/ (plans/, rl/ (grid plans, reward cache, features, FQI per year, actions, fit.json),
replay.parquet, summary.csv, paired.csv, maxt.csv)
"""
from __future__ import annotations

from bess.models import common
from bess.models.common import Model

MODEL = Model(
    name="two_market",
    plans={"learned": dict(fcr=None, bid="learned"),
           "end_L100": dict(fcr=None, bid="learned", end_levels=[1.0]),
           "bid80": dict(fcr=None, bid="bid80")},
    arms=[("rl_fqi", "sv75_0.3"), ("learned", "sv75_0.3"), ("end_L100", "sv75_0.3"), ("learned", "m75"),
          ("bid80", "m50")],
    candidate="rl_fqi|sv75_0.3",
    controls=["learned|sv75_0.3", "end_L100|sv75_0.3", "bid80|m50", "learned|m75"],
    base_candidate="learned|sv75_0.3",
    summary="two-market model (aFRR capacity + DA): plan, RL layer, replay, evaluate",
)


def _plan(cfg, args):
    names = args.plans.split(",") if args.plans else list(MODEL.plans)
    common.plan(MODEL, cfg, names)


def _rl(cfg, args):
    from bess.rl import value_layer
    if not cfg.get("rl", True):
        raise SystemExit("rl: false in the settings")
    value_layer.run(cfg, common.plan_specs(MODEL, cfg, ["learned"])["learned"], fcr=False)


def _all(cfg, args):
    M = common.effective(MODEL, cfg)
    _plan(cfg, args)
    if cfg.get("rl", True):
        _rl(cfg, args)
    common.replay(M, cfg, merge=False)              # every arm and path anew: no rows of an earlier run survive
    common.evaluate(M, cfg)


STEPS = {
    "plan": ("day plans of every plan spec", _plan),
    "rl": ("RL layer: grid plans, reward cache, walk-forward FQI, plan rl_fqi", _rl),
    "replay": ("delivery replay of every arm and path",
               lambda cfg, args: common.replay(common.effective(MODEL, cfg), cfg)),
    "evaluate": ("ledger, paired differences, simultaneous check",
                 lambda cfg, args: common.evaluate(common.effective(MODEL, cfg), cfg)),
    "all": ("plan, RL layer, replay, evaluate", _all),
}


def main(argv: list[str] | None = None) -> None:
    common.cli(MODEL, argv, STEPS)


if __name__ == "__main__":
    main()
