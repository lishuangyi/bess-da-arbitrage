"""Three-market model: FCR + aFRR capacity + day-ahead, ISEA index battery (1 MW / 2 MWh).

Day plan (bess.planning, gate order D-1 08:00 FCR, 09:00 aFRR capacity, 12:00 DA), one stage-1 MILP over all three
markets, stage 2 at 12:00 with the FCR share and the accepted aFRR MW fixed:
  fcr_share   candidate plan: FCR as a share of P_VL per block (floored to 0.1 MW), the rest of the block's power
              and stored-energy range shared by DA and aFRR (reservations add up); learned aFRR capacity bids;
              stage 1 values FCR at lag-1 price x P_VL minus K, the delivery cost of an FCR block
  fcr_blocks  reference plan: whole FCR blocks (0/1), learned aFRR bids, no K (its replay calibrates K)
  bid80       control plan: whole FCR blocks, aFRR bids at 0.8 x the lag-1 average accepted price
K per delivery day D (step calibrate): delivery cash lost per FCR block in the reference plan, i.e. the daily
difference between the two-market arm learned|sv75_0.3 (free day end, primary path; pinned in MODEL.inputs, a
technical input, not a control) and fcr_blocks|sv75_0.3 in
delivery cash (0.9 aFRR energy receipts - recovery cost - spread x turnover - DA shortfall cost + the actual minus
planned stored energy at replay chain ends, valued at that day's mean DA price x 0.95), summed over the 365 days
D-367 .. D-3 and divided by the FCR blocks of those days (daily plan count, DST-safe), shrunk to a prior of 8
EUR/block with the weight of 30 blocks, clipped to [0, 60]. Point in time: a window day enters with the aFRR
activation version published at the gate (D-1): the quality-assured replay if the day's month is at least two
months before the gate's month (the quality-assured series follows by the 20th working day of the next month),
otherwise a replay of the same two arms with the operational series (replay_k_operational.parquet). Every term of a day d is known by the end of d + 1 (the
chain-end flag needs the frequency data of d + 1), so the latest day d = D-3 is complete by the end of D-2, before
the FCR gate at D-1 08:00 (D-2 itself would need the frequency of D-1 up to midnight). It needs the two-market replay
(configs/two_market.yaml), run with the same profile and primary path.
Delivery (bess.delivery): 1 s FCR activation from the measured frequency at the planned share, aFRR energy in the
German merit order, SoC recovery 30 min ahead at ID-AEP (primary) or DA.
RL layer (bess.rl.value_layer, step rl): fitted Q iteration chooses the day-end stored energy of every day's MILP
plan (fcr_share with K, end fixed at the chosen level) from gate-time features; plan rl_fqi.
  end_L100  control: fcr_share with the day end fixed at 1.00 MWh (best fixed rule of the exploration)
Candidate: rl_fqi|sv75_0.3 (the RL layer; adopted by the project owner to show RL, accepting a gap of up to 20
EUR/day to the free-end MILP). Controls: fcr_share|sv75_0.3 (free-end MILP, the base of the layer),
end_L100|sv75_0.3, bid80|m50 (incumbent), fcr_blocks|sv75_0.3 (whole blocks). The model is judged only against its
own controls (and the ISEA cross-market index); the two-market model is not a control.

FCR planning margin (fcr_margin_h in configs/three_market.yaml): every FCR plan keeps its planned stored energy
fcr_margin_h x y x P_VL inside the PQ band of its offered share y (whole blocks: y = 1; fcr_share: the band and the
margin scale with the share), so that the 1 s activation between two recovery orders leaves the band less
often. The value is chosen by the step `margin` from runs of the whole model at each margin of MARGIN_GRID
(python -m bess three-market all --set fcr_margin_h=<h> --set rl=false --results <sweep>/m<h>: the margin is a
setting of the MILP plans, chosen without the RL layer on top), on the development days only
(MARGIN_DEV, 2023-25): the smallest margin at which the FCR plan's (fcr_share|sv75_0.3) stored energy is more than 10 kWh outside the
band in at most MARGIN_EXIT_PCT % of its FCR seconds; if no margin reaches that, the largest (margin_choice.json
records whether the tolerance is met). The sweep runs must differ only in fcr_margin_h (same settings, primary path,
development days and arms; one run per margin of the grid). Rule fixed before the runs.

Usage: python -m bess run --model three_market plan-reference | replay-reference | calibrate | plan | replay |
       evaluate | all | margin  [--config three_market.yaml]   (same as python -m bess three-market <step>)
Results: results/three_market/ (plans/, fcr_k.parquet, replay.parquet, summary.csv, paired.csv, maxt.csv)
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from bess.models import common
from bess.models.common import Model

K_PRIOR, K_WEIGHT, K_MAX = 8.0, 30.0, 60.0     # EUR per FCR block, prior weight in blocks, clip
K_WINDOW = (3, 368)                            # range of lags: days D-3 .. D-367 (365 days)
REFERENCE = ("fcr_blocks", "sv75_0.3")
MARGIN_GRID = (0.0, 0.125, 0.25, 0.375)        # FCR planning margins tried by the step `margin` (hours x P_VL)
MARGIN_DEV = (dt.date(2023, 1, 1), dt.date(2025, 12, 31))
MARGIN_EXIT_PCT = 1.0                          # tolerated share of FCR seconds > 10 kWh outside the band (dev)

MODEL = Model(
    name="three_market",
    plans={"fcr_share": dict(fcr="split", bid="learned"),
           "end_L100": dict(fcr="split", bid="learned", end_levels=[1.0]),
           "fcr_blocks": dict(fcr="block", bid="learned"),
           "bid80": dict(fcr="block", bid="bid80")},
    arms=[("rl_fqi", "sv75_0.3"), ("fcr_share", "sv75_0.3"), ("end_L100", "sv75_0.3"), REFERENCE, ("bid80", "m50")],
    candidate="rl_fqi|sv75_0.3",
    controls=["fcr_share|sv75_0.3", "end_L100|sv75_0.3", "bid80|m50", "fcr_blocks|sv75_0.3"],
    base_candidate="fcr_share|sv75_0.3",
    data_inputs=["data/afrr/activated_qh_operational.parquet"],   # point-in-time K
    inputs={"k_two_market": ("two_market", "learned|sv75_0.3")},   # K calibration: the free-end two-market arm,
                                                                   # pinned (not whatever two_market's candidate is)
    summary="three-market model (FCR + aFRR capacity + DA): plan, calibrate, RL layer, replay, evaluate",
)


def delivery_cash(rep: pl.DataFrame) -> pl.DataFrame:
    """Daily delivery cash of the replay rows of one arm (see the module docstring): day, cash. Only terms known
    by the end of the next day (no full-period price mark)."""
    from bess.delivery.ledger import ETA_DIS, FEE, SPREAD
    rep = rep.sort("day").with_columns(pl.col("afrr_energy_eur").fill_null(0.0))
    chain_end = rep["chain_start"].shift(-1, fill_value=True)
    gap = pl.when(chain_end).then(pl.col("end_gap_mwh") * pl.col("mean_price") * ETA_DIS).otherwise(0.0)
    return rep.select("day", ((1 - FEE) * pl.col("afrr_energy_eur") - pl.col("c0_eur") + gap
                              - SPREAD * pl.col("turnover_mwh")
                              - pl.col("da_short_mwh") * (pl.col("mean_price") + SPREAD)).alias("cash"))


def qa_published(d: dt.date, D: dt.date) -> bool:
    """Whether the quality-assured activation of day d is published at the first gate of delivery day D (D-1):
    d's month is at least two months before the gate's month."""
    g = D - dt.timedelta(days=1)
    return (g.year * 12 + g.month) - (d.year * 12 + d.month) >= 2


def fcr_k(two: pl.DataFrame, three: pl.DataFrame, blocks: pl.DataFrame, start: dt.date, end: dt.date,
          two_op: pl.DataFrame | None = None, three_op: pl.DataFrame | None = None) -> pl.DataFrame:
    """K per day from the daily delivery cash of the pinned two-market arm (`two`) and of the reference plan
    (`three`), and the reference plan's FCR blocks per day (`blocks`: day, n_blocks); with `two_op` / `three_op`
    (the same arms replayed with the operational activation) point in time (qa_published)."""
    def pairs(a, b):
        J = a.join(b, on="day", suffix="_3").join(blocks, on="day")
        return {r["day"]: (r["cash"] - r["cash_3"], r["n_blocks"]) for r in J.iter_rows(named=True)}
    jd = pairs(two, three)
    jo = pairs(two_op, three_op) if two_op is not None else jd
    rows = []
    for D in pl.date_range(start, end, eager=True).to_list():
        w = []
        for i in range(*K_WINDOW):
            d = D - dt.timedelta(days=i)
            if d in jd:
                w.append(jd[d] if qa_published(d, D) else jo[d])
        loss, nb = sum(x[0] for x in w), sum(x[1] for x in w)
        rows.append({"day": D, "k": float(np.clip((loss + K_WEIGHT * K_PRIOR) / (nb + K_WEIGHT), 0.0, K_MAX)),
                     "n_blocks": float(nb)})
    return pl.DataFrame(rows)


def calibrate(cfg: dict) -> None:
    from bess.core import calendar as cal
    path = cfg["paths"][0]
    other, arm = MODEL.inputs["k_two_market"]
    c2 = common.external_settings(cfg, other)
    plan2, tier2 = arm.split("|")
    sel = lambda df, p, t: df.filter((pl.col("plan") == p) & (pl.col("tier") == t) & (pl.col("path") == path))
    two = delivery_cash(sel(pl.read_parquet(c2["results"] / "replay.parquet"), plan2, tier2))
    three = delivery_cash(sel(pl.read_parquet(cfg["results"] / "replay.parquet"), *REFERENCE))
    if two.height == 0 or three.height == 0:
        raise SystemExit(f"calibrate needs {plan2}|{tier2} and {'|'.join(REFERENCE)} replayed on path {path}")
    nb = pl.read_parquet(cfg["plans_dir"] / f"{REFERENCE[0]}_daily.parquet").select(
        "day", pl.col("fcr_blocks").alias("n_blocks"))
    from bess.input.afrr_energy import ACTIVATED_OP
    if not ACTIVATED_OP.exists():                    # checked here: a worker that exits would leave the pool waiting
        raise SystemExit(f"{ACTIVATED_OP} missing (python -m bess afrr-energy operational)")
    op = replay_k_operational(cfg, c2, plan2, tier2, path, two, three)
    two_op = delivery_cash(op.filter(pl.col("plan") == plan2))
    three_op = delivery_cash(op.filter(pl.col("plan") == REFERENCE[0]))
    K = fcr_k(two, three, nb, cal.to_date(cfg["start"]), cal.to_date(cfg["end"]), two_op, three_op)
    common.atomic_write(cfg["results"] / "fcr_k.parquet", K.write_parquet)
    print(K.group_by(pl.col("day").dt.year().alias("year"), pl.col("day").dt.quarter().alias("quarter"))
          .agg(pl.col("k").mean().round(1)).sort("year", "quarter"))


def replay_k_operational(cfg, c2, plan2, tier2, path, two, three) -> pl.DataFrame:
    """The two K arms replayed on their days with the operational aFRR activation (replay_k_operational.parquet)."""
    from bess.delivery.replay import run_arms
    jobs = [(plan2, c2["plans_dir"] / f"{plan2}.parquet", tier2, path, cfg.get("lead", 2), two["day"].sort().to_list(),
             cfg["profile"], "operational"),
            (REFERENCE[0], cfg["plans_dir"] / f"{REFERENCE[0]}.parquet", REFERENCE[1], path, cfg.get("lead", 2),
             three["day"].sort().to_list(), cfg["profile"], "operational")]
    R = run_arms(jobs, 2)
    common.atomic_write(cfg["results"] / "replay_k_operational.parquet", R.write_parquet)
    return R


WITH_K = ("fcr_share", "end_L100")             # plans that value FCR net of K


def _plan(cfg, args):
    names = args.plans.split(",") if args.plans else list(WITH_K)
    k_file = cfg["results"] / "fcr_k.parquet"
    if any(n in WITH_K for n in names) and not k_file.exists():
        raise SystemExit(f"{k_file} missing: run plan-reference, replay-reference and calibrate first")
    common.plan(MODEL, cfg, names, extra={n: {"fcr_k": str(k_file)} for n in names if n in WITH_K})


def _rl(cfg, args):
    from bess.rl import value_layer
    if not cfg.get("rl", True):
        raise SystemExit("rl: false in the settings")
    base = common.plan_specs(MODEL, cfg, ["fcr_share"])["fcr_share"]
    value_layer.run(cfg, dict(base, fcr_k=str(cfg["results"] / "fcr_k.parquet")), fcr=True)


def _all(cfg, args):
    for f in ("fcr_k.parquet", "replay.parquet", "replay_k_operational.parquet"):   # no output of an earlier run survives
        (cfg["results"] / f).unlink(missing_ok=True)
    common.plan(MODEL, cfg, ["fcr_blocks", "bid80"])
    common.replay(MODEL, cfg, arms=[REFERENCE], paths=cfg["paths"][:1], merge=False)
    calibrate(cfg)
    args.plans = None
    _plan(cfg, args)
    M = common.effective(MODEL, cfg)
    if cfg.get("rl", True):
        _rl(cfg, args)
    common.replay(M, cfg, merge=False)
    common.evaluate(M, cfg)


def margin_table(sweep: Path) -> pl.DataFrame:
    """Development-day metrics of the candidate and the controls in every sweep run (<sweep>/m*/)."""
    from bess.delivery.ledger import ledger, mark_of, net
    rows = []
    for d in sorted(Path(sweep).glob("m*/")):
        run = common.read_run(d)
        if run is None or run.get("model") != MODEL.name or "all" not in run["steps"]:
            raise SystemExit(f"sweep run {d} has no record of a complete run (three-market all)")
        if run.get("outputs") != common.outputs({"results": d}):
            raise SystemExit(f"sweep run {d}: its files differ from its run record")
        if run["settings"].get("rl", True) is not False:
            raise SystemExit(f"sweep run {d} was run with the RL layer (the margin is chosen with rl=false)")
        h = float(run["settings"].get("fcr_margin_h", 0.0))
        rep = pl.read_parquet(d / "replay.parquet").filter(
            (pl.col("path") == run["settings"]["paths"][0]) & pl.col("day").is_between(*MARGIN_DEV))
        mark = mark_of(rep)
        L = ledger(rep, d / "plans", mark)
        for k in (0.0, 1.0):
            n = net(L, k=k).group_by("arm").agg(pl.col("net_eur").mean().alias(f"net_k{k:g}"), pl.len().alias("days"))
            if k == 0.0:
                tab = n
            else:
                tab = tab.join(n.drop("days"), on="arm")
        on = pl.col("fcr_on_s").sum()
        ex = rep.with_columns(pl.concat_str("plan", "tier", separator="|").alias("arm")).group_by("arm").agg(
            pl.when(on > 0).then(pl.col("band_exit_s").sum() / on * 100).alias("band_exit_pct"),
            pl.when(on > 0).then(pl.col("band_exit_10kwh_s").sum() / on * 100).alias("band_exit_10kwh_pct"),
            (pl.col("fcr_short_mwh").sum() / pl.len() * 1000).alias("fcr_short_kwh_day"))
        same = {k: v for k, v in run["settings"].items() if k not in ("fcr_margin_h", "results_dir")}
        days = rep.with_columns(pl.concat_str("plan", "tier", separator="|").alias("arm")).group_by("arm").agg(
            pl.col("day").unique().sort().cast(pl.Utf8).str.join(",").alias("dev_days"))   # per arm
        rows.append(tab.join(ex, on="arm").join(days, on="arm").with_columns(
            pl.lit(h).alias("fcr_margin_h"), pl.lit(common._rel(d)).alias("run"),
            pl.lit(json.dumps(same, sort_keys=True)).alias("settings"),
            pl.lit(json.dumps(run.get("upstream", {}), sort_keys=True)).alias("upstream")))
    if not rows:
        raise SystemExit(f"no sweep runs under {sweep}")
    T = pl.concat(rows).sort("fcr_margin_h", "arm")
    check_sweep(T)
    return T.drop("settings", "dev_days", "upstream")


def check_sweep(T: pl.DataFrame) -> None:
    """The runs of a sweep differ only in fcr_margin_h: one run per margin of MARGIN_GRID, the same settings (incl.
    the primary path) and the same development days, every arm in every run."""
    runs = T.unique("run")
    if runs["fcr_margin_h"].n_unique() != runs.height:
        raise SystemExit(f"several sweep runs with the same margin: {runs.select('run', 'fcr_margin_h').rows()}")
    if sorted(runs["fcr_margin_h"].to_list()) != sorted(MARGIN_GRID):
        raise SystemExit(f"sweep margins {sorted(runs['fcr_margin_h'].to_list())}, the rule needs {list(MARGIN_GRID)}")
    if runs["settings"].n_unique() != 1:
        raise SystemExit("sweep runs differ in other settings than fcr_margin_h (paths, dates, bids, ...)")
    if T["dev_days"].n_unique() != 1:
        raise SystemExit("sweep runs or arms replayed different development days")
    if "upstream" in T.columns and T["upstream"].n_unique() != 1:
        raise SystemExit("sweep runs computed from different upstream artifacts (bids, forecaster, two-market run)")
    want = sorted(f"{p}|{t}" for p, t in common.effective(MODEL, {"rl": False}).arms)
    if sorted(T.filter(pl.col("run") == T["run"][0])["arm"].to_list()) != want:
        raise SystemExit(f"sweep runs replayed other arms than the model without the RL layer: {want}")
    if T.group_by("run").agg(pl.col("arm").sort().str.join(",")).get_column("arm").n_unique() != 1:
        raise SystemExit("sweep runs replayed different arms")


def select_margin(T: pl.DataFrame) -> tuple[float, bool]:
    """The rule of the module docstring on the candidate's development-day band exits: (margin, whether a margin
    of the grid meets the tolerance)."""
    c = T.filter(pl.col("arm") == MODEL.base_candidate).sort("fcr_margin_h")
    ok = c.filter(pl.col("band_exit_10kwh_pct") <= MARGIN_EXIT_PCT)
    return (float(ok["fcr_margin_h"][0]), True) if ok.height else (float(c["fcr_margin_h"][-1]), False)


def margin(cfg, args):
    sweep = Path(args.sweep) if args.sweep else cfg["results"].parent / f"{cfg['results'].name}_margin"
    T = margin_table(sweep)
    h, met = select_margin(T)
    common.atomic_write(sweep / "margin_table.csv", lambda t: T.write_csv(t, float_precision=3))
    choice = {"fcr_margin_h": h, "tolerance_met": met,
              "rule": f"smallest margin with {MODEL.base_candidate} band_exit_10kwh_pct <= {MARGIN_EXIT_PCT} on "
                      f"{MARGIN_DEV[0]}..{MARGIN_DEV[1]}, else the largest", "grid": list(MARGIN_GRID),
              "runs": {r: common.run_content(common.read_run(common.REPO_ROOT / r))     # content, not step times
                       for r in sorted(set(T["run"].to_list()))}}
    common.atomic_write(sweep / "margin_choice.json", lambda t: t.write_text(json.dumps(choice, indent=2) + "\n"))
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=200, float_precision=2):
        print(T.drop("run"))
    print(f"chosen fcr_margin_h = {h} ({'tolerance met' if met else 'NO margin of the grid meets the tolerance'}; "
          f"set it in configs/three_market.yaml); {sweep / 'margin_table.csv'}")
    if cfg.get("fcr_margin_h") != h:
        print(f"  note: configs/three_market.yaml has fcr_margin_h = {cfg.get('fcr_margin_h')}")


STEPS = {
    "plan-reference": ("plans without K: fcr_blocks (reference) and bid80 (control)",
                       lambda cfg, args: common.plan(MODEL, cfg, ["fcr_blocks", "bid80"])),
    "replay-reference": ("replay of the reference arm on the primary path (input of calibrate)",
                         lambda cfg, args: common.replay(MODEL, cfg, arms=[REFERENCE], paths=cfg["paths"][:1])),
    "calibrate": ("K per day from the reference and the two-market replay", lambda cfg, args: calibrate(cfg)),
    "plan": ("plans with K: fcr_share and end_L100 (or --plans)", _plan),
    "rl": ("RL layer: grid plans (with K), reward cache, walk-forward FQI, plan rl_fqi", _rl),
    "replay": ("delivery replay of every arm and path",
               lambda cfg, args: common.replay(common.effective(MODEL, cfg), cfg)),
    "evaluate": ("ledger, paired differences vs the own controls, simultaneous check",
                 lambda cfg, args: common.evaluate(common.effective(MODEL, cfg), cfg)),
    "all": ("every step in order", _all),
    "margin": ("choose fcr_margin_h from the sweep runs (--sweep, default results/three_market_margin)", margin,
               False),                         # reads the sweep, writes no result of this model's run
}


def main(argv: list[str] | None = None) -> None:
    common.cli(MODEL, argv, STEPS, extra=[(("--sweep",), dict(default=None, help="margin: directory of the sweep runs"))])


if __name__ == "__main__":
    main()
