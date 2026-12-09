"""The two models: definitions kept apart, K calibration, ledger and the learned capacity bid rule."""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from bess.bidding import capacity as B
from bess.delivery.ledger import ledger, net
from bess.models import registry
from bess.models.three_market import K_PRIOR, K_WEIGHT, fcr_k


def test_two_models_are_separate():
    two, three = registry()["two_market"], registry()["three_market"]
    assert all(s.get("fcr") is None for s in two.plans.values())               # aFRR + DA only
    assert all(s.get("fcr") in ("block", "split") for s in three.plans.values())
    assert three.plans["fcr_share"]["fcr"] == "split"
    for m in (two, three):
        arms = {f"{p}|{t}" for p, t in m.arms}
        assert m.candidate in arms and set(m.controls) <= arms
    assert three.inputs == {"k_two_market": ("two_market", "learned|sv75_0.3")}            # pinned K input
    assert not hasattr(three, "external")                                              # no cross-model control


def test_fcr_k_uses_only_days_up_to_d_minus_3_and_shrinks_to_the_prior():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(10)]
    two = pl.DataFrame({"day": days, "cash": [100.0] * 10})
    three = pl.DataFrame({"day": days, "cash": [100.0 - 20.0 * 2] * 10})         # 20 EUR lost per block, 2 blocks
    blocks = pl.DataFrame({"day": days, "n_blocks": [2.0] * 10})
    K = fcr_k(two, three, blocks, days[0], days[-1])
    k = dict(zip(K["day"].to_list(), K["k"].to_list()))
    assert k[days[0]] == k[days[1]] == k[days[2]] == pytest.approx(K_PRIOR)    # nothing complete before D-2 ends
    n = 2.0 * 3                                                               # days[5]: days 0..2 known
    assert k[days[5]] == pytest.approx((20.0 * n + K_WEIGHT * K_PRIOR) / (n + K_WEIGHT))
    three2 = three.with_columns(pl.when(pl.col("day") == days[4]).then(-1e6).otherwise(pl.col("cash")).alias("cash"))
    k2 = dict(zip(*fcr_k(two, three2, blocks, days[0], days[-1]).select("day", "k").to_dict(as_series=False).values()))
    assert k2[days[6]] == k[days[6]] and k2[days[7]] != k[days[7]]           # day 4 enters at D = day 7


def test_ledger_values_stored_energy_once_per_replay_chain(tmp_path):
    days = [dt.date(2024, 3, 1) + dt.timedelta(days=i) for i in range(3)]
    pl.DataFrame({"day": days, "fcr_eur": [20.0] * 3, "afrr_eur": [30.0] * 3, "da_eur": [50.0] * 3,
                  "e_start_mwh": [1.0, 1.2, 0.8], "e_end_mwh": [1.2, 0.9, 1.5],
                  "fcr_blocks": [1.0] * 3}).write_parquet(tmp_path / "p_daily.parquet")
    # chain 1: days 0-1 (opening 1.0, planned close 0.9, actual 0.1 above); chain 2: day 2 (opening 0.8)
    rep = pl.DataFrame({"plan": ["p"] * 3, "tier": ["m50"] * 3, "path": ["mid_bid"] * 3, "day": days,
                        "chain_start": [True, False, True], "end_gap_mwh": [0.05, 0.1, -0.2],
                        "afrr_energy_eur": [10.0, None, 0.0], "c0_eur": [5.0, 0.0, 0.0], "turnover_mwh": [0.2, 0, 0],
                        "da_short_mwh": [0.01, 0, 0], "mean_price": [80.0, 100.0, 90.0],
                        "afrr_award_mwh": [6.0, 0, 0], "afrr_unbacked_pos_mwh": [0.5, 0, 0],
                        "afrr_unbacked_neg_mwh": [0.0, 0, 0], "fcr_exit_eur": [0.0] * 3})
    L = ledger(rep, tmp_path, mark=100.0).sort("day")
    assert L["inv_eur"].to_list() == pytest.approx([0.0, (0.9 + 0.1 - 1.0) * 95.0, (1.5 - 0.2 - 0.8) * 95.0])
    assert L["base_eur"][0] == pytest.approx(50 + 20 + 30 + 10 - 5)
    n0 = 105.0 - 50 * 0.2 - 0.1 * (20 + 30 + 10) - 0.01 * (80 + 50)
    assert net(L)["net_eur"][0] == pytest.approx(n0)
    assert net(L, k=1.0)["net_eur"][0] == pytest.approx(n0 - 30.0 / 6.0 * 0.5)
    assert net(L)["arm"][0] == "p|m50" and net(L)["path"][0] == "mid_bid"


def test_k_delivery_cash_uses_only_the_day_and_its_successor():
    from bess.models.three_market import delivery_cash
    days = [dt.date(2024, 3, 1) + dt.timedelta(days=i) for i in range(3)]
    rep = pl.DataFrame({"day": days, "chain_start": [True, False, False], "end_gap_mwh": [0.1, 0.2, 0.3],
                        "afrr_energy_eur": [10.0, 0.0, 0.0], "c0_eur": [0.0] * 3, "turnover_mwh": [0.0] * 3,
                        "da_short_mwh": [0.0] * 3, "mean_price": [80.0, 90.0, 100.0]})
    a = delivery_cash(rep)
    b = delivery_cash(rep.with_columns(pl.when(pl.col("day") == days[2]).then(1e4).otherwise(pl.col("mean_price"))
                                       .alias("mean_price")))
    assert a["cash"][0] == b["cash"][0] == pytest.approx(9.0)        # no full-period price mark
    assert a["cash"][2] == pytest.approx(0.3 * 100.0 * 0.95)          # the chain end values its own gap


def test_bid_revenue_and_quantile_choice():
    m = np.array([10.0, 10.0])
    assert np.allclose(B.revenue(np.array([9.0, 11.0]), m), [36.0, 0.0])
    q = np.log(np.tile(np.linspace(0.5, 2.0, len(B.TAUS)), (1, 1)))        # quantiles of log(m / ref)
    bid, p = B.bid_from_quantiles(q, np.array([10.0]), with_prob=True)
    j = int(np.argmax(10 * np.exp(q[0]) * (1 - B.TAUS)))
    assert bid[0] == pytest.approx(10 * np.exp(q[0, j])) and p[0] == pytest.approx(1 - B.TAUS[j])


# ----------------------------------------------------------------------------- registry, provenance, FCR margin

def test_registry_discovers_models_in_dependency_order():
    from bess.models import modules, resolve
    names = list(modules())
    assert names.index("two_market") < names.index("three_market")
    assert registry()["three_market"].requires == ["two_market"] and registry()["two_market"].requires == []
    assert resolve("three-market") == "three_market"
    with pytest.raises(SystemExit, match="unknown model"):
        resolve("four-market")


def test_fcr_margin_reaches_every_fcr_plan_and_only_those(tmp_path):
    from bess.models import common
    three, two = registry()["three_market"], registry()["two_market"]
    bids = tmp_path / "bids.parquet"
    pl.DataFrame({"day": [dt.date(2024, 1, 1)]}).write_parquet(bids)
    cfg = {"bids": str(bids), "fcr_margin_h": 0.125}
    specs = common.plan_specs(three, cfg, list(three.plans))
    assert all(s["fcr_margin_h"] == 0.125 for s in specs.values())
    assert all("fcr_margin_h" not in s for s in common.plan_specs(two, cfg, list(two.plans)).values())


def test_fcr_margin_keeps_planned_energy_inside_the_band():
    from bess.core.config import Battery
    from bess.core.markets.fcr import P_FACTOR, FCRMarket
    from bess.milp.model import solve_schedule
    b = Battery.from_yaml("battery_isea.yaml")
    p_vl = b.p_max_mw / P_FACTOR
    prices = 50 + 100 * np.sin(np.arange(96) / 96 * 4 * np.pi)
    blk = np.arange(96) // 16
    for margin in (0.0, 0.25):
        band = p_vl * (0.25 + margin)
        r = solve_schedule(prices, 0.25, b, [FCRMarket(blk, np.full(6, 1.0), p_vl, fixed=np.ones(6, int),
                                                       band_h=0.25 + margin)], e_init=1.0, e_final=None)
        assert r.schedule.e.min() >= band - 1e-6 and r.schedule.e.max() <= b.e_max_mwh - band + 1e-6


def test_ledger_charges_fcr_time_outside_the_band_only_in_the_penalty_scenario(tmp_path):
    day = dt.date(2024, 3, 1)
    pl.DataFrame({"day": [day], "fcr_eur": [100.0], "afrr_eur": [0.0], "da_eur": [0.0], "e_start_mwh": [1.0],
                  "e_end_mwh": [1.0], "fcr_blocks": [6.0]}).write_parquet(tmp_path / "p_daily.parquet")
    rep = pl.DataFrame({"plan": ["p"], "tier": ["m50"], "path": ["mid_bid"], "day": [day], "chain_start": [True],
                        "end_gap_mwh": [0.0], "afrr_energy_eur": [0.0], "c0_eur": [0.0], "turnover_mwh": [0.0],
                        "da_short_mwh": [0.0], "mean_price": [80.0], "afrr_award_mwh": [0.0],
                        "afrr_unbacked_pos_mwh": [0.0], "afrr_unbacked_neg_mwh": [0.0],
                        "band_exit_s": [8640], "fcr_on_s": [86400], "fcr_exit_eur": [7.0]})
    L = ledger(rep, tmp_path, mark=80.0)
    assert net(L)["net_eur"][0] == pytest.approx(100.0 - 10.0)                   # fee only
    # k = 1: the replay's pay of the seconds outside the band (per quarter of its block), not a daily share
    assert net(L, k=1.0)["net_eur"][0] == pytest.approx(100.0 - 10.0 - 7.0)
    with pytest.raises(ValueError, match="fcr_exit_eur"):
        net(L.drop("fcr_exit_eur"), k=1.0)


def test_external_results_are_checked_against_their_run_record(tmp_path, model_configs):
    _configs = model_configs
    from bess.models import common
    two_m, three_m = registry()["two_market"], registry()["three_market"]
    c2, c3 = _configs(tmp_path)
    cfg3 = common.settings(three_m, str(c3))
    with pytest.raises(SystemExit, match="replay missing"):
        common.external_settings(cfg3, "two_market")
    bids = tmp_path / "bids.parquet"
    pl.DataFrame({"day": [dt.date(2024, 1, 1)], "bid": [1.0]}).write_parquet(bids)
    c2, c3 = _configs(tmp_path, bids=str(bids))
    cfg2 = common.settings(two_m, str(c2))
    cfg2["results"].mkdir(parents=True)
    rep = pl.DataFrame({"plan": ["learned"] * 2, "tier": ["sv75_0.3"] * 2, "path": ["mid_bid_rid"] * 2,
                        "day": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]})
    rep.write_parquet(cfg2["results"] / "replay.parquet")
    with pytest.raises(SystemExit, match="not computed by a full run"):   # no run.json
        common.external_settings(cfg3, "two_market")
    common.write_run(cfg2, two_m, "all")
    run = common.read_run(cfg2["results"])
    assert run["replayed"]["mid_bid_rid"] == {"first": "2024-01-01", "last": "2024-01-02", "days": 2, "arms": 1}
    assert str(bids) in run["upstream"] and "replay.parquet" in run["outputs"]
    assert common.external_settings(cfg3, "two_market")["results"] == cfg2["results"]
    rep.head(1).write_parquet(cfg2["results"] / "replay.parquet")                      # replay changed afterwards
    with pytest.raises(SystemExit, match="differ from its run record"):
        common.external_settings(cfg3, "two_market")
    rep.write_parquet(cfg2["results"] / "replay.parquet")
    (cfg2["results"] / "plans").mkdir()
    (cfg2["results"] / "plans" / "learned_daily.parquet").write_bytes(b"x")          # settlement added afterwards
    with pytest.raises(SystemExit, match="differ from its run record"):
        common.external_settings(cfg3, "two_market")
    common.write_run({**cfg2, "end": "2026-01-01"}, two_m, "all")                       # steps reset by other settings
    common.write_run(cfg2, two_m, "replay")                                            # a replay alone: plans unproven
    with pytest.raises(SystemExit, match="not computed by a full run"):
        common.external_settings(cfg3, "two_market")
    common.write_run(cfg2, two_m, "plan")                                              # plan + replay: order unproven
    with pytest.raises(SystemExit, match="not computed by a full run"):
        common.external_settings(cfg3, "two_market")
    common.write_run(cfg2, two_m, "all")
    assert set(common.read_run(cfg2["results"])["steps"]) == {"all"}
    common.write_run(cfg2, two_m, "replay")                                            # a step after a full run
    assert set(common.read_run(cfg2["results"])["steps"]) == {"replay"}
    with pytest.raises(SystemExit, match="not computed by a full run"):
        common.external_settings(cfg3, "two_market")
    common.write_run(cfg2, two_m, "all")
    pl.DataFrame({"day": [dt.date(2024, 1, 1)], "bid": [2.0]}).write_parquet(bids)      # other learned bids now
    with pytest.raises(SystemExit, match="learned bids"):
        common.external_settings(cfg3, "two_market")
    pl.DataFrame({"day": [dt.date(2024, 1, 1)], "bid": [1.0]}).write_parquet(bids)
    assert common.external_settings(cfg3, "two_market")["results"] == cfg2["results"]
    common.write_run({**cfg2, "end": "2026-01-01"}, two_m, "all")                       # other settings
    with pytest.raises(SystemExit, match="not computed by a full run"):
        common.external_settings(cfg3, "two_market")
    _configs(tmp_path, end="2026-01-01", bids=str(bids))
    common.write_run(common.settings(two_m, str(c2)), two_m, "all")
    with pytest.raises(SystemExit, match="cover"):                                     # does not cover the end
        common.external_settings(cfg3, "two_market")
    _configs(tmp_path, lead=3, bids=str(bids))
    with pytest.raises(SystemExit, match="lead"):
        common.external_settings(cfg3, "two_market")
    _configs(tmp_path, paths=["mid_bid"], bids=str(bids))
    with pytest.raises(SystemExit, match="paths"):
        common.external_settings(cfg3, "two_market")


def test_set_overrides_parse_yaml_values():
    from bess.models.common import parse_set
    assert parse_set(["fcr_margin_h=0.125", "paths=[mid_bid_rid]", "end=2025-03-06"]) == {
        "fcr_margin_h": 0.125, "paths": ["mid_bid_rid"], "end": dt.date(2025, 3, 6)}
    with pytest.raises(SystemExit):
        parse_set(["novalue"])


def test_plans_option_belongs_to_the_plan_step(tmp_path, model_configs):
    from bess.models import common
    c2, _ = model_configs(tmp_path)
    with pytest.raises(SystemExit, match="--plans is an option of the step plan"):
        common.cli(registry()["two_market"], ["all", "--plans", "learned", "--config", str(c2)],
                   {"all": ("x", lambda cfg, args: None)})


def test_atomic_write_leaves_the_old_file_when_writing_fails(tmp_path):
    from bess.core.files import atomic_write
    f = tmp_path / "x.csv"
    f.write_text("old")

    def fail(t):
        t.write_text("half")
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        atomic_write(f, fail)
    assert f.read_text() == "old" and [p.name for p in tmp_path.iterdir()] == ["x.csv"]


def test_margin_rule_and_sweep_checks():
    from bess.models import common
    from bess.models.three_market import MARGIN_GRID, MODEL, check_sweep, select_margin
    rows = []
    for i, h in enumerate(MARGIN_GRID):
        for arm in [f"{p}|{t}" for p, t in common.effective(MODEL, {"rl": False}).arms]:
            rows.append({"run": f"m{h}", "fcr_margin_h": h, "arm": arm, "settings": "{}", "dev_days": "d", "upstream": "u",
                         "band_exit_10kwh_pct": [5.0, 0.5, 0.1, 0.0][i] if arm == MODEL.base_candidate else 9.0})
    T = pl.DataFrame(rows)
    check_sweep(T)
    assert select_margin(T) == (0.125, True)
    assert select_margin(T.with_columns(pl.lit(3.0).alias("band_exit_10kwh_pct"))) == (max(MARGIN_GRID), False)
    bad = {"two runs with one margin": T.with_columns(pl.when(pl.col("run") == "m0.25").then(0.125)
                                                      .otherwise(pl.col("fcr_margin_h")).alias("fcr_margin_h")),
           "other settings": T.with_columns(pl.when(pl.col("run") == "m0.0").then(pl.lit('{"paths": 1}'))
                                            .otherwise(pl.col("settings")).alias("settings")),
           "other days": T.with_columns(pl.when(pl.col("run") == "m0.0").then(pl.lit("e"))
                                        .otherwise(pl.col("dev_days")).alias("dev_days")),
           "missing arm": T.filter(~((pl.col("run") == "m0.0") & (pl.col("arm") == "bid80|m50"))),
           "missing margin": T.filter(pl.col("run") != "m0.375"),
           "other upstream": T.with_columns(pl.when(pl.col("run") == "m0.0").then(pl.lit("v"))
                                            .otherwise(pl.col("upstream")).alias("upstream")),
           "arms with the RL layer": pl.concat([T, T.filter(pl.col("arm") == "bid80|m50").with_columns(
               pl.lit("rl_fqi|sv75_0.3").alias("arm"))])}
    for why, t in bad.items():
        with pytest.raises(SystemExit):
            check_sweep(t)


def test_upstream_binding_ignores_step_times():
    from bess.models.common import run_content
    run = {"model": "m", "settings": {"a": 1}, "upstream": {}, "outputs": {"x": "h"},
           "steps": {"all": {"finished": "2026-01-01T00:00:00"}}}
    later = {**run, "steps": {"all": {}, "evaluate": {"finished": "2026-02-01T00:00:00"}}}
    assert run_content(run) == run_content(later)
    assert run_content(run) != run_content({**run, "outputs": {"x": "other"}})
