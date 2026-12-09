"""FCR capacity market: parsing of the official results file, block mapping, MILP rules, information set."""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bess.core import calendar as cal
from bess.core.config import Battery
from bess.core.markets.day_ahead import DayAheadMarket
from bess.core.markets.fcr import BAND_H_V106, FCRMarket, band_hours, check_fcr_schedule, fcr_revenue
from bess.input.fcr import FCRPrices, block_of_steps, parse_day
from bess.milp.model import solve_schedule

ISEA = Battery(p_max_mw=1.0, e_max_mwh=2.0, eta_ch=0.95, eta_dis=0.95, soc_min=0.0, soc_max=1.0,
               c_deg_eur_per_mwh=0.0, max_cycles_per_day=2.0, cycle_basis="stored_charge")
P_VL = 0.8


def test_parse_official_results_file():
    df = parse_day((Path(__file__).parent / "data" / "fcr_results_2026-11-27.xlsx").read_bytes(), dt.date(2026, 11, 27))
    assert df["block"].to_list() == list(range(6)) and df["tender"].to_list() == [1] * 6
    assert df["price_eur_mw"].to_list() == [11.66, 47.23, 34.14, 27.78, 43.6, 48.56]
    with pytest.raises(ValueError, match="file is for"):
        parse_day((Path(__file__).parent / "data" / "fcr_results_2026-11-27.xlsx").read_bytes(), dt.date(2026, 11, 28))


@pytest.mark.parametrize("day,dt_h,counts", [
    (dt.date(2026, 6, 10), 1.0, [4] * 6), (dt.date(2026, 6, 10), 0.25, [16] * 6),
    (dt.date(2026, 3, 29), 1.0, [3, 4, 4, 4, 4, 4]), (dt.date(2026, 10, 25), 0.25, [20, 16, 16, 16, 16, 16])])
def test_blocks_follow_local_time(day, dt_h, counts):
    b = block_of_steps(day, dt_h)
    assert len(b) == cal.expected_steps(day, dt_h) and np.bincount(b).tolist() == counts
    assert (np.diff(b) >= 0).all()


def _prices(n=96, seed=0):
    rng = np.random.default_rng(seed)
    return 80 + 40 * np.sin(np.arange(n) / n * 4 * np.pi) + rng.normal(0, 5, n)


def test_fcr_milp_extremes():
    day, p = dt.date(2026, 6, 10), _prices()
    blk = block_of_steps(day, 0.25)
    da = solve_schedule(p, 0.25, ISEA, [DayAheadMarket()], e_final=None)
    r0 = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.zeros(6), P_VL)], e_final=None)
    assert r0.market_vars["y_fcr"].sum() == 0 and r0.objective == pytest.approx(da.objective, abs=1e-6)
    r1 = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.full(6, 1000.0), P_VL)], e_final=None)
    assert np.round(r1.market_vars["y_fcr"]).tolist() == [1] * 6
    assert np.abs(r1.schedule.p_ch).max() < 1e-9 and np.abs(r1.schedule.p_dis).max() < 1e-9
    assert r1.objective == pytest.approx(6 * 1000.0 * P_VL)
    assert fcr_revenue([1] * 6, np.full(6, 1000.0), P_VL) == pytest.approx(4800.0)


def test_fcr_band_and_no_da_in_fcr_blocks():
    day, p = dt.date(2026, 6, 10), _prices(seed=3)
    blk = block_of_steps(day, 0.25)
    fixed = np.array([0, 1, 0, 0, 1, 0])
    r = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.full(6, 30.0), P_VL, fixed)], e_final=None)
    on = fixed[blk] == 1
    assert np.abs(r.schedule.p_ch[on]).max() < 1e-9 and np.abs(r.schedule.p_dis[on]).max() < 1e-9
    e = r.schedule.e
    lo, hi = P_VL * BAND_H_V106, ISEA.e_max_mwh - P_VL * BAND_H_V106
    for t in np.flatnonzero(on):
        assert lo - 1e-6 <= e[t] <= hi + 1e-6 and lo - 1e-6 <= e[t + 1] <= hi + 1e-6
    assert check_fcr_schedule(r.schedule, fixed, blk, ISEA, P_VL) == 0
    # an empty battery cannot offer FCR in the first block
    r_empty = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.full(6, 1000.0), P_VL)],
                             e_init=0.0, e_final=None)
    assert round(r_empty.market_vars["y_fcr"][0]) == 0


def test_fcr_results_known_only_before_delivery_day():
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(10)]
    df = pl.DataFrame({"day": [d for d in days for _ in range(6)], "tender": [1] * 60, "block": list(range(6)) * 10,
                       "price_eur_mw": [float(i) for i in range(60)]})
    fcr = FCRPrices(df)
    d = dt.date(2026, 1, 6)
    known = fcr.known_for(d, 7)
    assert max(known) == d - dt.timedelta(days=1) and all(k < d for k in known)
    assert len(known) == 5                                           # 2026-01-01 .. 01-05


def test_da_information_same_at_fcr_and_da_gate_closure(mdata):
    for d in (dt.date(2025, 6, 10), dt.date(2025, 10, 26), dt.date(2026, 1, 5)):
        a = mdata.known_at(cal.gate_closure_utc(d, "08:00"), "13:00")
        b = mdata.known_at(cal.gate_closure_utc(d, "12:00"), "13:00")
        assert a.hour.last_ts == b.hour.last_ts and a.quarterhour.last_ts == b.quarterhour.last_ts


def test_band_follows_pq_version():
    """0.25 h in PQ-Bedingungen v1.04/v1.05, 1/3 h from v1.06 (2026-10-07); the wider band never lowers revenue."""
    assert band_hours(dt.date(2026, 10, 6)) == 0.25 and band_hours(dt.date(2026, 10, 7)) == pytest.approx(1 / 3)
    assert band_hours(dt.date(2022, 1, 1), "third") == pytest.approx(1 / 3)
    assert band_hours(dt.date(2026, 11, 1), "quarter") == 0.25
    with pytest.raises(ValueError):
        band_hours(dt.date(2024, 1, 1), "half")
    day = dt.date(2026, 11, 27)
    blk = block_of_steps(day, 0.25)
    p = np.tile(np.r_[np.full(24, 20.0), np.full(24, 200.0)], 2)
    r = {h: solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.full(6, 30.0), P_VL, band_h=h)],
                           e_final=None) for h in (0.25, 1 / 3)}
    assert r[0.25].objective >= r[1 / 3].objective - 1e-6
    for h, res in r.items():
        y = np.round(res.market_vars["y_fcr"]).astype(int)
        assert check_fcr_schedule(res.schedule, y, blk, ISEA, P_VL, band_h=h) == 0


def test_fcr_share_leaves_the_rest_of_the_block_to_da():
    """Split FCR: a share y of P_VL keeps P y free for FCR; the rest of the power trades DA in the same block."""
    day = dt.date(2026, 11, 27)
    blk = block_of_steps(day, 0.25)
    p = np.tile(np.r_[np.full(24, 20.0), np.full(24, 200.0)], 2)
    y = np.full(6, 0.5)
    r = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.zeros(6), P_VL, y, band_h=0.25, split=True)],
                       e_init=1.0, e_final=None)
    P = ISEA.p_max_mw
    assert r.schedule.p_dis.max() == pytest.approx(P * 0.5, abs=1e-6)     # P - P x y
    assert r.schedule.p_ch.max() == pytest.approx(P * 0.5, abs=1e-6)
    blocks = solve_schedule(p, 0.25, ISEA, [DayAheadMarket(), FCRMarket(blk, np.zeros(6), P_VL, np.ones(6), band_h=0.25)],
                            e_init=1.0, e_final=None)
    assert blocks.schedule.p_dis.max() == pytest.approx(0.0, abs=1e-9)       # whole blocks: no DA at all
