"""aFRR capacity market: power and energy reservation, exclusivity with FCR blocks."""
import datetime as dt

import numpy as np
import pytest

from bess.core.config import Battery
from bess.core.markets.afrr import AFRRMarket
from bess.core.markets.day_ahead import DayAheadMarket
from bess.core.markets.fcr import FCRMarket
from bess.input.fcr import block_of_steps
from bess.milp.model import solve_schedule

ISEA = Battery.from_yaml("battery_isea.yaml")


def test_afrr_reserves_power_and_energy():
    day = dt.date(2025, 6, 10)
    blk = block_of_steps(day, 1.0)
    flat = np.full(24, 50.0)
    bid = np.full(6, 10.0)                                   # EUR/MW/h
    r = solve_schedule(flat, 1.0, ISEA, [DayAheadMarket(), AFRRMarket(blk, bid, bid)], e_init=1.0, e_final=1.0)
    cp, cn = r.market_vars["c_pos"], r.market_vars["c_neg"]
    # stored energy must cover 1 h of full activation: e >= c_pos / eta_dis and e <= E - c_neg x eta_ch at every step
    e, blk_e = r.schedule.e, np.r_[blk, blk[-1]]
    assert np.all(e[:-1] >= cp[blk] / ISEA.eta_dis - 1e-6) and np.all(e[1:] >= cp[blk] / ISEA.eta_dis - 1e-6)
    assert np.all(e <= ISEA.e_max_mwh - cn[blk_e] * ISEA.eta_ch + 1e-6)
    assert cp[0] == pytest.approx(ISEA.eta_dis * 1.0, abs=1e-6)     # block 0 starts at the fixed 1.0 MWh
    assert np.allclose(cn[1:], 1.0, atol=1e-6)    # down: 1 MW power cap (block 0 charges a little for block 1)
    # start at 0.4 MWh: positive capacity limited by the stored energy
    r = solve_schedule(flat, 1.0, ISEA, [DayAheadMarket(), AFRRMarket(blk, bid, np.zeros(6))], e_init=0.4,
                       e_final=None)
    assert r.market_vars["c_pos"][0] <= 0.4 * ISEA.eta_dis + 1e-6


def test_fcr_block_excludes_afrr():
    day = dt.date(2025, 6, 10)
    blk = block_of_steps(day, 1.0)
    flat = np.full(24, 50.0)
    fixed = np.array([1, 0, 0, 0, 0, 0])
    ms = [DayAheadMarket(), FCRMarket(blk, np.full(6, 100.0), 0.8, fixed),
          AFRRMarket(blk, np.full(6, 10.0), np.full(6, 10.0))]
    r = solve_schedule(flat, 1.0, ISEA, ms, e_init=1.0, e_final=None)
    assert r.market_vars["c_pos"][0] == pytest.approx(0.0, abs=1e-9)
    assert r.market_vars["c_neg"][0] == pytest.approx(0.0, abs=1e-9)
    assert r.market_vars["c_pos"][1] > 0.5
