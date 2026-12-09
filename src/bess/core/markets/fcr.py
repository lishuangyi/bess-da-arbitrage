"""Frequency Containment Reserve (FCR), German capacity auction, combined with the day-ahead market.

Rules (regelleistung.net and the PQ-Bedingungen, verified 2026-12-03):
- daily auction, gate closure D-1 08:00 (before the DA gate closure at 12:00), six 4-hour products per day
  (local time 00-04 ... 20-24), symmetric, pay-as-cleared; minimum bid 1 MW (smaller units via a pool);
- a storage unit offers P_VL <= P_max / 1.25 (eq. 3.9: a quarter of P_VL stays free for SoC management);
- its stored energy must stay within [P_VL x h_band, E - P_VL x h_band] (eq. 3.7, 3.8) while it provides FCR, with
  h_band = 0.25 h in the binding German text of v1.04 (2022-06-03) and v1.05 (2024-07-05) and 1/3 h from v1.06
  (2026-10-07; the delta document shows the change; the non-binding English translation of v1.05 already printed
  1/3 h). v1.06 names no effective date (existing prequalifications are adapted within a transition period), so
  `band_hours` applies 1/3 h to delivery days from 2026-10-07 on (the conservative reading).

Model: y_b per block = share of P_VL offered in block b, price taker (bid 0, always accepted, paid the German
settlement price in EUR/MW per block).
- whole blocks (default, as the ISEA FCR index): y_b in {0, 1}; in a block with FCR the battery does not trade on
  the DA market (the remaining 0.2 MW is kept for SoC management) and its stored energy must lie in the band at
  every point of the block;
- split (`split=True`): y_b in [0, 1]; the block's remaining power and stored-energy range stay available to DA and
  aFRR, whose energy reservation adds to the FCR band (bess.core.markets.afrr).
Activation energy is not modelled here (it averages close to zero; its SoC drift is what the band and the SoC
management power are for); the delivery replay (bess.delivery.replay) simulates it per second.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from bess.core import calendar as cal
from bess.core.contracts import DayContext, Schedule
from bess.core.markets.base import Market

N_BLOCKS = 6
P_FACTOR = 1.25          # P_max >= 1.25 x P_VL (eq. 3.9)
BAND_H_V105 = 0.25       # energy band P_VL x 0.25 h (eq. 3.7, 3.8 of v1.04 and v1.05)
BAND_H_V106 = 1.0 / 3.0  # P_VL x 1/3 h (v1.06)
PQ_V106 = dt.date(2026, 10, 7)
BAND_RULES = ("versioned", "quarter", "third")


def band_hours(day, rule: str = "versioned") -> float:
    """Hours of P_VL kept free at both ends of the storage: "versioned" follows the PQ version of the delivery day,
    "quarter" / "third" impose 0.25 h / 1/3 h on every day (sensitivity)."""
    if rule == "quarter":
        return BAND_H_V105
    if rule == "third":
        return BAND_H_V106
    if rule != "versioned":
        raise ValueError(f"band rule {rule!r} not in {BAND_RULES}")
    return BAND_H_V106 if cal.to_date(day) >= PQ_V106 else BAND_H_V105


class FCRMarket(Market):
    """FCR next to the DA market in the daily MILP.

    `block_of_step`: FCR block (0..5) of every delivery period of the day (bess.input.fcr.block_of_steps).
    `block_prices`: EUR/MW per block used by the optimiser (a forecast, or realised prices for perfect foresight).
    `fixed`: optional offer per block (0/1, or the share if `split`) to impose instead of optimising it.
    `band_h`: hours of P_VL kept free at both ends of the storage in an FCR block (`band_hours`).
    `split`: continuous share of P_VL per block instead of whole blocks.
    """

    name = "fcr"
    block_hours = 4

    def __init__(self, block_of_step, block_prices, p_vl_mw: float | None = None, fixed=None,
                 gate_closure_local: str = "08:00", band_h: float = BAND_H_V106, split: bool = False):
        self.split = split
        self.block_of_step = np.asarray(block_of_step, int)
        self.block_prices = np.asarray(block_prices, float)
        if self.block_prices.shape != (N_BLOCKS,) or not np.isfinite(self.block_prices).all():
            raise ValueError(f"need {N_BLOCKS} finite block prices, got {self.block_prices}")
        self.p_vl = p_vl_mw
        self.fixed = None if fixed is None else np.asarray(fixed, float if split else int)
        self.gate_closure_local = gate_closure_local
        self.band_h = float(band_h)

    def gate_closure_utc(self, delivery_day) -> dt.datetime:
        return cal.gate_closure_utc(delivery_day, self.gate_closure_local)

    def _p_vl(self, ctx: DayContext) -> float:
        return ctx.battery.p_max_mw / P_FACTOR if self.p_vl is None else self.p_vl

    def add_variables(self, lp, ctx: DayContext) -> None:
        lo = hi = None
        if self.fixed is not None:
            lo = hi = self.fixed.astype(float)
        # split: y is the share of P_VL offered (continuous, 0..1); the block's remaining power and stored-energy
        # range stay available to DA and aFRR (PQ: concurrent products with separate qualified bands)
        lp.add_var("y_fcr", N_BLOCKS, 0.0 if lo is None else lo, 1.0 if hi is None else hi,
                   integer=not self.split)

    def add_occupancy_constraints(self, lp, ctx: DayContext) -> None:
        b, P = ctx.battery, ctx.battery.p_max_mw
        if len(self.block_of_step) != ctx.n:
            raise ValueError(f"block_of_step has {len(self.block_of_step)} steps, the day {ctx.n}")
        band = self._p_vl(ctx) * self.band_h
        lo_gap, hi_gap = max(0.0, band - b.e_min), max(0.0, b.e_upper - (b.e_max_mwh - band))
        if self.split:                             # aFRR adds its energy reservation on top of the FCR band
            lp.fcr_split_gaps = (lo_gap, hi_gap)
        for t in range(ctx.n):
            y = lp.idx("y_fcr", int(self.block_of_step[t]))
            # no DA position in an FCR block
            lp.add_row([(lp.idx("p_ch", t), 1.0), (y, P)], -np.inf, P)
            lp.add_row([(lp.idx("p_dis", t), 1.0), (y, P)], -np.inf, P)
            # stored energy in the band at the start and end of every period of the block
            for k in (t, t + 1):
                if lo_gap > 0:
                    lp.add_row([(lp.idx("e", k), 1.0), (y, -lo_gap)], b.e_min, np.inf)
                if hi_gap > 0:
                    lp.add_row([(lp.idx("e", k), 1.0), (y, hi_gap)], -np.inf, b.e_upper)

    def add_revenue(self, lp, ctx: DayContext) -> None:
        lp.add_objective("y_fcr", self.block_prices * self._p_vl(ctx))

    def settle(self, schedule: Schedule, realised_prices: np.ndarray) -> np.ndarray:
        raise NotImplementedError("FCR revenue is per block: use fcr_revenue(y, realised block prices, p_vl)")


def fcr_revenue(y, block_prices, p_vl_mw: float) -> float:
    """Capacity payment of an offer y (0/1 per block) at settlement prices (EUR/MW per block)."""
    return float(np.dot(np.asarray(y, float), np.asarray(block_prices, float))) * p_vl_mw


def check_fcr_schedule(schedule: Schedule, y, block_of_step, battery, p_vl_mw: float,
                       band_h: float = BAND_H_V106, tol: float = 1e-6) -> int:
    """Violations of the FCR occupancy rules by a fixed schedule (DA power or stored energy outside the band in an
    FCR block)."""
    y = np.asarray(y, int)
    on = y[np.asarray(block_of_step, int)] == 1
    band = p_vl_mw * band_h
    v = int(np.sum(on & ((schedule.p_ch > tol) | (schedule.p_dis > tol))))
    e = schedule.e
    for t in np.flatnonzero(on):
        v += int(min(e[t], e[t + 1]) < band - tol or max(e[t], e[t + 1]) > battery.e_max_mwh - band + tol)
    return v
