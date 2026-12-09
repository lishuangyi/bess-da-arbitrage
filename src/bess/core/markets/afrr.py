"""aFRR capacity (secondary reserve) per direction and 4-hour block, next to day-ahead trading and FCR.

Variables: c_pos[b], c_neg[b] >= 0 (MW of positive / negative aFRR capacity in block b), bounds per block (fixed
values after the auction: lb = ub = accepted MW). In every step t of block b:
    p_dis[t] + c_pos[b] + P x y_fcr[b] <= P,     p_ch[t] + c_neg[b] + P x y_fcr[b] <= P
    e_min + c_pos[b] x h_e / eta_dis [+ y_fcr[b] x lo_gap] <= e[t], e[t+1] <= e_upper - c_neg[b] x h_e x eta_ch
                                                                              [- y_fcr[b] x hi_gap]
(grid-side MW x hours, converted to stored energy with the battery's efficiencies). y_fcr only if an FCR market is
in the same MILP: with whole FCR blocks a block is either FCR or DA + aFRR; with an FCR share the FCR band gaps
(lo_gap, hi_gap) add to the aFRR reservation. h_e = 1 h of full activation the stored energy must cover per direction
(PQ-Bedingungen 60 minutes for marketable FRR capacity, already in v1.04 / v1.05 section 2.7; the working range on
top of it that v1.06 requires is not modelled).
Revenue (pay-as-bid capacity): sum_b 4 h x (bid_pos[b] c_pos[b] + bid_neg[b] c_neg[b]). Activation energy is not
modelled here; the delivery replay (bess.delivery) simulates it.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from bess.core import calendar as cal
from bess.core.markets.base import DayContext, Market

N_BLOCKS = 6
BLOCK_HOURS = 4.0
H_ENERGY = 1.0


class AFRRMarket(Market):
    name = "afrr"

    def __init__(self, block_of_step, bid_pos, bid_neg, fixed_pos=None, fixed_neg=None):
        self.block_of_step = np.asarray(block_of_step, int)
        self.bid_pos, self.bid_neg = np.asarray(bid_pos, float), np.asarray(bid_neg, float)
        self.h_e = H_ENERGY
        self.fixed_pos = None if fixed_pos is None else np.asarray(fixed_pos, float)
        self.fixed_neg = None if fixed_neg is None else np.asarray(fixed_neg, float)

    def gate_closure_utc(self, delivery_day) -> dt.datetime:
        return cal.gate_closure_utc(delivery_day, "09:00")

    def add_variables(self, lp, ctx: DayContext) -> None:
        P = ctx.battery.p_max_mw
        for name, fixed in (("c_pos", self.fixed_pos), ("c_neg", self.fixed_neg)):
            if fixed is not None:
                lp.add_var(name, N_BLOCKS, fixed, fixed)
            else:
                lp.add_var(name, N_BLOCKS, 0.0, P)

    def add_occupancy_constraints(self, lp, ctx: DayContext) -> None:
        b, P = ctx.battery, ctx.battery.p_max_mw
        has_fcr = "y_fcr" in lp.blocks
        gaps = getattr(lp, "fcr_split_gaps", None) if has_fcr else None   # FCR share: reservations add up
        for t in range(ctx.n):
            k = int(self.block_of_step[t])
            cp, cn = lp.idx("c_pos", k), lp.idx("c_neg", k)
            fcr = [(lp.idx("y_fcr", k), P)] if has_fcr else []
            lp.add_row([(lp.idx("p_dis", t), 1.0), (cp, 1.0)] + fcr, -np.inf, P)
            lp.add_row([(lp.idx("p_ch", t), 1.0), (cn, 1.0)] + fcr, -np.inf, P)
            lo_f = [(lp.idx("y_fcr", k), -gaps[0])] if gaps and gaps[0] > 0 else []
            hi_f = [(lp.idx("y_fcr", k), gaps[1])] if gaps and gaps[1] > 0 else []
            for e in (t, t + 1):
                lp.add_row([(lp.idx("e", e), 1.0), (cp, -self.h_e / b.eta_dis)] + lo_f, b.e_min, np.inf)
                lp.add_row([(lp.idx("e", e), 1.0), (cn, self.h_e * b.eta_ch)] + hi_f, -np.inf, b.e_upper)

    def add_revenue(self, lp, ctx: DayContext) -> None:
        lp.add_objective("c_pos", self.bid_pos * BLOCK_HOURS)
        lp.add_objective("c_neg", self.bid_neg * BLOCK_HOURS)

    def settle(self, schedule, realised_prices):
        raise NotImplementedError("aFRR capacity is settled from the accepted MW (bess.planning)")
