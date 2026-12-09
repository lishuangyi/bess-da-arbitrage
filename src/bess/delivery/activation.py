"""aFRR energy activation of the accepted capacity per quarter hour, for one energy-bid rule and activation path.

Energy bid of the unit (price it receives per MWh; negative: the provider pays), both directions:
  m<x>              fixed markup on the DA price p of the quarter (known since D-1 13:00, before the energy gate at
                    T-25 min): positive p / (eta_ch eta_dis) + x, negative -p eta_ch eta_dis + x.
  sv<add>_<delta>[_w<q>]
                    recovery-window bid, set per quarter k when the recovery order for k is placed (30 min ahead, see
                    bess.delivery.replay): reference price p_rec = mean published DA price of quarters k..k+q-1
                    (default q = 8, truncated at midnight); value of stored energy lam = p_rec, or (p_rec + 50) / eta_c
                    when the projected stored energy is more than delta MWh below the plan, (p_rec - 50) eta_d when
                    more than delta above it; break-even receipt after the 10 % pool fee plus the markup add:
                    positive lam / (0.9 eta_d) + add, negative -lam eta_c / 0.9 + add. The first quarters of a day
                    (decided before the day's first order) use the fixed markup m75.
Merit order: the anonymous German aFRR energy bids of the quarter (bess afrr-energy bids), ranked by the price the
provider receives; the unit's bid is inserted with x0 = MW offered at a lower price (x0_tie = including bids at the
same price). German activated aFRR A per quarter and direction (bess afrr-energy activated; quarter-hour mean MW).
Activation paths (unit's activated MW in the quarter, at most its accepted MW c):
  low:     clip(0.8 A - x0_tie, 0, c)                        paid at the unit's bid
  mid:     clip(A - (x0 + x0_tie) / 2, 0, c)                 paid at max(bid, p*(A))
  high:    E[clip(X - x0, 0, c)], X ~ U[0, 2A]               paid at max(bid, p*(A))
  stress:  c whenever p*(A) >= bid                           paid at the bid
  mid_bid: the mid volume paid at the bid (primary: no local clearing-price uplift)
p*(A) is the price of the German bid at cumulative position A (approximates the PICASSO cross-border marginal price).
Quarters without bid or activation data: no activation (counted).
Recovery price suffix of the path: "_rid" recovery traded at the intraday index ID-AEP, "_rrb" settled at the
imbalance price reBAP (short / long); no suffix: the DA price of the delivery quarter. DA price where missing.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

BASE_MARKUP = 75.0                       # fixed markup of the first quarters of a day under the recovery-window bid
PATHS = ("low", "mid", "high", "stress", "mid_bid")


def parse_path(path: str) -> tuple[str, str | None]:
    """(activation path, recovery price: None = DA, "id" = ID-AEP, "rb" = reBAP)."""
    for suf, kind in (("_rid", "id"), ("_rrb", "rb")):
        if path.endswith(suf):
            return path.removesuffix(suf), kind
    return path, None


class Activation:
    """Activated aFRR of the unit per quarter for one energy-bid rule (tier) and activation path."""

    def __init__(self, tier: str, path: str, eta: float, series: str = "qa"):
        from bess.input.afrr_energy import activated_table
        self.sv, self.sv_w = None, 8
        if tier.startswith("sv"):                           # recovery-window bid: sv<add>_<delta>[_w<quarters>]
            parts = tier[2:].split("_")
            self.sv = (float(parts[0]), float(parts[1]))
            self.sv_w = int(parts[2][1:]) if len(parts) > 2 else 8
            self.m = BASE_MARKUP
        elif tier.startswith("m"):
            self.m = float(tier[1:])
        else:
            raise ValueError(f"unknown energy bid {tier!r} (m<markup> or sv<add>_<delta>[_w<q>])")
        self.path, self.rec = parse_path(path)
        if self.path not in PATHS:
            raise ValueError(f"unknown activation path {path!r}")
        self.eta = eta
        act = activated_table(series)               # "operational": the version published at a gate
        self.act = dict(zip(act["ts_utc"].dt.epoch("s").to_list(), zip(act["pos_mw"].to_list(), act["neg_mw"].to_list())))
        self.no_data_q = 0
        self.day_mo = {}

    def bids_of(self, day: dt.date) -> dict | None:
        """Merit order per (direction, quarter) of the day (kept for the last two days: read-only arrays)."""
        cache = self.__dict__.setdefault("_bids_cache", {})
        if day not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[day] = self._bids_of(day)
        return cache[day]

    def _bids_of(self, day: dt.date) -> dict | None:
        from bess.input.afrr_energy import load_bids
        b = load_bids(day)
        if b is None:
            return None
        out = {}
        for (di, q), g in b.group_by(["direction", "q"]):
            g = g.sort("price_rx")
            out[(di, int(q))] = (g["price_rx"].to_numpy(), np.cumsum(g["mw"].to_numpy()), g["ts_utc"][0])
        return out

    def bid_price(self, p_da: float, direction: str) -> float:
        """Fixed-markup energy bid for a quarter with DA price p_da."""
        return p_da / self.eta + self.m if direction == "POS" else -p_da * self.eta + self.m

    def one(self, price, cum, A: float, b: float, c: float) -> tuple[float, float]:
        """(activated MW, price received) for bid b and accepted MW c in one quarter and direction."""
        if c <= 0 or A <= 0:
            return 0.0, 0.0
        i0, i1 = np.searchsorted(price, b, "left"), np.searchsorted(price, b, "right")
        x0 = float(cum[i0 - 1]) if i0 > 0 else 0.0
        x0t = float(cum[i1 - 1]) if i1 > 0 else 0.0
        j = min(int(np.searchsorted(cum, A, "left")), len(price) - 1)
        p_star = float(price[j])
        if self.path == "low":
            return float(np.clip(0.8 * A - x0t, 0.0, c)), b
        if self.path in ("mid", "mid_bid"):
            mw = float(np.clip(A - 0.5 * (x0 + x0t), 0.0, c))
            return mw, (max(b, p_star) if self.path == "mid" else b)
        if self.path == "high":
            U = 2.0 * A

            def g_(u):                                  # integral of clip(x - x0, 0, c) dx from 0 to u
                if u <= x0:
                    return 0.0
                if u <= x0 + c:
                    return 0.5 * (u - x0) ** 2
                return 0.5 * c * c + c * (u - x0 - c)
            return g_(U) / U, max(b, p_star)
        return (c if p_star >= b else 0.0), b       # stress

    def __call__(self, day: dt.date, g: pl.DataFrame, price: np.ndarray):
        """Activated MW and prices per quarter at the fixed markup: (act_pos, act_neg, price_pos, price_neg). Under
        the recovery-window bid these are the first quarters' values; the replay overwrites the later quarters with
        sv_bid, using the day's merit orders kept in day_mo."""
        out = self._call(day, g, price)
        if self.sv is not None:
            bids = self.bids_of(day)
            self.day_mo = {}
            if bids is not None:
                for (di, q), (pr_, cum_, ts_) in bids.items():
                    a_ = self.act.get(int(ts_.timestamp()))
                    k_ = 0 if di == "POS" else 1
                    if a_ is not None and a_[k_] is not None:
                        self.day_mo[(di, int(q))] = (pr_, cum_, float(a_[k_]))
        return out

    def rec_prices(self, day: dt.date, n: int, price: np.ndarray):
        """Recovery trade prices of the day's quarters (buy, sell): DA price (default), the intraday index ID-AEP
        ("id"), or the imbalance price reBAP for a short / long position ("rb"); DA price where missing."""
        if self.rec is None:
            return price, price
        if not hasattr(self, "_rec_tab"):
            from bess.input.intraday import OUT as ID_OUT
            if self.rec == "id":
                t = pl.read_parquet(ID_OUT / "id_aep.parquet")
                k = t["ts_utc"].dt.epoch("s").to_list()
                self._rec_tab = (dict(zip(k, t["id_aep"].to_list())), dict(zip(k, t["id_aep"].to_list())))
            else:
                t = pl.read_parquet(ID_OUT / "rebap.parquet")
                k = t["ts_utc"].dt.epoch("s").to_list()
                self._rec_tab = (dict(zip(k, t["rebap_short"].to_list())), dict(zip(k, t["rebap_long"].to_list())))
        import zoneinfo
        t0 = int(dt.datetime.combine(day, dt.time(), zoneinfo.ZoneInfo("Europe/Berlin")).timestamp())
        out = []
        for tab in self._rec_tab:
            v = np.array([tab.get(t0 + 900 * i) for i in range(n)], dtype=float)
            out.append(np.where(np.isnan(v), price, v))
        return out[0], out[1]

    def sv_bid(self, q: int, gap: float, p_rec: float, c_pos: float, c_neg: float, eta_c: float, eta_d: float):
        """Recovery-window energy bids for quarter q: ((MW, price) positive, (MW, price) negative) at the unit's
        activation path (see the module docstring)."""
        add, dl = self.sv
        lam = (p_rec + 50.0) / eta_c if gap < -dl else ((p_rec - 50.0) * eta_d if gap > dl else p_rec)
        b_pos, b_neg = lam / (0.9 * eta_d) + add, -lam * eta_c / 0.9 + add
        out = []
        for di, c, b in (("POS", c_pos, b_pos), ("NEG", c_neg, b_neg)):
            mo = self.day_mo.get((di, q))
            out.append((0.0, 0.0) if (mo is None or c <= 0) else self.one(mo[0], mo[1], mo[2], b, c))
        return out

    def _call(self, day: dt.date, g: pl.DataFrame, price: np.ndarray):
        n = g.height
        out = [np.zeros(n) for _ in range(4)]
        cpos, cneg = g["afrr_pos_mw"].to_numpy(), g["afrr_neg_mw"].to_numpy()
        if not (cpos.any() or cneg.any()):
            return out
        bids = self.bids_of(day)
        for q in range(n):
            for k, (di, c) in enumerate((("POS", cpos[q]), ("NEG", cneg[q]))):
                if c <= 0:
                    continue
                mo = None if bids is None else bids.get((di, q))
                a_ = None if mo is None else self.act.get(int(mo[2].timestamp()))
                if mo is None or a_ is None or a_[k] is None:
                    self.no_data_q += 1
                    continue
                mw, pr = self.one(mo[0], mo[1], float(a_[k]), self.bid_price(float(price[q]), di), c)
                out[k][q], out[2 + k][q] = mw, pr
        return out
