"""Capacity and energy bids use only information published before their gates (FCR D-1 08:00, aFRR D-1 09:00,
aFRR energy T-25 min)."""
import datetime as dt

import numpy as np
import polars as pl

from bess.input.fcr import FCRPrices
from bess.delivery.activation import Activation
from bess.planning import lag_prices

D = dt.date(2025, 3, 10)


def _fcr_table(days):
    rows = [{"day": d, "tender": 1, "block": b, "price_eur_mw": float(100 * (d - D).days + b)}
            for d in days for b in range(6)]
    return pl.DataFrame(rows)


def test_fcr_known_for_excludes_delivery_day_and_later():
    days = [D + dt.timedelta(days=k) for k in range(-8, 3)]
    f = FCRPrices(_fcr_table(days))
    known = f.known_for(D, 7)
    assert max(known) == D - dt.timedelta(days=1)
    assert all(d < D for d in known)
    assert len(known) == 7


def test_afrr_lag_prices_strictly_before_day():
    table = {D + dt.timedelta(days=k): np.full(6, float(k)) for k in range(-3, 3)}
    v = lag_prices(table, D)
    assert np.all(v == -1.0)                                  # D-1, never D or later
    table.pop(D - dt.timedelta(days=1))
    assert np.all(lag_prices(table, D) == -2.0)


def test_energy_bid_depends_only_on_da_price_and_tier():
    a = Activation.__new__(Activation)
    a.m, a.path, a.eta, a.no_data_q = 50.0, "mid", 0.9025, 0
    # the bid is a function of the (published D-1 13:00) DA price only: no activation or merit-order input
    assert a.bid_price(80.0, "POS") == a.bid_price(80.0, "POS")
    assert a.bid_price(80.0, "POS") != a.bid_price(81.0, "POS")
    import inspect
    assert list(inspect.signature(Activation.bid_price).parameters) == ["self", "p_da", "direction"]
