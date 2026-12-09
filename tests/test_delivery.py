import numpy as np
import pytest

from bess.delivery.activation import Activation, parse_path


def act(path, m=50.0):
    a = Activation.__new__(Activation)            # no data files: only the per-quarter rule is tested
    a.m, a.path, a.eta, a.no_data_q, a.sv, a.sv_w, a.day_mo = m, path, 0.95 * 0.95, 0, None, 8, {}
    return a


# merit order: 100 MW at 10, 100 MW at 20, 100 MW at 30 EUR/MWh (cumulative 100, 200, 300)
PRICE = np.array([10.0, 20.0, 30.0])
CUM = np.array([100.0, 200.0, 300.0])


def test_bid_price_directions():
    a = act("mid", m=50.0)
    assert a.bid_price(90.25, "POS") == pytest.approx(90.25 / 0.9025 + 50.0)
    assert a.bid_price(100.0, "NEG") == pytest.approx(-90.25 + 50.0)


def test_mid_tie_and_price():
    a = act("mid")
    # bid at 20: x0 = 100 (below), x0_tie = 200 -> position 150; A = 180 -> 30 MW, capped at c = 1
    assert a.one(PRICE, CUM, 180.0, 20.0, 1.0) == (1.0, 20.0)       # p*(180): the bid reaching cum 180 is at 20
    assert a.one(PRICE, CUM, 250.0, 20.0, 1.0) == (1.0, 30.0)       # p*(250) = 30 > bid: paid the clearing price
    mw, pr = a.one(PRICE, CUM, 150.5, 20.0, 1.0)
    assert mw == pytest.approx(0.5) and pr == 20.0
    assert a.one(PRICE, CUM, 140.0, 20.0, 1.0) == (0.0, 20.0)


def test_low_uses_tie_and_bid_price():
    a = act("low")
    mw, pr = a.one(PRICE, CUM, 250.0, 20.0, 1.0)         # 0.8 x 250 = 200 = x0_tie -> nothing
    assert mw == 0.0 and pr == 20.0
    mw, pr = a.one(PRICE, CUM, 251.0, 20.0, 1.0)
    assert mw == pytest.approx(0.8) and pr == 20.0


def test_high_matches_monte_carlo():
    a = act("high")
    rng = np.random.default_rng(0)
    for A, b, c in ((120.0, 20.0, 1.0), (60.0, 15.0, 1.0), (101.0, 20.0, 0.5)):
        x0 = 100.0
        X = rng.uniform(0, 2 * A, 400_000)
        mc = np.clip(X - x0, 0, c).mean()
        mw, _ = a.one(PRICE, CUM, A, b, c)
        assert mw == pytest.approx(mc, abs=3e-3)


def test_stress_all_or_nothing():
    a = act("stress")
    assert a.one(PRICE, CUM, 150.0, 20.0, 0.7) == (0.7, 20.0)      # p*(150) = 20 >= bid
    assert a.one(PRICE, CUM, 90.0, 20.0, 0.7) == (0.0, 20.0)       # p*(90) = 10 < bid


def test_mid_bid_same_volume_paid_at_bid():
    for A in (150.5, 180.0, 250.0):
        mw_mid, _ = act("mid").one(PRICE, CUM, A, 20.0, 1.0)
        mw, pr = act("mid_bid").one(PRICE, CUM, A, 20.0, 1.0)
        assert mw == mw_mid and pr == 20.0


def test_recovery_window_bid_break_even_and_feedback():
    a = act("mid_bid", m=75.0)
    a.sv, a.day_mo = (75.0, 0.2), {("POS", 0): (PRICE * 10, CUM, 1000.0), ("NEG", 0): (PRICE - 100, CUM, 1000.0)}
    a.one = lambda price, cum, A, b, c: (c, b)       # every bid called: returns the bid price
    (mp, pp), (mn, pn) = a.sv_bid(0, 0.0, 100.0, 1.0, 1.0, 0.95, 0.95)
    assert (mp, mn) == (1.0, 1.0)
    assert pp == pytest.approx(100.0 / (0.9 * 0.95) + 75.0)
    assert pn == pytest.approx(-100.0 * 0.95 / 0.9 + 75.0)
    (_, pp_lo), (_, pn_lo) = a.sv_bid(0, -0.5, 100.0, 1.0, 1.0, 0.95, 0.95)    # below plan: stored energy dearer
    assert pp_lo > pp and pn_lo < pn
    assert a.sv_bid(1, 0.0, 100.0, 1.0, 1.0, 0.95, 0.95) == [(0.0, 0.0), (0.0, 0.0)]   # no merit order: no call


def test_recovery_prices_default_and_fallback():
    import datetime as dt
    a = act("mid_bid")
    a.rec = None
    p = np.arange(96, dtype=float)
    b, s = a.rec_prices(dt.date(2025, 6, 1), 96, p)
    assert b is p and s is p
    a.rec, a._rec_tab = "id", ({}, {})                 # no intraday value: DA price
    b, s = a.rec_prices(dt.date(2025, 6, 1), 96, p)
    assert np.array_equal(b, p) and np.array_equal(s, p)
    t0 = int(dt.datetime(2025, 5, 31, 22, tzinfo=dt.timezone.utc).timestamp())   # 00:00 Berlin (CEST)
    a._rec_tab = ({t0: 500.0}, {t0 + 900: -5.0})
    b, s = a.rec_prices(dt.date(2025, 6, 1), 96, p)
    assert b[0] == 500.0 and b[1] == 1.0 and s[1] == -5.0 and s[0] == 0.0


def test_tiers_and_paths_parse():
    assert parse_path("mid_bid_rid") == ("mid_bid", "id") and parse_path("mid_bid") == ("mid_bid", None)
    assert parse_path("low_rrb") == ("low", "rb")
    with pytest.raises(ValueError):
        Activation("x75", "mid_bid", 0.9)
