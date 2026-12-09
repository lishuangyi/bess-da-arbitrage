"""No future information: decisions for delivery day D only use data published by D-1 12:00."""
import datetime as dt

import numpy as np
import pytest

from bess.core import calendar as cal
from bess.core.markets.day_ahead import DayAheadMarket
from bess.forecasting.base import check_information
from bess.forecasting.naive import SeasonalNaive
from bess.input.prices import MarketData, PriceSeries
from bess.milp.model import solve_schedule

DAYS = [dt.date(2025, 3, 30), dt.date(2025, 7, 1), dt.date(2025, 10, 26), dt.date(2026, 1, 5)]


def perturbed_from(data: MarketData, day, value=1e4) -> MarketData:
    """Copy of `data` with every price at or after delivery day `day` replaced."""
    out = []
    cut = cal.to_ms(cal.day_start_utc(day))
    for s in (data.hour, data.quarterhour):
        p = s.price.copy()
        p[s.timestamps_ms() >= cut] = value
        out.append(PriceSeries(s.t0_ms, p, s.dt_h))
    return MarketData(*out)


@pytest.mark.parametrize("day", DAYS)
def test_information_set_at_gate_closure(mdata, day):
    info = mdata.known_at(cal.gate_closure_utc(day))
    for s in (info.hour, info.quarterhour):
        if s.empty:
            continue
        assert s.last_ts < cal.day_start_utc(day)
    # D-1 is fully known (published on D-2)
    assert info.hour.is_complete(day - dt.timedelta(days=1))
    # D becomes known only once published (13:00 on D-1), i.e. after gate closure
    later = mdata.known_at(cal.publication_utc(day))
    assert later.hour.is_complete(day)
    just_before = mdata.known_at(cal.publication_utc(day) - dt.timedelta(minutes=1))
    assert not just_before.hour.is_complete(day)
    assert cal.gate_closure_utc(day) < cal.publication_utc(day)


def test_check_information_raises(mdata):
    day = dt.date(2025, 7, 1)
    with pytest.raises(RuntimeError):
        check_information(day, mdata)
    check_information(day, mdata.known_at(cal.gate_closure_utc(day)))


@pytest.mark.parametrize("day", DAYS)
def test_naive_forecast_invariant_to_future(mdata, day):
    res = "quarterhour" if day >= dt.date(2025, 10, 1) else "hour"
    f = SeasonalNaive()
    a = f.predict(day, mdata.known_at(cal.gate_closure_utc(day)), res)
    pert = perturbed_from(mdata, day)
    b = f.predict(day, pert.known_at(cal.gate_closure_utc(day)), res)
    assert np.array_equal(a, b)
    assert len(a) == cal.expected_steps(day, cal.RESOLUTION_HOURS[res])
    assert np.all(a < 1e4)


def test_forecast_schedule_invariant_to_realised_prices(mdata, battery):
    """The schedule of D comes from the gate-closure forecast: changing the realised prices of D and later
    changes its settlement, never the schedule."""
    day = dt.date(2026, 1, 10)
    t = cal.gate_closure_utc(day)
    out = []
    for data in (mdata, perturbed_from(mdata, day, value=500.0)):
        f = SeasonalNaive().predict(day, data.known_at(t), "quarterhour")
        r = solve_schedule(f, 0.25, battery, [DayAheadMarket()], e_init=battery.e_init)
        out.append((r.schedule, DayAheadMarket().settle(r.schedule, data.quarterhour.day_prices(day))))
    (s1, v1), (s2, v2) = out
    assert np.array_equal(s1.p_ch, s2.p_ch) and np.array_equal(s1.p_dis, s2.p_dis)
    assert not np.allclose(v1, v2)



# ---------------------------------------------------------------- XGB forecaster

@pytest.fixture(scope="module")
def small_xgb(mdata):
    from bess.forecasting import xgb as xgbmod
    from bess.forecasting.xgb import XGBForecaster

    old = dict(xgbmod.XGB_PARAMS)
    xgbmod.XGB_PARAMS.update(n_estimators=30, early_stopping_rounds=5)
    try:
        train = cal.daterange("2025-03-01", "2025-07-31")
        val = cal.daterange("2025-08-01", "2025-09-15")
        yield XGBForecaster(horizons=(1, 2)).fit(mdata, train, val)
    finally:
        xgbmod.XGB_PARAMS.clear()
        xgbmod.XGB_PARAMS.update(old)


@pytest.mark.parametrize("day", [dt.date(2025, 9, 20), dt.date(2025, 10, 26), dt.date(2026, 1, 10)])
def test_xgb_forecast_invariant_to_future(mdata, small_xgb, day):
    res = "quarterhour" if day >= dt.date(2025, 10, 1) else "hour"
    t = cal.gate_closure_utc(day)
    a = small_xgb.predict(day, mdata.known_at(t), res)
    b = small_xgb.predict(day, perturbed_from(mdata, day).known_at(t), res)
    assert np.array_equal(a, b) and len(a) == cal.expected_steps(day, cal.RESOLUTION_HOURS[res])
    # horizon 2 (the day after D) with the same information set
    nxt = day + dt.timedelta(days=1)
    a2 = small_xgb.predict(nxt, mdata.known_at(t), res)
    b2 = small_xgb.predict(nxt, perturbed_from(mdata, day).known_at(t), res)
    assert np.array_equal(a2, b2)


def test_xgb_training_does_not_use_days_after_train_end(mdata):
    """Changing prices after the training window must not change the fitted model's
    training data (validation is used for early stopping only)."""
    from bess.forecasting.xgb import dataset

    train = cal.daterange("2025-03-01", "2025-04-30")
    cut = cal.day_end_utc(max(train))
    X1, y1 = dataset(mdata.hour.truncated_before(cut), train, 1)
    X2, y2 = dataset(perturbed_from(mdata, dt.date(2025, 5, 1)).hour.truncated_before(cut), train, 1)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


def test_days_with_missing_gate_closure_inputs_are_excluded(mdata):
    """A day whose D-1 prices are missing is excluded for all methods (no interpolation)."""
    from bess.input.periods import period_days

    gap = dt.date(2026, 1, 9)
    out = []
    for s in (mdata.hour, mdata.quarterhour):
        p, ts = s.price.copy(), s.timestamps_ms()
        p[(ts >= cal.to_ms(cal.day_start_utc(gap))) & (ts < cal.to_ms(cal.day_end_utc(gap)))] = np.nan
        out.append(PriceSeries(s.t0_ms, p, s.dt_h))
    data = MarketData(*out)
    cfg = {"splits": {"test": {"start": "2026-01-05", "end": "2026-01-19", "resolution": "quarterhour"}}}
    days, _, info = period_days(cfg, data, "test")
    excluded = {gap, gap + dt.timedelta(days=1), gap + dt.timedelta(days=2), gap + dt.timedelta(days=7)}
    assert set(info["excluded_days"]) == {str(d) for d in excluded}
    assert info["n_incomplete_excluded"] == 1 and info["n_missing_inputs_excluded"] == 3
    assert not set(days) & excluded


def test_multi_segment_split(mdata):
    """A training split made of an hourly and a 15-min segment; single-segment access is refused."""
    from bess.input.periods import all_split_days, period_days, split_segments

    cfg = {"splits": {"train": [{"start": "2025-08-01", "end": "2025-09-30", "resolution": "hour"},
                                {"start": "2025-10-01", "end": "2025-11-30", "resolution": "quarterhour"}],
                      "validation": {"start": "2025-12-01", "end": "2025-12-31", "resolution": "quarterhour"}}}
    segs = split_segments(cfg, mdata, "train")
    assert [r for _, r, _ in segs] == ["hour", "quarterhour"]
    assert [len(d) for d, _, _ in segs] == [61, 61]
    days = all_split_days(cfg, mdata, "train")
    assert days == sorted(days) and len(days) == 122 and max(days) < dt.date(2025, 12, 1)
    with pytest.raises(ValueError):
        period_days(cfg, mdata, "train")
    v, res, _ = period_days(cfg, mdata, "validation")
    assert res == "quarterhour" and len(v) == 31


# ---------------------------------------------------------------- forward-fold forecaster (the models' forecaster)

def test_forward_fold_forecasts_use_only_earlier_years(mdata):
    """A day of year y is forecast by a model fitted on earlier years only; lags stay <= T-1.
    Perturbing prices from day X on must leave every forecast for days <= X unchanged, and the
    first year (no earlier history) gets no forecasts."""
    from bess.forecasting import xgb as xgbmod

    old = dict(xgbmod.XGB_PARAMS)
    xgbmod.XGB_PARAMS.update(n_estimators=30, early_stopping_rounds=5)
    try:
        days = cal.daterange("2025-06-01", "2026-01-18")
        cut = dt.date(2026, 1, 9)
        a = xgbmod.forward_fold_forecasts(mdata, days, k=1)
        b = xgbmod.forward_fold_forecasts(perturbed_from(mdata, cut), days, k=1)
    finally:
        xgbmod.XGB_PARAMS.clear()
        xgbmod.XGB_PARAMS.update(old)
    assert all(d.year == 2026 for d in a)                 # 2025 has no earlier history in the data
    assert sorted(a) == [d for d in days if d.year == 2026]
    for d in a:
        if d <= cut:
            assert np.array_equal(a[d], b[d]), d
    assert any(not np.array_equal(a[d], b[d]) for d in a if d > cut)
