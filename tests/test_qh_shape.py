"""Quarter-hour shape wrapper: hourly mean preserved, gate-closure information only, DST grids."""
import datetime as dt

import numpy as np
import pytest

from bess.core import calendar as cal
from bess.forecasting.naive import SeasonalNaive
from bess.forecasting.qh_shape import QHShapeForecaster, hour_shape, map_by_minute
from bess.input.prices import MarketData, PriceSeries

from test_no_lookahead import perturbed_from

METHODS = ["ffill", "lag1", "mean14", "ramp", "ramp+mean14"]
QH0 = dt.date(2025, 10, 1)
DAYS = [dt.date(2025, 10, 26), dt.date(2025, 11, 20), dt.date(2026, 1, 15)]   # incl. autumn DST (100 quarter-hours)


def info_at(mdata, day):
    return mdata.known_at(cal.gate_closure_utc(day))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("day", DAYS)
def test_hourly_mean_preserved_and_grid(mdata, method, day):
    fc = QHShapeForecaster(SeasonalNaive(), method, QH0)
    info = info_at(mdata, day)
    f = fc.predict(day, info, "quarterhour")
    h = SeasonalNaive().predict(day, info, "hour")
    assert len(f) == cal.expected_steps(day, 0.25) == 4 * len(h)
    np.testing.assert_allclose(hour_shape(f)[0], h, atol=1e-9)
    if method == "ffill":
        np.testing.assert_array_equal(f, np.repeat(h, 4))
    np.testing.assert_array_equal(fc.predict(day, info, "hour"), h)


@pytest.mark.parametrize("method", METHODS)
def test_invariant_to_future_prices(mdata, method):
    day = dt.date(2025, 12, 3)
    a = QHShapeForecaster(SeasonalNaive(), method, QH0).predict(day, info_at(mdata, day), "quarterhour")
    pert = perturbed_from(mdata, day)
    b = QHShapeForecaster(SeasonalNaive(), method, QH0).predict(day, info_at(pert, day), "quarterhour")
    np.testing.assert_array_equal(a, b)


def test_too_few_native_days_gives_ffill(mdata):
    day = QH0 + dt.timedelta(days=3)          # only 2 native days published at gate closure
    fc = QHShapeForecaster(SeasonalNaive(), "ramp", QH0, min_days=7)
    info = info_at(mdata, day)
    np.testing.assert_array_equal(fc.predict(day, info, "quarterhour"),
                                  np.repeat(SeasonalNaive().predict(day, info, "hour"), 4))


SAW = np.array([-1.5, -0.5, 0.5, 1.5]) / 3.0      # quarter-hour pattern per EUR/MWh of hourly slope


def sawtooth_market(start="2025-08-01", end="2026-01-20", gain=0.8, seed=1) -> MarketData:
    """Hourly random walk; quarter-hours = hourly level + gain * centred slope * SAW + small noise."""
    rng = np.random.default_rng(seed)
    s_ms, e_ms = cal.to_ms(cal.day_start_utc(start)), cal.to_ms(cal.day_end_utc(end))
    n_h = (e_ms - s_ms) // cal.MS_PER_HOUR
    lvl = 80 + np.cumsum(rng.normal(0, 15, n_h))
    slope = np.gradient(lvl)
    qp = (lvl[:, None] + gain * slope[:, None] * SAW[None, :] + rng.normal(0, 0.5, (n_h, 4))).ravel()
    hour = PriceSeries(s_ms, qp.reshape(-1, 4).mean(axis=1), 1.0)
    return MarketData(hour, PriceSeries(s_ms, qp, 0.25).starting_at(cal.day_start_utc(QH0)))


def test_ramp_learns_sawtooth():
    data = sawtooth_market()
    day = dt.date(2025, 12, 10)
    info = info_at(data, day)
    fc = QHShapeForecaster(SeasonalNaive(), "ramp", QH0)
    rising = np.linspace(0.0, 100.0, 24)          # steadily rising hourly forecast
    d = fc.deviation(day, info, rising).reshape(-1, 4)
    assert np.all(np.diff(d[1:-1], axis=1) > 0)
    # with the true hourly levels the ramp reproduces the intra-hour shape far better than ffill
    y = data.quarterhour.day_prices(day)
    mean, dev = hour_shape(y)
    pred = fc.deviation(day, info, mean).reshape(-1, 4)
    assert np.abs(pred - dev)[1:-1].mean() < 0.25 * np.abs(dev)[1:-1].mean()


def test_map_by_minute_dst():
    autumn, normal = dt.date(2025, 10, 26), dt.date(2025, 10, 25)
    v = np.arange(cal.expected_steps(normal, 0.25), dtype=float)
    out = map_by_minute(v, normal, autumn)
    assert len(out) == 100
    w = np.arange(100, dtype=float)
    back = map_by_minute(w, autumn, normal)
    assert len(back) == 96 and np.all(np.diff(back) > 0)


def test_gate_forecaster_follows_profile_shape():
    from bess.forecasting.qh_shape import QHShapeForecaster
    from bess.forecasting.train import gate_forecaster

    base = object()
    assert gate_forecaster({"forecast_shape": "ffill"}, base, dt.date(2025, 10, 1)) is base
    assert gate_forecaster({}, base, dt.date(2025, 10, 1)) is base                    # old profiles: unshaped
    fc = gate_forecaster({"forecast_shape": "ramp"}, base, dt.date(2025, 10, 1))
    assert isinstance(fc, QHShapeForecaster) and fc.base is base and fc.method == "ramp"
