"""Quarter-hour shape on top of an hourly forecaster (native 15-min day-ahead products since 2025-10-01).

The hourly forecasters predict one price per hour; until now a 15-min day got the hourly forecast repeated four times
("ffill"), so the MILP saw no price difference inside an hour. Since the 15-min auction the four quarter-hours of an
hour differ systematically: in hours in which the price rises (morning ramp, evening ramp) the quarter-hours rise
too, and vice versa (a saw-tooth around the hourly mean). This wrapper adds a predicted intra-hour deviation:

    f_qh[h, j] = f_h[h] + d[h, j],   j = 0..3,   sum_j d[h, j] = 0   (the hourly mean is unchanged)

Methods for d (`method`), all estimated at gate closure from native 15-min days that are published by then
(days <= the last day in the information set, and >= the first native day):
- `ffill`      d = 0 (the previous behaviour)
- `lag1`       deviation profile of the latest published native day, matched by local wall-clock minute
- `mean<N>`    mean deviation profile of the latest N published native days (e.g. `mean14`)
- `ramp`       least squares per position j: d[h, j] = a_j + b_j * (f_h[h] - f_h[h-1]) + c_j * (f_h[h+1] - f_h[h]),
               fitted on the realised hourly means and quarter-hour deviations of the latest `window` native days
               and applied to the slopes of the hourly forecast
- `ramp+mean<N>` ramp plus the mean residual profile of the latest N native days
Fewer than `min_days` native days published: d = 0.

Deviations are defined against the hourly mean of the native quarter-hours, the same quantity as the published hourly
price after 2025-10-01 (checked by `python -m bess download`).
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np

from bess.core import calendar as cal
from bess.forecasting.base import Forecaster, check_information
from bess.input.prices import MarketData

QH_PER_HOUR = 4


def hour_shape(p_qh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hourly means (n_hours,) and intra-hour deviations (n_hours, 4) of one day's quarter-hour prices.
    UTC hours align with quarter-hours, also on DST days (92 / 100 quarter-hours)."""
    m = p_qh.reshape(-1, QH_PER_HOUR)
    mean = m.mean(axis=1)
    return mean, m - mean[:, None]


def slopes(hourly: np.ndarray) -> np.ndarray:
    """(n, 2): backward and forward hourly differences; one-sided at the day's edges."""
    back = np.diff(hourly, prepend=np.nan)
    fwd = np.diff(hourly, append=np.nan)
    back[0], fwd[-1] = fwd[0], back[-1]
    if len(hourly) == 1:
        back[:], fwd[:] = 0.0, 0.0
    return np.column_stack([back, fwd])


def ramp_design(hourly: np.ndarray) -> np.ndarray:
    """(n, 3): intercept, backward slope, forward slope."""
    return np.column_stack([np.ones(len(hourly)), slopes(hourly)])


def map_by_minute(src_vals: np.ndarray, src_day: dt.date, target_day: dt.date) -> np.ndarray:
    """Quarter-hour values of `src_day` on the grid of `target_day`, matched by local wall-clock minute
    (first occurrence on an autumn DST source day; a minute missing on a spring DST source day takes the previous one)."""
    s_min = cal.day_local_minutes(src_day, 0.25)
    t_min = cal.day_local_minutes(target_day, 0.25)
    uniq, first = np.unique(s_min, return_index=True)
    pos = np.clip(np.searchsorted(uniq, t_min, side="right") - 1, 0, len(uniq) - 1)
    return src_vals[first][pos]


def _center(d: np.ndarray) -> np.ndarray:
    m = d.reshape(-1, QH_PER_HOUR)
    return (m - m.mean(axis=1, keepdims=True)).ravel()


class QHShapeForecaster(Forecaster):
    """Wraps an hourly forecaster (`predict(day, info, "hour", horizon)`) and adds a predicted quarter-hour shape."""

    def __init__(self, base: Forecaster, method: str = "ramp", qh_start=dt.date(2025, 10, 1), window: int = 56,
                 min_days: int = 7):
        if not re.fullmatch(r"ffill|lag1|mean\d+|ramp|ramp\+mean\d+", method):
            raise ValueError(f"unknown quarter-hour shape method {method!r}")
        self.base, self.method, self.window, self.min_days = base, method, window, min_days
        self.qh_start = cal.to_date(qh_start)
        self.name = f"{getattr(base, 'name', 'base')}+qh_{method}"
        self._last_fit = None            # (last native day, coefficients) cache: refitted when new days are published

    # ---- information: native days published by the decision time
    def _native_days(self, info: MarketData) -> list[dt.date]:
        if info.quarterhour.empty:
            return []
        last = cal.local_date(info.quarterhour.last_ts)
        days = cal.daterange(max(self.qh_start, last - dt.timedelta(days=self.window + 7)), last)
        return [d for d in days if info.quarterhour.is_complete(d)][-self.window:]

    def _fit_ramp(self, info: MarketData, days: list[dt.date]) -> np.ndarray:
        key = (days[-1], len(days))
        if self._last_fit is not None and self._last_fit[0] == key:
            return self._last_fit[1]
        X, Y = [], []
        for d in days:
            mean, dev = hour_shape(info.quarterhour.day_prices(d))
            X.append(ramp_design(mean))
            Y.append(dev)
        X, Y = np.vstack(X), np.vstack(Y)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)          # (3, 4): one column per position
        self._last_fit = (key, coef)
        return coef

    def _mean_profile(self, info: MarketData, days: list[dt.date], target: dt.date, coef=None) -> np.ndarray:
        prof = []
        for d in days:
            mean, dev = hour_shape(info.quarterhour.day_prices(d))
            if coef is not None:
                dev = dev - ramp_design(mean) @ coef
            prof.append(map_by_minute(dev.ravel(), d, target))
        return np.mean(prof, axis=0)

    def deviation(self, day, info: MarketData, f_hour: np.ndarray) -> np.ndarray:
        """Predicted intra-hour deviations of `day` (quarter-hour grid, zero mean in every hour)."""
        n = len(f_hour) * QH_PER_HOUR
        days = self._native_days(info)
        if self.method == "ffill" or len(days) < self.min_days:
            return np.zeros(n)
        if self.method == "lag1":
            return _center(map_by_minute(hour_shape(info.quarterhour.day_prices(days[-1]))[1].ravel(), days[-1], day))
        m = re.fullmatch(r"(ramp)?\+?(?:mean(\d+))?", self.method)
        use_ramp, n_mean = bool(m.group(1)), int(m.group(2)) if m.group(2) else 0
        d = np.zeros(n)
        coef = None
        if use_ramp:
            coef = self._fit_ramp(info, days)
            d += (ramp_design(f_hour) @ coef).ravel()
        if n_mean:
            d += self._mean_profile(info, days[-n_mean:], day, coef)
        return _center(d)

    def predict(self, day, info: MarketData, resolution: str, horizon: int | None = None) -> np.ndarray:
        check_information(day, info)
        day = cal.to_date(day)
        f_hour = (self.base.predict(day, info, "hour") if horizon is None
                  else self.base.predict(day, info, "hour", horizon))
        if resolution == "hour":
            return f_hour
        return np.repeat(f_hour, QH_PER_HOUR) + self.deviation(day, info, f_hour)
