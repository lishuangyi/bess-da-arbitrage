"""Shared contracts between the modules: the day problem (DayContext) and a physical schedule (Schedule)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bess.core.config import Battery

@dataclass
class DayContext:
    """Everything a market needs to formulate one scheduling problem."""

    n: int                 # number of steps in the horizon
    dt_h: float            # step length in hours
    prices: np.ndarray     # price signal used for *decisions* (forecast, or actual for the oracle)
    battery: Battery


@dataclass
class Schedule:
    """Physical battery schedule. Powers in MW (>= 0), energy in MWh (n+1 points)."""

    p_ch: np.ndarray
    p_dis: np.ndarray
    e: np.ndarray
    dt_h: float

    @property
    def n(self) -> int:
        return len(self.p_ch)

    @property
    def p_net(self) -> np.ndarray:
        """Net injection to the grid (discharge positive)."""
        return self.p_dis - self.p_ch
