"""Paired evaluation on common delivery days: moving-block bootstrap intervals and a simultaneous (max-t) check.

Daily net differences between two arms are autocorrelated over the week, so intervals come from a moving-block
bootstrap (7-day blocks). When several arms are compared with one control, the simultaneous check widens the
interval to the 95th percentile c of max_j |centred bootstrap mean_j| / se_j over all arms (one synchronized set of
7-day blocks keeps their dependence); adjusted lower bound = mean - c x se. Blocks run over consecutive scored days:
the few days without frequency data are skipped, not filled.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl

SEGMENTS = [("2023-24", dt.date(2023, 1, 1), dt.date(2024, 12, 31)), ("2025", dt.date(2025, 1, 1), dt.date(2025, 12, 31)),
            ("2026H1", dt.date(2026, 1, 1), dt.date(2026, 6, 30)), ("2026H2", dt.date(2026, 7, 1), dt.date(2026, 12, 31))]


def block_indices(n: int, block: int = 7, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """(n_boot, n) day indices of moving-block bootstrap resamples (contiguous blocks of `block` days)."""
    block = max(1, min(block, n))
    n_blocks = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]


def block_bootstrap_means(x: np.ndarray, block: int = 7, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap distribution of the mean of a daily series."""
    x = np.asarray(x, float)
    return x[block_indices(len(x), block, n_boot, seed)].mean(axis=1)


def ci(dist: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(dist, a)), float(np.quantile(dist, 1 - a))


def maxt(D: np.ndarray, names: list[str], draws: int = 5000, block: int = 7, seed: int = 0) -> pl.DataFrame:
    """Simultaneous check of the columns of D (days x comparisons, paired daily differences): one set of moving
    blocks (no wrap-around from the last to the first day) for all columns keeps their dependence."""
    mu = D.mean(axis=0)
    idx = block_indices(D.shape[0], block, draws, seed)
    boot = np.stack([D[idx, j].mean(axis=1) for j in range(D.shape[1])], axis=1)
    se = boot.std(axis=0, ddof=1)
    var = np.ptp(D, axis=0) > 0                    # a constant column (e.g. identical arms) has no uncertainty
    c = float(np.quantile(np.max(np.abs(boot - mu)[:, var] / se[var], axis=1), 0.95)) if var.any() else 0.0
    return pl.DataFrame({"arm": names, "mean": mu, "se": se, "lb_pointwise": np.quantile(boot, 0.025, axis=0),
                         "c_maxt": c, "lb_adjusted": np.where(var, mu - c * se, mu), "days": D.shape[0]}).sort(
        "mean", descending=True)


def paired(W: pl.DataFrame, a: str, b: str) -> list[dict]:
    """Mean daily difference a - b with a 95 % block-bootstrap interval, over all days and per segment."""
    rows = []
    for seg, lo_d, hi_d in [("all", dt.date(1900, 1, 1), dt.date(2100, 1, 1))] + SEGMENTS:
        w = W.filter(pl.col("day").is_between(lo_d, hi_d))
        if w.height == 0:
            continue
        x = (w[a] - w[b]).to_numpy()
        lo, hi = ci(block_bootstrap_means(x))
        rows.append({"arm": a, "control": b, "segment": seg, "days": w.height, "mean": float(x.mean()),
                     "lo": lo, "hi": hi})
    return rows
