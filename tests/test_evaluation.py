import datetime as dt

import numpy as np
import polars as pl

from bess.evaluation import block_bootstrap_means, maxt, paired


def test_block_bootstrap_centred_and_deterministic():
    x = np.random.default_rng(0).normal(5, 2, 200)
    a, b = block_bootstrap_means(x, seed=1), block_bootstrap_means(x, seed=1)
    assert np.array_equal(a, b)
    assert abs(a.mean() - x.mean()) < 0.1


def _diffs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([10 + rng.normal(0, 5, n)] + [rng.normal(0, 5, n) for _ in range(8)])


def test_maxt_critical_value_exceeds_pointwise_and_flags_the_real_gain():
    R = maxt(_diffs(), ["good"] + [f"null{j}" for j in range(8)], draws=500)
    c = R["c_maxt"][0]
    assert 2.0 < c < 4.0                                   # wider than the pointwise 1.96 for 9 comparisons
    g = R.filter(pl.col("arm") == "good").row(0, named=True)
    assert g["lb_adjusted"] > 5 and R.row(0, named=True)["arm"] == "good"
    assert (R.filter(pl.col("arm") != "good")["lb_adjusted"] < 0).all()


def test_paired_segments_and_interval():
    days = [dt.date(2025, 12, 1) + dt.timedelta(days=i) for i in range(300)]
    rng = np.random.default_rng(1)
    b = rng.normal(100, 20, len(days))
    W = pl.DataFrame({"day": days, "a": b + 7.0, "b": b})
    rows = {r["segment"]: r for r in paired(W, "a", "b")}
    assert set(rows) == {"all", "2025", "2026H1", "2026H2"}
    assert rows["all"]["mean"] == np.float64(7.0) or abs(rows["all"]["mean"] - 7.0) < 1e-9
    assert rows["all"]["lo"] <= 7.0 <= rows["all"]["hi"] and rows["all"]["days"] == 300
