"""RL day-end value layer (bess.rl.value_layer) and the point-in-time K of the three-market model."""
import datetime as dt

import numpy as np
import polars as pl

from bess.models.three_market import fcr_k, qa_published
from bess.rl import value_layer as V


def test_greedy_ties_go_to_the_level_nearest_one():
    q = np.zeros((1, len(V.LEVELS)))
    assert V.LEVELS[V.greedy(q)[0]] == 1.00
    q = np.full((1, len(V.LEVELS)), -1.0)
    q[0, [2, 4]] = 0.0                                   # 0.60 and 1.40 tie at the same distance: the lower one
    assert V.LEVELS[V.greedy(q)[0]] == 0.60
    q[0, 6] = 1e-12                                      # below the rounding: still a tie
    assert V.LEVELS[V.greedy(q)[0]] == 0.60


def test_label_cut_two_months_before_the_first_gate():
    assert V.label_cut(2024) == dt.date(2023, 10, 31)
    assert V.label_cut(2026) == dt.date(2025, 10, 31)


def test_qa_published_rule():
    assert qa_published(dt.date(2026, 10, 15), dt.date(2027, 1, 1))     # gate 2026-12-31: October is published
    assert not qa_published(dt.date(2026, 11, 30), dt.date(2027, 1, 1))
    assert not qa_published(dt.date(2026, 10, 31), dt.date(2026, 12, 1))  # gate 2026-11-30: one month only


def test_fcr_k_point_in_time_uses_operational_for_recent_days():
    days = pl.date_range(dt.date(2025, 1, 1), dt.date(2025, 12, 31), eager=True)
    two = pl.DataFrame({"day": days, "cash": 10.0})
    three = pl.DataFrame({"day": days, "cash": 0.0})                    # QA: 10 EUR per block
    two_op = pl.DataFrame({"day": days, "cash": 40.0})                  # operational: 40 EUR per block
    blocks = pl.DataFrame({"day": days, "n_blocks": 1.0})
    D = dt.date(2026, 1, 15)
    qa = fcr_k(two, three, blocks, D, D)["k"][0]
    pit = fcr_k(two, three, blocks, D, D, two_op, three)["k"][0]
    assert pit > qa                                                     # November and December enter operational
    n_op = sum(1 for d in days.to_list() if not qa_published(d, D) and (D - d).days >= 3)
    n = sum(1 for d in days.to_list() if 3 <= (D - d).days <= 367)
    assert abs(pit - ((10 * (n - n_op) + 40 * n_op + 30 * 8) / (n + 30))) < 1e-9


def test_policy_path_falls_back_without_model_or_plan(tmp_path):
    days = [dt.date(2025, 1, 1) + dt.timedelta(days=k) for k in range(3)]
    for i in range(len(V.LEVELS)):
        for j in range(len(V.LEVELS)):
            miss = {(V.J100, 6): days[2], (6, 6): days[1]}.get((i, j))  # g3_6 infeasible on day 3, g6_6 on day 2
            keep = [d for d in days if d != miss]
            pl.DataFrame({"day": keep}).write_parquet(tmp_path / f"{V.gname(i, j)}_daily.parquet")
    F = pl.DataFrame({"day": days, **{c: [1.0] * 3 for c in V.FEATS}})

    class Always:                                                       # a "model" that always prefers 1.85 MWh
        def predict(self, X):
            return (X[:, -1] == V.LEVELS[6]).astype(float)

    path, fb = V.policy_path({2025: [Always()]}, F, tmp_path)
    assert [j for _, j in path] == [6, V.J100, V.J100]                  # day 2: g6_6 missing -> g6_3; day 3: g3_6
    assert fb["infeasible"] == 2                                        # missing -> g3_3
    path, fb = V.policy_path({}, F, tmp_path)
    assert [j for _, j in path] == [V.J100] * 3 and fb["no_model"] == 3


def test_assembled_chain_terminal_value():
    D = pl.DataFrame({"day": [dt.date(2025, 1, 1), dt.date(2025, 1, 2)], "chain_start": [True, False],
                      "e_start_mwh": [1.0, 0.6], "e_end_mwh": [0.6, 1.4], "mean_price": [100.0, 100.0],
                      "da_eur": [0.0, 0.0], "fcr_eur": [0.0, 0.0], "afrr_eur": [0.0, 0.0],
                      "terminal_adj_eur": [99.0, 99.0]})
    out = V.chain_terminal(D, eta_dis=0.95)
    assert out["terminal_adj_eur"].to_list() == [0.0, (1.4 - 1.0) * 100.0 * 0.95]     # chain end only, from the start
    assert out["total_adj_eur"].to_list() == out["terminal_adj_eur"].to_list()
