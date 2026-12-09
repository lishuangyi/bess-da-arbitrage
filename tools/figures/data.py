"""Small summary tables behind the README figures (docs/figures/data/*.csv), from the local replay results.

    PYTHONPATH=src python tools/figures/data.py

Needs the replays of both models (results/<model>/replay.parquet, results/<model>/rl/actions.parquet), which are
generated locally and not published; the three CSVs it writes are committed, so the figures can be redrawn from a
clean checkout with tools/figures/make_figures.py. Primary path: recovery at ID-AEP (mid_bid_rid), k = 0.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

from bess.models import common, three_market, two_market

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "figures" / "data"
MODELS = {"two_market": (two_market, "learned|sv75_0.3"), "three_market": (three_market, "fcr_share|sv75_0.3")}
ROLE = {"rl_fqi|sv75_0.3": "rl", "end_L100|sv75_0.3": "fixed_1mwh", "bid80|m50": "incumbent"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    quarters, cum, acts, meta = [], [], [], {}
    for name, (mod, free) in MODELS.items():
        cfg = common.settings(mod.MODEL, None)
        w = common.wide(mod.MODEL, cfg, "mid_bid_rid", 0.0).sort("day")
        roles = {**ROLE, free: "free_end"}
        q = w.with_columns((pl.col("day").dt.year().cast(pl.Utf8) + "Q" + pl.col("day").dt.quarter().cast(pl.Utf8)).alias("quarter"))
        for arm, role in roles.items():
            quarters.append(q.group_by("quarter").agg(pl.col(arm).mean().alias("eur_day"), pl.len().alias("days"))
                            .with_columns(pl.lit(name).alias("model"), pl.lit(role).alias("arm")))
        for ctrl, role in ((free, "vs_free_end"), ("end_L100|sv75_0.3", "vs_fixed_1mwh")):
            d = w.select("day", (pl.col("rl_fqi|sv75_0.3") - pl.col(ctrl)).cum_sum().alias("cum_eur"))
            m = d.group_by(pl.col("day").dt.strftime("%Y-%m").alias("month")).agg(pl.col("day").max(), pl.col("cum_eur").last())
            cum.append(m.sort("month").select("day", (pl.col("cum_eur") / 1000).alias("cum_keur"))
                       .with_columns(pl.lit(name).alias("model"), pl.lit(role).alias("comparison")))
        a = pl.read_parquet(cfg["results"] / "rl" / "actions.parquet")
        acts.append(a.group_by(pl.col("day").dt.year().alias("year"), "end_level_mwh").len("days")
                    .with_columns(pl.lit(name).alias("model")))
        meta[name] = {"days": w.height, "first": str(w["day"].min()), "last": str(w["day"].max()),
                      "run_commit": json.loads((cfg["results"] / "run.json").read_text())["steps"]["all"]["commit"][:7]}
    pl.concat(quarters).select("model", "arm", "quarter", pl.col("eur_day").round(2), "days").sort("model", "arm", "quarter") \
        .write_csv(OUT / "quarterly_net.csv")
    pl.concat(cum).select("model", "comparison", "day", pl.col("cum_keur").round(3)).sort("model", "comparison", "day") \
        .write_csv(OUT / "cumulative_difference.csv")
    pl.concat(acts).select("model", "year", "end_level_mwh", "days").sort("model", "year", "end_level_mwh") \
        .write_csv(OUT / "day_end_levels.csv")
    (OUT / "source.json").write_text(json.dumps({"path": "mid_bid_rid", "k": 0, "models": meta,
                                                 "written": str(dt.date.today())}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
