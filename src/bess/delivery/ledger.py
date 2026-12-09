"""Daily cash ledger of a replayed arm (plan x energy bid x activation path).

Cash per day: DA + FCR + aFRR capacity (plan settlement) + aFRR energy receipts - recovery cost (ordered grid energy
x recovery price). Stored energy is valued once per replay chain (a chain restarts at the planned stored energy after
a day without frequency data): on the chain's last day the actual closing minus the opening stored energy, x a price
mark x 0.95 (eta_dis). The mark is one number for every arm that is compared (mean DA price of the scored days).

base = cash + inventory value
net  = base - spread x recovery turnover - fee x (FCR + aFRR capacity + aFRR energy receipts)
       - DA shortfall x (mean DA price + spread)
       - k x (aFRR capacity pay per awarded MWh) x awarded MWh the stored energy could not back for 60 min
       - k x FCR capacity pay of the seconds with the stored energy outside the PQ band (per quarter: the quarter's
         pay of its block x its share of seconds outside; replay column fcr_exit_eur)
Primary: spread 50 EUR/MWh, pool fee 10 %, k = 0 (k = 1 as availability-penalty scenario: capacity is not paid for
the time it was not available). At k = 0 FCR is paid in full for the offered share; the replay counts FCR energy
shortfalls (`fcr_short_mwh`) and seconds outside the FCR energy band (`band_exit_s`, `band_exit_10kwh_s`), reported in
the summary. The FCR planning margin of the three-market model (fcr_margin_h) keeps the band exits small.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

SPREAD, FEE, ETA_DIS = 50.0, 0.1, 0.95


def mark_of(dd: pl.DataFrame) -> float:
    """Price mark of the stored energy: mean DA price over the replayed days."""
    import math
    d = dd.unique("day", keep="first", maintain_order=False).sort("day")["mean_price"].to_list()
    return math.fsum(d) / len(d)                    # order-independent (exact sum, days sorted)


def ledger(dd: pl.DataFrame, plans_dir: Path, mark: float | None = None) -> pl.DataFrame:
    """Replay rows (columns plan, tier, path, day, ...) joined with the plan's daily settlement."""
    out = []
    mark = mark_of(dd) if mark is None else mark
    for (m, t, p), s in dd.group_by(["plan", "tier", "path"]):
        plan = pl.read_parquet(Path(plans_dir) / f"{m}_daily.parquet").select(
            "day", "fcr_eur", "afrr_eur", "da_eur", "e_start_mwh", "e_end_mwh", "fcr_blocks")
        s = s.join(plan, on="day").sort("day").with_columns(pl.col("chain_start").cum_sum().alias("chain"))
        s = s.with_columns(
            pl.col("e_start_mwh").first().over("chain").alias("e_open"),
            (pl.col("day") == pl.col("day").max().over("chain")).alias("chain_end"))
        inv = pl.when(pl.col("chain_end")).then(
            (pl.col("e_end_mwh") + pl.col("end_gap_mwh") - pl.col("e_open")) * mark * ETA_DIS).otherwise(0.0)
        out.append(s.with_columns(pl.col("afrr_energy_eur").fill_null(0.0)).with_columns(
            inv.alias("inv_eur"),
            (pl.col("da_eur") + pl.col("fcr_eur") + pl.col("afrr_eur") + pl.col("afrr_energy_eur")
             - pl.col("c0_eur") + inv).alias("base_eur"),
            (pl.col("fcr_eur") + pl.col("afrr_eur") + pl.col("afrr_energy_eur")).alias("balancing_eur")))
    return pl.concat(out, how="diagonal")


def net(L: pl.DataFrame, spread: float = SPREAD, fee: float = FEE, k: float = 0.0) -> pl.DataFrame:
    """Adds `net_eur` (see the module docstring) and `arm` = plan|energy bid (the path stays its own column)."""
    rate = pl.when(pl.col("afrr_award_mwh") > 0).then(pl.col("afrr_eur") / pl.col("afrr_award_mwh")).otherwise(0.0)
    fcr_out = pl.lit(0.0)
    if k != 0.0:
        if "fcr_exit_eur" not in L.columns or L["fcr_exit_eur"].is_null().any() or L["fcr_exit_eur"].is_nan().any():
            raise ValueError("replay rows without fcr_exit_eur (FCR pay outside the band): replan and replay the arm")
        fcr_out = pl.col("fcr_exit_eur")
    return L.with_columns(
        (pl.col("base_eur") - spread * pl.col("turnover_mwh") - fee * pl.col("balancing_eur")
         - pl.col("da_short_mwh") * (pl.col("mean_price") + spread)
         - k * rate * (pl.col("afrr_unbacked_pos_mwh") + pl.col("afrr_unbacked_neg_mwh"))
         - k * fcr_out).alias("net_eur"),
        pl.concat_str("plan", "tier", separator="|").alias("arm"))
