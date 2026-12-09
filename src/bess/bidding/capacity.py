"""Learned aFRR capacity bids (pay-as-bid), shared by the two-market and the three-market model.

Decision at the aFRR capacity gate D-1 09:00 for every direction and 4-hour block of day D: a capacity price b
(EUR/MW/h). Settlement (price taker): accepted iff b <= m, m = German marginal (highest accepted) price of the
product, paid b x 4 h per MW. The settlement is exact on history for every b, so the bid is learned with
full-information feedback.

Information at the gate (all published before D-1 09:00): capacity results of delivery days <= D-1 (auctioned on
D-2), FCR prices of delivery days <= D-1, DA prices of delivery days <= D-1, the calendar of D.
Model: XGBoost quantile regression of log(m / ref) at 19 levels (ref = lag-1 average price of the same product);
b = ref exp(q_tau* + offset), tau* = argmax of b_tau (1 - tau) per product (plug-in expected revenue), log offset
-0.05; P(accept) ~ 1 - tau*. Walk-forward: refit at each calendar quarter on all products of earlier delivery days
(their marginal prices are published by the first gate of the quarter), two seeds averaged.

Usage: python -m bess bids dataset [--config isea.yaml]
       python -m bess bids walkforward [--offset -0.05]
Output: data/bidding/dataset.parquet, results/bidding/afrr_capacity_bids.parquet (day, dir, block, m, ref, bid,
p_accept, q00..q18)
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import polars as pl

from bess.core.config import REPO_ROOT
from bess.core.files import atomic_write

DATASET = REPO_ROOT / "data" / "bidding" / "dataset.parquet"
BIDS = REPO_ROOT / "results" / "bidding" / "afrr_capacity_bids.parquet"
START = dt.date(2022, 6, 22)
ALPACA = dt.date(2025, 9, 3)
TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)
OFFSET = -0.05


def _l(x):
    return np.log1p(np.maximum(x, 0.0))


def dataset(profile: str) -> pl.DataFrame:
    import holidays
    from bess.core.config import profile_config
    from bess.input.fcr import FCRPrices
    from bess.input.prices import load_market_data
    cap = pl.read_parquet(REPO_ROOT / "data" / "afrr" / "afrr_capacity_de.parquet").sort("day", "direction", "block")
    days = sorted(cap["day"].unique().to_list())
    key = {(r["day"], r["direction"], r["block"]): r for r in cap.iter_rows(named=True)}
    fcr = FCRPrices.load(None)
    _, base = profile_config(profile)
    data = load_market_data(base)
    de_h = holidays.country_holidays("DE", years=range(2021, 2028))
    da_cache: dict = {}

    def da_blocks(d):
        if d not in da_cache:
            try:
                res = "quarterhour" if d >= dt.date(2025, 10, 1) else "hour"
                p = data.series(res).day_prices(d)
                n = len(p)
                if n % 6:
                    da_cache[d] = None
                else:
                    b = p.reshape(6, -1)
                    da_cache[d] = (b.mean(1), b.max(1) - b.min(1), float(p.mean()), float(p.std()))
            except Exception:
                da_cache[d] = None
        return da_cache[d]

    rows = []
    for D in days:
        if D < START:
            continue
        p1 = D - dt.timedelta(days=1)
        if (p1, "POS", 0) not in key:
            continue
        da1 = da_blocks(p1)
        try:
            f1 = fcr.realised(p1)
        except Exception:
            f1 = None
        for di in ("POS", "NEG"):
            ot = "NEG" if di == "POS" else "POS"
            day_mean = np.mean([key[(p1, di, b)]["marginal"] for b in range(6) if (p1, di, b) in key])
            for b in range(6):
                if (D, di, b) not in key or key[(D, di, b)]["marginal"] is None:
                    continue
                r = {"day": D, "dir": int(di == "POS"), "block": b, "m": key[(D, di, b)]["marginal"],
                     "ref": key[(p1, di, b)]["avg"] if (p1, di, b) in key else None,
                     "wd": D.weekday(), "hol": int(D in de_h), "hol1": int(p1 in de_h),
                     "mon_s": np.sin(2 * np.pi * D.month / 12), "mon_c": np.cos(2 * np.pi * D.month / 12),
                     "alpaca": int(D >= ALPACA), "t": (D - START).days / 365.0}
                hist = []
                for k in range(1, 29):
                    x = key.get((D - dt.timedelta(days=k), di, b))
                    hist.append(np.nan if x is None or x["marginal"] is None else x["marginal"])
                    if k <= 7:
                        for f in ("marginal", "avg", "min"):
                            r[f"{f}_{k}"] = np.nan if x is None or x[f] is None else _l(x[f])
                h = _l(np.array(hist, float))
                for w in (7, 14, 28):
                    hw = h[:w]
                    r[f"mq50_{w}"] = np.nanmedian(hw)
                    r[f"mq10_{w}"] = np.nanquantile(hw, 0.1)
                    r[f"mq90_{w}"] = np.nanquantile(hw, 0.9)
                    r[f"msd_{w}"] = np.nanstd(hw)
                # same weekday last week, other direction, day mean
                r["m_wd7"] = r["marginal_7"]
                xo = key.get((p1, ot, b))
                r["o_marg_1"] = np.nan if xo is None or xo["marginal"] is None else _l(xo["marginal"])
                r["o_avg_1"] = np.nan if xo is None or xo["avg"] is None else _l(xo["avg"])
                r["daymean_1"] = _l(day_mean)
                x1 = key[(p1, di, b)] if (p1, di, b) in key else None
                off = None if x1 is None else x1["offered_mw"]
                alloc = None if x1 is None else x1["allocated_mw"]
                r["offered_1"] = np.nan if off is None else off / 1000
                r["alloc_1"] = np.nan if alloc is None else alloc / 1000
                r["cover_1"] = np.nan if (off is None or not alloc) else off / alloc
                if da1 is not None:
                    r["da_blk_1"], r["da_rng_1"] = float(da1[0][b]), float(da1[1][b])
                    r["da_mean_1"], r["da_sd_1"] = da1[2], da1[3]
                if f1 is not None and len(f1) == 6:
                    r["fcr_blk_1"], r["fcr_mean_1"] = float(f1[b]), float(np.mean(f1))
                rows.append(r)
    df = pl.DataFrame(rows, infer_schema_length=None).filter(pl.col("ref").is_not_null() & (pl.col("ref") > 0))
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(DATASET, df.write_parquet)
    print(f"{df.height} rows, {df['day'].n_unique()} days {df['day'].min()}..{df['day'].max()}, {len(df.columns)} cols")
    return df


FEATS_EXCLUDE = {"day", "m", "ref", "y", "t", "yr"}


def revenue(b: np.ndarray, m: np.ndarray) -> np.ndarray:
    """EUR per MW and product (4 h) for bid b against marginal m."""
    return 4.0 * b * (b <= m + 1e-9)


def _xy(df: pl.DataFrame):
    feats = [c for c in df.columns if c not in FEATS_EXCLUDE]
    X = df.select(feats).to_numpy().astype(np.float32)
    return X, feats


def fit_quantile(tr: pl.DataFrame, te: list[pl.DataFrame], seed: int = 0):
    import xgboost as xgb
    Xtr, feats = _xy(tr)
    ytr = (np.log(tr["m"].to_numpy() + 1e-3) - np.log(tr["ref"].to_numpy())).astype(np.float32)
    mdl = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=TAUS, n_estimators=400, max_depth=4,
                           learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                           tree_method="hist", random_state=seed)
    mdl.fit(Xtr, ytr)
    out = []
    for d in te:
        q = np.sort(mdl.predict(_xy(d)[0]), axis=1)         # monotone quantiles (rearrangement)
        out.append(q)
    return out


def bid_from_quantiles(q: np.ndarray, ref: np.ndarray, offset: float = 0.0, with_prob: bool = False):
    """Per row: tau* = argmax q_tau-bid x (1 - tau); bid = ref exp(q_tau* + offset); P(accept) ~ 1 - tau*."""
    b = ref[:, None] * np.exp(q + offset)
    j = np.argmax(b * (1.0 - TAUS[None, :]), axis=1)
    bid = b[np.arange(len(b)), j]
    return (bid, 1.0 - TAUS[j]) if with_prob else bid


def walkforward(offset: float = OFFSET, seeds: int = 2, start: dt.date = dt.date(2023, 1, 1),
                end: dt.date = dt.date(2026, 12, 3)) -> pl.DataFrame:
    """Bids for every product from `start`, refit at each calendar quarter on all products of earlier delivery days
    (their marginal prices are published by the first gate of the quarter)."""
    df = pl.read_parquet(DATASET).with_columns(pl.col("day").dt.year().alias("yr"))
    out = []
    q0 = dt.date(start.year, 3 * ((start.month - 1) // 3) + 1, 1)
    while q0 <= end:
        q1 = dt.date(q0.year + (q0.month + 2) // 12, (q0.month + 2) % 12 + 1, 1)
        tr = df.filter(pl.col("day") < q0)
        te = df.filter((pl.col("day") >= q0) & (pl.col("day") < q1))
        if te.height:
            qs = np.mean([fit_quantile(tr, [te], seed=s)[0] for s in range(seeds)], 0)
            bid, pacc = bid_from_quantiles(qs, te["ref"].to_numpy(), offset, with_prob=True)
            out.append(te.select("day", "dir", "block", "m", "ref").with_columns(
                pl.Series("bid", bid), pl.Series("p_accept", pacc),
                *[pl.Series(f"q{j:02d}", qs[:, j]) for j in range(len(TAUS))]))   # log(m/ref) quantiles
            print(f"  {q0}: {te.height} products, train {tr.height}", flush=True)
        q0 = q1
    W = pl.concat(out)
    BIDS.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(BIDS, W.write_parquet)
    return W


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bess bids", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--config", default="isea.yaml", help="profile (market and price data), configs/isea.yaml")
    w = sub.add_parser("walkforward")
    w.add_argument("--offset", type=float, default=OFFSET)
    args = ap.parse_args(argv)
    if args.cmd == "dataset":
        dataset(args.config)
    else:
        walkforward(args.offset)


if __name__ == "__main__":
    main()
