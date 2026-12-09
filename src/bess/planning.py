"""Gate-order day plans of the ISEA battery (1 MW / 2 MWh) on FCR, aFRR capacity and day-ahead, shared by the
two-market and the three-market model.

Gate order for delivery day D (local time, D-1):
  08:00 FCR capacity (pay-as-cleared, symmetric, 4-hour blocks)   -> FCR share y_b of P_VL = 0.8 MW per block
  09:00 aFRR capacity (pay-as-bid, per direction and block)       -> offered MW c_pos, c_neg at a bid price
  ~10:00 aFRR results: accepted iff bid <= realised marginal price of that direction and block
  12:00 day-ahead                                                   -> schedule, with y and the ACCEPTED aFRR MW fixed
Stage 1 (08:00/09:00) solves one MILP over DA (gate-closure forecast), FCR (lag-1 price) and aFRR (bid price, assumed
accepted). Stage 2 (12:00) re-solves DA with y and the accepted MW fixed, so rejected capacity goes back to DA.
A plan spec (dict) chooses:
  fcr     None (no FCR), "block" (y in {0, 1}: the whole block, no DA or aFRR in it) or "split" (y in [0, 1] floored to
          0.1 MW; the remaining power and stored-energy range of the block stay available to DA and aFRR, the two
          reservations add up)
  bid     "bid80": 0.8 x the average accepted price of the latest published auction (lag 1);
          "learned": walk-forward quantile bids of bess.bidding.capacity (0.8 rule where none)
  fcr_k   stage-1 delivery cost per FCR block (EUR for the full block): a number, or a file (day -> K) written by
          the three-market calibration; stage 1 values y at lag-1 price x P_VL - K
  fcr_margin_h  planning margin (hours x P_VL) added at both ends of the PQ FCR energy band in both stages, so the
          planned stored energy stays that far inside the band the replay checks (default 0). The band of a split
          offer scales with its share: the planned stored energy keeps (band_h + fcr_margin_h) x y x P_VL from each
          end, i.e. an extra fcr_margin_h x y x P_VL
Settlement: DA at realised prices, FCR y x P_VL x realised price, aFRR accepted MW x bid x 4 h. Chained daily (SoC
carried); at each chain end the energy difference to the chain start is valued at the mean realised price x eta_dis.
Assumptions: price taker; the pool / aggregator handles minimum bid sizes; 1 hour of full activation per aFRR
direction must be covered by the stored energy (PQ 60 min rule); FCR band versioned by the PQ conditions.
Output per plan: <dir>/<name>.parquet (per local quarter hour: planned grid power, planned stored energy, FCR share,
FCR pay of the quarter, accepted aFRR MW) and <dir>/<name>_daily.parquet (daily settlement).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from bess.core import calendar as cal
from bess.core.config import profile_battery, profile_config
from bess.core.files import atomic_write
from bess.core.markets.afrr import BLOCK_HOURS, N_BLOCKS, AFRRMarket
from bess.core.markets.fcr import P_FACTOR, FCRMarket, band_hours, fcr_revenue


def lag_prices(table: dict, day, lookback: int = 7):
    """Latest values strictly before `day` (published by D-1 morning), within `lookback` days; None if none."""
    for k in range(1, lookback + 1):
        v = table.get(day - dt.timedelta(days=k))
        if v is not None:
            return v
    return None


def plan_days(profile: str, start: dt.date, end: dt.date) -> list[tuple]:
    """[(day, resolution)] of the delivery days with prices, FCR and aFRR capacity results."""
    from bess.input.afrr import AFRRPrices
    from bess.input.fcr import FCRPrices
    from bess.input.periods import period_days_res
    from bess.input.prices import load_market_data
    v2, base = profile_config(profile)
    data = load_market_data(base)
    fcr, afrr = FCRPrices.load(None), AFRRPrices.load()
    return [(d, r) for d, r in period_days_res(v2, base, data, "cache")[0]
            if start <= d <= end and fcr.has(d) and afrr.has(d)]


def learned_bids(path: Path) -> dict:
    """(day, "POS" / "NEG") -> (bid per block, P(accept) per block) of the walk-forward capacity bids."""
    W = pl.read_parquet(path)
    out = {}
    for (d, di), g in W.group_by("day", "dir"):
        b_, p_ = np.full(N_BLOCKS, np.nan), np.full(N_BLOCKS, np.nan)
        b_[g["block"].to_numpy()], p_[g["block"].to_numpy()] = g["bid"].to_numpy(), g["p_accept"].to_numpy()
        out[(d, "POS" if di == 1 else "NEG")] = (b_, p_)
    return out


def run_plan(job) -> pl.DataFrame:
    """One plan over the days: (name, spec, profile, days_res, out_dir). Writes the per-quarter plan and returns
    the daily settlement."""
    from bess.forecasting.train import gate_forecaster
    from bess.input.afrr import AFRRPrices
    from bess.input.fcr import FCRPrices, block_of_steps
    from bess.input.markets import resolve_market
    from bess.input.prices import load_market_data
    from bess.milp.model import solve_schedule

    name, spec, profile, days_res, out_dir = job
    fcr_mode, bid_rule, fcr_k = spec.get("fcr"), spec["bid"], spec.get("fcr_k")
    margin_h = float(spec.get("fcr_margin_h", 0.0))
    # day-end rule (exploration): end_range [lo, hi] MWh, or end_levels (+ end_values_file: day -> value per level)
    end_range, end_levels = spec.get("end_range"), spec.get("end_levels")
    e_start_fixed = spec.get("e_start_mwh")            # reward cache: every day planned from this stored energy
    end_values = None
    if spec.get("end_values_file"):
        ev = pl.read_parquet(spec["end_values_file"])
        end_values = {r["day"]: tuple(float(x) for x in r["values"]) for r in ev.iter_rows(named=True)}
    v2, base = profile_config(profile)
    mspec = resolve_market(base)
    data = load_market_data(base)
    battery = profile_battery(v2)
    fcr, afrr = FCRPrices.load(None), AFRRPrices.load()
    fc = gate_forecaster(v2, qh_start=mspec.qh_start_date)
    market, pub = mspec.day_ahead_market(), mspec.publication_local
    p_vl = battery.p_max_mw / P_FACTOR
    avg = {d: (v["avg"]) for (d, di), v in afrr.table.items() if di == "POS"}
    avg_neg = {d: (v["avg"]) for (d, di), v in afrr.table.items() if di == "NEG"}
    k_day = None
    if isinstance(fcr_k, (str, Path)):
        kr = pl.read_parquet(fcr_k)
        k_day = dict(zip(kr["day"].to_list(), kr["k"].to_list()))
    learned = learned_bids(Path(spec["bids_file"])) if bid_rule == "learned" else None
    split = fcr_mode == "split"

    sched, rows, e, prev = [], [], battery.e_init, None
    stage2_relaxed = 0
    for d, res in days_res:
        dt_h = cal.RESOLUTION_HOURS[res]
        real = data.series(res).day_prices(d)
        if prev != d - dt.timedelta(days=1):
            e = battery.e_init
        if e_start_fixed is not None:
            e = float(e_start_fixed)
        chain_start = prev != d - dt.timedelta(days=1)
        info = data.known_at(cal.gate_closure_utc(d, "12:00"), pub)
        f = fc.predict(d, info, res)
        blk = block_of_steps(d, dt_h)
        band_h = band_hours(d) + margin_h                 # PQ band + planning margin
        fr = fcr.realised(d)
        past = fcr.known_for(d, 7)
        prv = d - dt.timedelta(days=1)
        fp = past[prv] if prv in past else (np.mean(np.stack(list(past.values())), axis=0) if past else None)
        mp, mn = afrr.get(d, "POS", "marginal"), afrr.get(d, "NEG", "marginal")
        lp_, ln_ = lag_prices(avg, d), lag_prices(avg_neg, d)
        bp = np.zeros(N_BLOCKS) if lp_ is None else 0.8 * lp_
        bn = np.zeros(N_BLOCKS) if ln_ is None else 0.8 * ln_
        if learned is not None:                              # learned bid where available, else the 0.8 rule
            (lbp, _), (lbn, _) = [learned.get((d, di_), (np.full(N_BLOCKS, np.nan),) * 2) for di_ in ("POS", "NEG")]
            bp = np.where(np.isfinite(lbp), lbp, bp)
            bn = np.where(np.isfinite(lbn), lbn, bn)
        k_fcr = 0.0 if fcr_k is None else (k_day.get(d, 0.0) if k_day is not None else float(fcr_k))
        has_fcr = fcr_mode is not None and fp is not None
        end_kw = {}
        if end_range is not None:
            end_kw["e_final_range"] = (float(end_range[0]), float(end_range[1]))
        if end_levels is not None:
            from bess.milp.model import TerminalValue
            vals = end_values.get(d) if end_values is not None else None
            end_kw["terminal"] = TerminalValue(levels_mwh=tuple(float(x) for x in end_levels),
                                               values_eur=vals or (0.0,) * len(end_levels))

        def markets(y_fixed=None, c_fixed=None):
            ms = [market]
            if has_fcr:
                fp1 = fp if y_fixed is not None else fp - k_fcr / p_vl      # stage 1: net of the delivery cost
                ms.append(FCRMarket(blk, fp1, p_vl, y_fixed, band_h=band_h, split=split))
            ms.append(AFRRMarket(blk, bp, bn, fixed_pos=None if c_fixed is None else c_fixed[0],
                                 fixed_neg=None if c_fixed is None else c_fixed[1]))
            return ms

        try:
            r1 = solve_schedule(f, dt_h, battery, markets(), e_init=e, e_final=None, **end_kw)
        except RuntimeError as err:
            raise RuntimeError(f"{name} {d} ({res}, e_init={e!r}, fcr={fp is not None}): {err}") from err
        mv = r1.market_vars or {}
        if split and "y_fcr" in mv:                          # share of P_VL, floored to 0.1 MW (stays feasible)
            y = np.floor(np.clip(np.asarray(mv["y_fcr"], float), 0.0, 1.0) * p_vl / 0.1 + 1e-6) * 0.1 / p_vl
        else:
            y = np.round(mv["y_fcr"]).astype(int) if "y_fcr" in mv else np.zeros(N_BLOCKS, int)
        cp, cn = np.asarray(mv.get("c_pos", np.zeros(N_BLOCKS))), np.asarray(mv.get("c_neg", np.zeros(N_BLOCKS)))
        cp, cn = np.where(cp > 1e-6, cp, 0.0), np.where(cn > 1e-6, cn, 0.0)
        acc_p, acc_n = (bp <= mp + 1e-9), (bn <= mn + 1e-9)
        ap_, an_ = cp * acc_p, cn * acc_n
        r2 = r1
        floored = bool(split and "y_fcr" in mv and not np.allclose(y, mv["y_fcr"], atol=1e-6))
        if not np.allclose(ap_, cp) or not np.allclose(an_, cn) or floored:
            yf = y if has_fcr else None
            try:
                r2 = solve_schedule(f, dt_h, battery, markets(yf, (ap_, an_)), e_init=e, e_final=None, **end_kw)
            except RuntimeError:
                try:                                     # rounding of the stage-1 MW at a binding energy limit
                    r2 = solve_schedule(f, dt_h, battery, markets(yf, (ap_ * (1 - 1e-6), an_ * (1 - 1e-6))),
                                        e_init=e, e_final=None, **end_kw)
                    stage2_relaxed += 1
                except RuntimeError as err:
                    raise RuntimeError(f"{name} {d} stage 2 ({res}, e_init={e!r}, y={y.tolist()}, "
                                       f"pos={ap_.tolist()}, neg={an_.tolist()}): {err}") from err
        s = r2.schedule
        rep_ = 4 if res == "hour" else 1
        e_q = np.repeat(s.e[:-1], rep_)
        if rep_ == 4:
            e_q = e_q + np.tile(np.arange(4) * 0.25, s.n) * np.repeat(np.diff(s.e), 4)
        bq = block_of_steps(d, 0.25)
        # FCR pay per quarter: the block's settlement (y x P_VL x realised price) spread over its quarters
        fcr_q = (y[bq] * np.asarray(fr, float)[bq] * p_vl / np.bincount(bq, minlength=N_BLOCKS)[bq]
                 if has_fcr else np.zeros(len(bq)))
        sched.append(pl.DataFrame({"day": d, "q": np.arange(len(e_q)), "p_plan_mw": np.repeat(s.p_dis - s.p_ch, rep_),
                                   "e_plan": e_q, "fcr_on": y[bq] > 0, "fcr_share": y[bq].astype(float),
                                   "fcr_eur_q": fcr_q.astype(float),
                                   "afrr_pos_mw": ap_[bq], "afrr_neg_mw": an_[bq], "e_end_day": float(s.e[-1]),
                                   "e_start_day": e}))
        rows.append({"day": d, "chain_start": chain_start, "e_start_mwh": e, "e_end_mwh": float(s.e[-1]),
                     "da_eur": float(np.sum(market.settle(s, real))),
                     "fcr_eur": fcr_revenue(y, fr, p_vl) if has_fcr else 0.0,
                     "afrr_eur": float(BLOCK_HOURS * (np.sum(ap_ * bp) + np.sum(an_ * bn))),
                     "fcr_blocks": float(y.sum()), "afrr_pos_mw": float(cp.sum()), "afrr_neg_mw": float(cn.sum()),
                     "afrr_offers": float(np.sum(cp > 0) + np.sum(cn > 0)),
                     "afrr_accepted": float(np.sum(ap_ > 0) + np.sum(an_ > 0)), "mean_price": float(np.mean(real))})
        e, prev = float(np.clip(s.e[-1], battery.e_min, battery.e_upper)), d
    if stage2_relaxed:
        print(f"  {name}: stage 2 solved with MW x (1 - 1e-6) on {stage2_relaxed} days", flush=True)
    df = pl.DataFrame(rows)
    p_bar = float(df["mean_price"].mean())
    # terminal valuation at chain ends: energy left minus energy at the chain start, at the mean price x eta_dis
    nxt_start = df["chain_start"].shift(-1, fill_value=True)
    start_e = df.with_columns(pl.when(pl.col("chain_start")).then(pl.col("e_start_mwh")).forward_fill().alias("e0"))["e0"]
    term = np.where(nxt_start.to_numpy(), (df["e_end_mwh"] - start_e).to_numpy() * p_bar * battery.eta_dis, 0.0)
    df = df.with_columns(pl.Series("terminal_adj_eur", term))
    df = df.with_columns((pl.col("da_eur") + pl.col("fcr_eur") + pl.col("afrr_eur") + pl.col("terminal_adj_eur"))
                         .alias("total_adj_eur"), pl.lit(name).alias("plan"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = pl.concat(sched)
    atomic_write(out_dir / f"{name}.parquet", S.write_parquet)
    atomic_write(out_dir / f"{name}_daily.parquet", df.write_parquet)
    return df


def run_plans(plans: dict, profile: str, start: dt.date, end: dt.date, out_dir: Path, n_procs: int) -> None:
    """All plans of a model (name -> spec) in parallel, one process per plan."""
    from multiprocessing import get_context
    days_res = plan_days(profile, start, end)
    print(f"{len(days_res)} days {days_res[0][0]}..{days_res[-1][0]}, plans {', '.join(plans)}", flush=True)
    jobs = [(n, s, profile, days_res, out_dir) for n, s in plans.items()]
    with get_context("spawn").Pool(max(1, min(n_procs, len(jobs)))) as pool:
        pool.map(run_plan, jobs)
