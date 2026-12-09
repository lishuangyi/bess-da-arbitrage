"""Delivery replay: second-by-second FCR activation, aFRR energy activation per quarter hour, SoC recovery orders
with lead time, stored energy carried across days. Shared by the two-market and the three-market model.

Per local quarter hour the plan (bess.planning) gives the planned grid power, the planned stored energy, the FCR share
of the block and the accepted aFRR MW per direction. The replay runs every plan as one continuous chain over the days
with frequency data (bess frequency fetch):
- FCR request per second: a(t) x P_VL x share in the offered blocks (deadband 10 mHz, full at 200 mHz; a > 0 =
  discharge);
- aFRR activation per quarter: bess.delivery.activation (energy bid of the unit in the German merit order);
- the planned DA power of the quarter is delivered as planned;
- SoC recovery: at the start of every quarter hour q the operator sees the actual stored energy and orders grid energy
  for quarter q + lead (default 2 = 30 minutes ahead) that removes the gap to the plan, net of orders already placed
  and not yet delivered; orders run across midnight (the next day's plan is known since D-1 13:00); whole lots of
  0.1 MW, the grid power kept within P minus the FCR and accepted aFRR power;
- SoC rule: when the recovery order for quarter k is placed, the energy bid of an aFRR direction is withdrawn for k if
  the projected stored energy at k violates that direction's 60 min reservation;
- stored energy per second from the NET grid power with the 95 % / 95 % efficiencies; energy that cannot be delivered
  at 0 or E is booked as shortfall (FCR if a block is active, else aFRR if called, else DA imbalance);
- FCR energy band (PQ): seconds of an offered block with the stored energy outside share x P_VL x band hours from
  either end (band_exit_s; deeper than 10 kWh: band_exit_10kwh_s) and the FCR pay of those seconds (fcr_exit_eur:
  the quarter's pay from the plan x its share of seconds outside; the ledger's k = 1 charge);
- a chain restarts (actual = plan) after a day without frequency data (or more than MAX_MISSING_S unfilled seconds)
  or without a plan.
Missing seconds: gaps of up to 10 s are filled with the previous frequency, longer gaps get no activation (counted).
Recovery is priced at the realised DA price of the delivery quarter (default), the intraday index ID-AEP or the
imbalance price reBAP (bess.delivery.activation.Activation.rec_prices); the spread and the pool fee are applied in the
ledger (bess.delivery.ledger).
"""
from __future__ import annotations

import datetime as dt
import functools

import numpy as np
import polars as pl

from bess.core import calendar as cal
from bess.core.markets.fcr import P_FACTOR, band_hours

LOT_MW = 0.1
MAX_GAP_S = 10
MAX_MISSING_S = 3600                # a day with more unfilled frequency seconds is skipped (the chain restarts)
BIDS_START = dt.date(2022, 6, 22)   # PICASSO accession: first day of 15-min aFRR energy bids


@functools.lru_cache(maxsize=2)
def day_activation(day: dt.date) -> tuple[np.ndarray, int] | None:
    """FCR activation a(t) per second of the local day (n_quarters x 900) and the number of unfilled seconds."""
    from bess.input.frequency import FREQ_DIR, activation
    f = FREQ_DIR / "raw" / f"{day}.parquet"
    if not f.exists():
        return None
    raw = pl.read_parquet(f)
    t0 = cal.day_start_utc(day)
    n = cal.expected_steps(day, 0.25) * 900
    idx = ((raw["ts"].dt.epoch("s") - int(t0.timestamp()))).to_numpy()
    ok = (idx >= 0) & (idx < n)
    fr = np.full(n, np.nan)
    fr[idx[ok]] = raw["f_hz"].to_numpy()[ok]
    # forward fill gaps of up to MAX_GAP_S seconds
    valid = np.isfinite(fr)
    last = np.where(valid, np.arange(n), -1)
    np.maximum.accumulate(last, out=last)
    gap = np.arange(n) - last
    fill = (~valid) & (last >= 0) & (gap <= MAX_GAP_S)
    fr[fill] = fr[last[fill]]
    missing = int(np.sum(~np.isfinite(fr)))
    a = np.zeros(n)
    good = np.isfinite(fr)
    a[good] = activation(fr[good])
    return a, missing


def replay_chain(plan: str, lead: int, days_ok: list, sched: pl.DataFrame, data, battery, afrr=None,
                 e0_gap: float = 0.0, state: dict | None = None) -> list[dict]:
    """One continuous replay chain (see the module docstring). `sched` per day and quarter: p_plan_mw, e_plan, fcr_on,
    e_end_day, and for aFRR also afrr_pos_mw / afrr_neg_mw (accepted capacity). `afrr(day, g, price)` returns the
    activated aFRR power per quarter if the unit's energy bid stands (act_pos, act_neg, MW >= 0, constant within the
    quarter) and the energy price received per MWh (price_pos, price_neg; negative: the provider pays). With aFRR the
    recovery orders keep the accepted aFRR capacity free (grid power within P - P_VL x fcr - c_pos / c_neg) and the
    stored energy is checked against the 60 min energy reservation of the accepted capacity. The
    energy bid of a direction is withdrawn (bid at the price cap: not activated; the capacity-only runs show the German
    merit order is never exhausted up to the cap) for quarter k when, at the time the recovery order for k is placed
    (30 min ahead, before the energy gate at T-25 min; for the first quarters of a day on the previous evening), the
    projected stored energy at k violates that direction's 60 min reservation. The decision does not look at k's
    activation. aFRR energy is paid on the delivered MWh (requested minus shortfall)."""
    from bess.core.markets.afrr import H_ENERGY
    E, eta_c, eta_d, P = battery.e_max_mwh, battery.eta_ch, battery.eta_dis, battery.p_max_mw
    p_vl = P / P_FACTOR
    by_day = {d: g.sort("q") for (d,), g in sched.group_by(["day"])}

    def d_stored(p_mw: float) -> float:
        """Stored energy per hour at grid power p (discharge > 0)."""
        return -p_mw / eta_d if p_mw > 0 else -p_mw * eta_c
    has_afrr = afrr is not None
    dt_s = 1.0 / 3600.0
    rows = []
    e = None                                   # actual stored energy (None: chain restart)
    pending: dict[int, float] = {}             # global quarter index -> grid energy ordered (MWh, buy > 0)
    plan_p: dict[int, float] = {}              # global quarter index -> planned grid power (for the SoC projection)
    carried: dict[int, tuple[bool, bool]] = {} # next day's quarter -> energy bid withdrawn (pos, neg), decided today
    carried_day = None
    gq0 = 0
    prev = None
    if state:                                  # exploration: continue a chain from a saved state (see snapshot)
        e, pending, plan_p = state["e"], dict(state["pending"]), dict(state["plan_p"])
        carried, carried_day, gq0, prev = dict(state["carried"]), state["carried_day"], state["gq0"], state["prev"]
    for day in days_ok:
        if day not in by_day:
            e, prev = None, None
            continue
        act = day_activation(day)
        if act is None:
            e, prev = None, None
            continue
        a, missing = act
        if missing > MAX_MISSING_S:
            e, prev = None, None
            continue
        g = by_day[day]
        n = g.height
        if a.size != n * 900:
            e, prev = None, None
            continue
        p_plan, e_plan, on = g["p_plan_mw"].to_numpy(), g["e_plan"].to_numpy(), g["fcr_on"].to_numpy()
        fs = g["fcr_share"].to_numpy() if "fcr_share" in g.columns else on.astype(float)   # share of P_VL
        fcr_pay = g["fcr_eur_q"].to_numpy() if "fcr_eur_q" in g.columns else None           # FCR pay per quarter
        cpos = g["afrr_pos_mw"].to_numpy() if has_afrr else np.zeros(n)
        cneg = g["afrr_neg_mw"].to_numpy() if has_afrr else np.zeros(n)
        e_plan_ext = np.r_[e_plan, g["e_end_day"][0]]
        gn = by_day.get(day + dt.timedelta(days=1))           # next day's plan (made on D-1 13:00 of that day)
        if gn is not None:
            pn_plan, en_plan, onn = gn["p_plan_mw"].to_numpy(), gn["e_plan"].to_numpy(), gn["fcr_on"].to_numpy()
            fsn = gn["fcr_share"].to_numpy() if "fcr_share" in gn.columns else onn.astype(float)
            cposn = gn["afrr_pos_mw"].to_numpy() if has_afrr else np.zeros(gn.height)
            cnegn = gn["afrr_neg_mw"].to_numpy() if has_afrr else np.zeros(gn.height)
        band = band_hours(day)
        lo_b, hi_b = p_vl * band, E - p_vl * band
        res = "quarterhour" if day >= dt.date(2025, 10, 1) else "hour"
        price = data.series(res).day_prices(day)
        price = np.repeat(price, 4) if res == "hour" else price
        if has_afrr:
            pot_pos, pot_neg, pr_pos, pr_neg = afrr(day, g, price)
            rec_buy, rec_sell = afrr.rec_prices(day, n, price)
            soc_aware = True
        else:
            pot_pos = pot_neg = pr_pos = pr_neg = np.zeros(n)
            rec_buy = rec_sell = price
            soc_aware = False
        act_pos, act_neg = pot_pos.copy(), pot_neg.copy()
        withheld, withheld_mwh = 0, 0.0
        if e is None or prev != day - dt.timedelta(days=1):
            e, pending, plan_p, chain_start = float(np.clip(e_plan[0] + e0_gap, 0.0, E)), {}, {}, True
        else:
            chain_start = False
        for q_ in range(n):
            plan_p[gq0 + q_] = float(p_plan[q_])
        start_gap = e - e_plan[0]
        c0 = turnover = thr = fcr_short = da_short = 0.0
        band_s = clamp_s = band_s10 = 0
        band_depth = 0.0
        fcr_req = 0.0
        fcr_on_s = 0
        fcr_exit_eur = 0.0 if fcr_pay is not None else float("nan")   # nan: plan without fcr_eur_q
        dis_stored = 0.0
        max_gap = 0.0
        afrr_short = afrr_eur = 0.0
        res_s = 0
        unb_pos = unb_neg = award_mwh = 0.0

        def withdraw(e_proj: float, cp: float, cn: float) -> tuple[bool, bool]:
            """Energy bids withdrawn (pos, neg) for a quarter with accepted MW cp / cn at projected stored energy."""
            return (cp > 0 and e_proj < H_ENERGY * cp / eta_d), (cn > 0 and e_proj > E - H_ENERGY * cn * eta_c)

        def apply(k: int, wp: bool, wn: bool) -> None:
            nonlocal withheld, withheld_mwh
            if wp:
                withheld += 1
                withheld_mwh += 0.25 * act_pos[k]
                act_pos[k] = 0.0
            if wn:
                withheld += 1
                withheld_mwh += 0.25 * act_neg[k]
                act_neg[k] = 0.0

        def in_flight_at(gq: int) -> float:
            """Stored energy that the open orders (delivery from quarter gq on) add, net of the planned power."""
            return sum(0.25 * (d_stored(plan_p.get(kk, 0.0) - v / 0.25) - d_stored(plan_p.get(kk, 0.0)))
                       for kk, v in pending.items() if kk >= gq)
        if soc_aware:                              # energy bids of the first quarters
            if not chain_start and carried_day == day:
                for kk_, (wp, wn) in carried.items():
                    apply(kk_, wp, wn)             # decided on the previous evening
            else:                                  # chain start: decided at the day start
                inf0 = in_flight_at(gq0)
                for kk_ in range(min(lead, n)):
                    apply(kk_, *withdraw(e + inf0 + e_plan[kk_] - e_plan[0], cpos[kk_], cneg[kk_]))
        carried, carried_day = {}, None
        for q in range(n):
            gq = gq0 + q
            # 1. order for quarter q + lead, on the stored energy seen now
            k = q + lead
            if k < n or gn is not None:
                if k < n:
                    p_k, on_k, cp_k, cn_k, e_k = p_plan[k], on[k], cpos[k], cneg[k], e_plan[k]
                    fs_k = fs[k]
                else:                              # across midnight: the next day's plan
                    kn = k - n
                    p_k, on_k, cp_k, cn_k = pn_plan[kn], onn[kn], cposn[kn], cnegn[kn]
                    fs_k = fsn[kn]
                    e_k = e_plan_ext[n] + en_plan[kn] - en_plan[0]
                    plan_p[gq0 + k] = float(p_k)
                in_flight = in_flight_at(gq)
                if has_afrr and afrr.sv is not None and k < n:
                    # recovery-window energy bids: value of stored energy from the projected gap to the plan
                    gap = e + in_flight - e_plan[q]
                    p_rec = float(np.mean(price[k:min(n, k + afrr.sv_w)]))   # mean DA price of the recovery window
                    (mp_, pp_), (mn_, pn_) = afrr.sv_bid(k, gap, p_rec, cp_k, cn_k, eta_c, eta_d)
                    act_pos[k], pr_pos[k], act_neg[k], pr_neg[k] = mp_, pp_, mn_, pn_
                if soc_aware:
                    wp, wn = withdraw(e + in_flight + e_k - e_plan[q], cp_k, cn_k)
                    if k < n:
                        apply(k, wp, wn)
                    else:
                        carried[k - n], carried_day = (wp, wn), day + dt.timedelta(days=1)
                need = e_plan[q] - e - in_flight        # gap expected at k: planned moves follow the plan
                gq_k = gq0 + k
                g_mwh = need / eta_c if need > 0 else need * eta_d
                fcr_k = p_vl * fs_k if on_k else 0.0
                head_dis, head_ch = P - fcr_k - cp_k, P - fcr_k - cn_k
                r_lo, r_hi = p_k - head_dis, p_k + head_ch  # recovery power r: buy > 0
                r = float(np.clip(g_mwh / 0.25, r_lo, r_hi))
                r = float(np.trunc(r / LOT_MW + 1e-9 * np.sign(r)) * LOT_MW)      # whole lots, towards zero
                if abs(r) >= LOT_MW - 1e-9:
                    pending[gq_k] = pending.get(gq_k, 0.0) + r * 0.25
            # 2. deliver quarter q
            g_q = pending.pop(gq, 0.0)
            r_mw = g_q / 0.25
            sl = a[q * 900:(q + 1) * 900]
            p_net = p_plan[q] - r_mw + act_pos[q] - act_neg[q] + (sl * (p_vl * fs[q]) if on[q] else np.zeros(900))
            # grid power per second, discharge > 0
            de = np.where(p_net > 0, -p_net / eta_d, -p_net * eta_c) * dt_s
            path = e + np.cumsum(de)
            short_pos = short_neg = 0.0
            if path.min() < -1e-12 or path.max() > E + 1e-12:
                x = e
                for i in range(900):
                    y_ = x + de[i]
                    short = 0.0
                    if y_ < 0.0:
                        short = -y_ * eta_d                                  # grid energy not delivered (MWh)
                        y_ = 0.0
                        busy_afrr = act_pos[q] > 0
                    elif y_ > E:
                        short = (y_ - E) / eta_c
                        y_ = E
                        busy_afrr = act_neg[q] > 0
                    if short > 0.0:                      # booked to FCR if a block is active, else aFRR, else DA
                        clamp_s += 1
                        if on[q]:
                            fcr_short += short
                        elif busy_afrr:
                            afrr_short += short
                            if y_ == 0.0:
                                short_pos += short
                            else:
                                short_neg += short
                        else:
                            da_short += short
                    path[i] = y_
                    x = y_
            if on[q]:
                fcr_req += float(np.sum(np.abs(sl))) * (p_vl * fs[q]) * dt_s
                fcr_on_s += 900
                lo_q, hi_q = (lo_b, hi_b) if fs[q] == 1.0 else (p_vl * fs[q] * band, E - p_vl * fs[q] * band)
                depth = np.maximum(lo_q - path, path - hi_q)
                n_out = int(np.sum(depth > 1e-9))
                band_s += n_out
                if fcr_pay is not None:                  # pay of the quarter x its share of seconds outside the band
                    fcr_exit_eur += float(fcr_pay[q]) * n_out / 900
                band_s10 += int(np.sum(depth > 0.01))
                band_depth = max(band_depth, float(depth.max()))
            if has_afrr and (cpos[q] > 0 or cneg[q] > 0):    # 60 min energy reservation of the accepted aFRR MW
                res_s += int(np.sum((path < H_ENERGY * cpos[q] / eta_d - 0.01) |
                                    (path > E - H_ENERGY * cneg[q] * eta_c + 0.01)))       # deeper than 10 kWh
                # awarded MW the stored energy cannot back for H_ENERGY at each second (availability), in MWh
                unb_pos += float(np.mean(np.clip(cpos[q] - path * eta_d / H_ENERGY, 0.0, cpos[q]))) * 0.25
                unb_neg += float(np.mean(np.clip(cneg[q] - (E - path) / (eta_c * H_ENERGY), 0.0, cneg[q]))) * 0.25
                award_mwh += (cpos[q] + cneg[q]) * 0.25
            afrr_eur += (0.25 * act_pos[q] - short_pos) * pr_pos[q] + (0.25 * act_neg[q] - short_neg) * pr_neg[q]
            dis_stored += float(np.sum(np.clip(-de, 0, None)))
            thr += float(np.sum(np.abs(p_net)) * dt_s)
            e = float(path[-1])
            c0 += g_q * (rec_buy[q] if g_q > 0 else rec_sell[q])   # recovery at DA (default), ID-AEP or reBAP
            turnover += abs(g_q)
            max_gap = max(max_gap, abs(e - e_plan_ext[q + 1]))
        rows.append({"plan": plan, "day": day, "chain_start": chain_start, "start_gap_mwh": start_gap,
                     "end_gap_mwh": e - e_plan_ext[-1], "max_gap_mwh": max_gap, "c0_eur": c0,
                     "turnover_mwh": turnover, "throughput_mwh": thr, "discharge_stored_mwh": dis_stored,
                     "fcr_short_mwh": fcr_short, "da_short_mwh": da_short, "band_exit_s": band_s, "band_exit_10kwh_s": band_s10,
                     "band_depth_max_mwh": band_depth, "clamp_s": clamp_s,
                     "fcr_req_mwh": fcr_req, "fcr_on_s": fcr_on_s, "fcr_exit_eur": fcr_exit_eur,
                     "missing_s": missing, "mean_price": float(np.mean(price))})
        if has_afrr:
            rows[-1].update({"afrr_act_pos_mwh": float(np.sum(act_pos)) * 0.25,
                             "afrr_act_neg_mwh": float(np.sum(act_neg)) * 0.25, "afrr_energy_eur": afrr_eur,
                             "afrr_short_mwh": afrr_short, "afrr_reserve_exit_s": res_s,
                             "afrr_unbacked_pos_mwh": unb_pos, "afrr_unbacked_neg_mwh": unb_neg, "afrr_award_mwh": award_mwh,
                             "afrr_withheld_q": withheld, "afrr_withheld_mwh": withheld_mwh,
                             "afrr_pot_mwh": float(np.sum(pot_pos) + np.sum(pot_neg)) * 0.25})
        gq0 += n
        prev = day
    if state is not None:                      # state after the last day (open orders, carried withdrawals)
        state.clear()
        state.update(e=e, pending={k: v for k, v in pending.items() if k >= gq0},
                     plan_p={k: v for k, v in plan_p.items() if k >= gq0}, carried=dict(carried),
                     carried_day=carried_day, gq0=gq0, prev=prev)
    return rows


def replay_days(plan_files: list, start: dt.date | None = None, end: dt.date | None = None) -> list[dt.date]:
    """Days with frequency data within [start, end] on which every given plan exists."""
    from bess.input.frequency import FREQ_DIR
    days = sorted(dt.date.fromisoformat(p.stem) for p in (FREQ_DIR / "raw").glob("*.parquet"))
    common = None
    for f in plan_files:
        dm = set(pl.read_parquet(f, columns=["day"])["day"].unique().to_list())
        common = dm if common is None else common & dm
    lo = max(BIDS_START, start) if start else BIDS_START
    return [d for d in days if d in common and d >= lo and (end is None or d <= end)]


def replay_arm(job) -> pl.DataFrame:
    """One arm: (plan name, plan file, energy bid tier, activation path [+ recovery suffix], lead, days, profile
    [, activation series "qa" | "operational"])."""
    from bess.core.config import profile_battery, profile_config
    from bess.delivery.activation import Activation
    from bess.input.prices import load_market_data
    name, plan_file, tier, path, lead, days, profile, *opt = job
    v2, base = profile_config(profile)
    battery = profile_battery(v2)
    sched = pl.read_parquet(plan_file)
    act = Activation(tier, path, battery.eta_ch * battery.eta_dis, *opt)
    rows = replay_chain(name, lead, days, sched, load_market_data(base), battery, afrr=act)
    return pl.DataFrame(rows).with_columns(pl.lit(tier).alias("tier"), pl.lit(path).alias("path"),
                                           pl.lit(act.no_data_q).alias("no_data_quarters_total"))


def run_arms(jobs: list, n_procs: int) -> pl.DataFrame:
    from multiprocessing import get_context
    with get_context("spawn").Pool(max(1, min(n_procs, len(jobs)))) as pool:
        dfs = pool.map(replay_arm, jobs)
    return pl.concat(dfs, how="diagonal")
