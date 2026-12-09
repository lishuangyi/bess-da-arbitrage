"""Learned day-end value layer: fitted Q iteration (FQI) of the stored energy left at the end of each day, on top of
the MILP day plans of a model (two-market `learned`, three-market `fcr_share`).

Action: each delivery day D the layer chooses the day-end level j_D of the plan from LEVELS (MWh); day D is planned
by the model's MILP with start level j_{D-1} and its end fixed at j_D (grid plan g{i}_{j}: e_start_mwh = LEVELS[i],
end_levels = [LEVELS[j]]; the end level is kept in the post-award re-solve). First day: start 1.00 MWh.
Decision at the model's first gate for D (D-1 08:00 three-market, 09:00 two-market) from gate-time features only:
the planned start level, the calendar of D (weekday, month, German public holiday) and the means over D-8..D-2
(at least 5 of the 7 days) of the DA price mean, standard deviation and max-min spread, the German aFRR capacity
marginal price per direction and (three-market) the FCR price of the first tender; every window day is published
before the gate (DA d-1 13:00, capacity results on d-1; asserted).
Training data (reward cache, step `rl`): every grid plan replayed for one day from its planned start plus a start gap
in DELTAS (no orders carried over midnight), path and energy bid of the candidate; reward = day cash (ledger net
without the stored-energy term, k = 0) + (actual end - actual start stored energy) x mark x 0.95, mark = mean DA
price of the training days, so the rewards of a chain add up to the ledger's net. The cache omits overnight orders
and withdrawn bids; it is used for fitting only: the policy is scored by the model's continuous replay.
Q(features, L_i, delta_b, L_j): ExtraTrees (50 trees, min leaf 80, max_features 0.5), seeds 0, 1, 2 (three FQI
runs, decisions on the mean Q); 30 iterations, gamma 0.9, target r + gamma Q(s', pi(s')) on continuing chains only;
pi(s') = argmax_j' Q(f', L_j, 0, L_j') (decisions see only gate-time state: zero start gap). Ties: the level nearest
1.00 MWh, lower on equal distance.
Walk-forward: the policy of calendar year Y is fitted on labels from the first day to the last day of the month two
months before the month of Y's first gate (the quality-assured aFRR activation follows by the 20th working day of
the next month), i.e. to Y-1-10-31. A year without labels (the first) and any day with a missing feature or a
missing (infeasible) grid plan falls back to the end level 1.00 MWh (counted in rl/fit.json).
Origin: the pre-registered exploration explore/endvalue (branch explore/endvalue: PREREG.md, ADDENDUM_A.md, stage
1-4); adopted as the models' candidate by the project owner (2026-12-08) to show the RL layer, accepting a gap of
up to 20 EUR/day to the free-end MILP (results and README report the gap).
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from bess.core.config import REPO_ROOT

LEVELS = np.asarray([0.15, 0.30, 0.60, 1.00, 1.40, 1.70, 1.85])
CENTS = np.round(LEVELS * 100).astype(int)
DELTAS = np.asarray([-0.6, -0.3, 0.0, 0.3, 0.6])
J100, B0 = 3, 2
GAMMA, ITERS, SEEDS = 0.9, 30, (0, 1, 2)
TREES = dict(n_estimators=50, min_samples_leaf=80, max_features=0.5)
WIN, MIN_DAYS = (2, 8), 5
FEATS = ["weekday", "month", "holiday", "da_mean", "da_std", "da_spread", "afrr_pos", "afrr_neg", "fcr"]
PUB = {"da": dt.timedelta(hours=-11), "afrr": dt.timedelta(0), "fcr": dt.timedelta(0)}
TIER = "sv75_0.3"
PLAN = "rl_fqi"


def gname(i: int, j: int) -> str:
    return f"g{i}_{j}"


def label_cut(year: int) -> dt.date:
    """Last label day for the policy of calendar year `year` (first gate on Dec 31 of the year before)."""
    return dt.date(year - 1, 10, 31)


def gate(fcr: bool, D: dt.date) -> dt.datetime:
    return dt.datetime.combine(D - dt.timedelta(days=1), dt.time(8 if fcr else 9))


# ------------------------------------------------------------------------------------------------ features
def _day_means(df: pl.DataFrame, col: str) -> dict:
    """Mean of `col` per day, bit-reproducible: exact sums over the values in sorted order (a parallel group_by
    mean may differ in the last bit between runs, and the fitted Q policy is sensitive to it)."""
    out = {}
    for (d,), g in df.select("day", col).drop_nulls().sort("day", col).group_by(["day"], maintain_order=True):
        v = g[col].to_list()
        out[d] = math.fsum(v) / len(v)
    return out


def features(cfg: dict, fcr: bool, start: dt.date, end: dt.date) -> pl.DataFrame:
    import holidays
    from bess.core.config import profile_config
    from bess.input.prices import load_market_data
    _, base = profile_config(cfg["profile"])
    data = load_market_data(base)
    de_h = holidays.country_holidays("DE", years=range(start.year - 1, end.year + 1))
    da, d = {}, start - dt.timedelta(days=WIN[1] + 1)
    while d <= end:
        p = data.series("quarterhour" if d >= dt.date(2025, 10, 1) else "hour").day_prices(d)
        if len(p) and np.isfinite(p).all():
            da[d] = (float(p.mean()), float(p.std()), float(p.max() - p.min()))
        d += dt.timedelta(days=1)
    cap = pl.read_parquet(REPO_ROOT / "data" / "afrr" / "afrr_capacity_de.parquet")
    ap = _day_means(cap.filter(pl.col("direction") == "POS"), "marginal")
    an = _day_means(cap.filter(pl.col("direction") == "NEG"), "marginal")
    fc = pl.read_parquet(REPO_ROOT / "data" / "fcr" / "fcr_capacity_de.parquet").filter(pl.col("tender") == 1)
    fp = _day_means(fc, "price_eur_mw")

    def win(src, D, f=lambda x: x):
        v = [f(src[D - dt.timedelta(days=k)]) for k in range(WIN[0], WIN[1] + 1) if D - dt.timedelta(days=k) in src]
        return math.fsum(v) / len(v) if len(v) >= MIN_DAYS else None

    rows, D = [], start
    while D <= end:
        last = D - dt.timedelta(days=WIN[0])
        for src, lag in PUB.items():
            if dt.datetime.combine(last, dt.time(0)) + lag > gate(fcr, D):
                raise SystemExit(f"{src} of {last} is published after the gate of {D}")
        rows.append({"day": D, "weekday": D.weekday(), "month": D.month, "holiday": int(D in de_h),
                     "da_mean": win(da, D, lambda x: x[0]), "da_std": win(da, D, lambda x: x[1]),
                     "da_spread": win(da, D, lambda x: x[2]), "afrr_pos": win(ap, D), "afrr_neg": win(an, D),
                     "fcr": win(fp, D) if fcr else 0.0})
        D += dt.timedelta(days=1)
    return pl.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ grid and cache
def grid(base: dict, cfg: dict, gdir: Path) -> None:
    from bess.core import calendar as cal
    from bess.planning import run_plans
    specs = {gname(i, j): dict(base, e_start_mwh=float(LEVELS[i]), end_levels=[float(LEVELS[j])])
             for i in range(len(LEVELS)) for j in range(len(LEVELS))}
    run_plans(specs, cfg["profile"], cal.to_date(cfg["start"]), cal.to_date(cfg["end"]), gdir, cfg.get("n_procs", 6))


def _cache_days(job) -> pl.DataFrame:
    gdir, days, profile, path, lead = job
    from bess.core.config import profile_battery, profile_config
    from bess.delivery.activation import Activation
    from bess.delivery.replay import replay_chain
    from bess.input.prices import load_market_data
    v2, base = profile_config(profile)
    battery = profile_battery(v2)
    data = load_market_data(base)
    act = Activation(TIER, path, battery.eta_ch * battery.eta_dis)
    plans = {(i, j): pl.read_parquet(Path(gdir) / f"{gname(i, j)}.parquet").filter(pl.col("day").is_in(days))
             for i in range(len(LEVELS)) for j in range(len(LEVELS))}
    rows = []
    for d in days:
        for (i, j), P in plans.items():
            sd = P.filter(pl.col("day") == d)
            for b, delta in enumerate(DELTAS):
                for r in replay_chain(gname(i, j), lead, [d], sd, data, battery, afrr=act, e0_gap=float(delta)):
                    rows.append({**r, "i": i, "j": j, "b": b})
    return pl.DataFrame(rows)


def cache(cfg: dict, gdir: Path, start: dt.date, end: dt.date) -> pl.DataFrame:
    """One-day replays of every grid plan from every start gap, days start..end (replayable for every grid plan)."""
    from multiprocessing import get_context
    from bess.delivery.ledger import ledger, net
    n = cfg.get("n_procs", 6)
    days = scored_days([gdir / f"{gname(i, j)}.parquet" for i in range(len(LEVELS)) for j in range(len(LEVELS))],
                       start, end)
    chunks = [c for c in (days[k::n * 4] for k in range(n * 4)) if c]
    path = cfg["paths"][0]
    print(f"rl cache: {len(days)} days x {len(LEVELS) ** 2} plans x {len(DELTAS)} start gaps", flush=True)
    with get_context("spawn").Pool(n) as pool:
        R = pl.concat(pool.map(_cache_days, [(str(gdir), c, cfg["profile"], path, cfg.get("lead", 2)) for c in chunks]),
                      how="diagonal")
    R = R.with_columns(pl.lit(TIER).alias("tier"), pl.lit(path).alias("path"))
    N = net(ledger(R, gdir, 0.0), k=0.0)                  # cash: net without the stored-energy term (mark-free)
    C = N.select("day", "i", "j", "b", "end_gap_mwh", "mean_price",
                 (pl.col("net_eur") - pl.col("inv_eur")).alias("cash"))
    if C.select("day", "i", "j", "b").n_unique() != C.height:
        raise SystemExit("rl cache: duplicate (day, i, j, start gap)")
    full = C.group_by("day").len().filter(pl.col("len") == len(LEVELS) ** 2 * len(DELTAS)).height
    if full != len(days) or C["day"].n_unique() != len(days):
        raise SystemExit(f"rl cache incomplete: {full} of {len(days)} days with every (i, j, start gap)")
    return C.sort("day", "i", "j", "b")


def scored_days(files: list, start: dt.date, end: dt.date) -> list:
    """Days every file plans that the replay scores (its own skip rules: at most MAX_MISSING_S missing frequency
    seconds, a full day of seconds)."""
    from bess.delivery.replay import MAX_MISSING_S, day_activation, replay_days
    nq = dict(pl.read_parquet(files[0], columns=["day"]).group_by("day").len().rows())
    out = []
    for d in replay_days(files, start, end):
        act = day_activation(d)
        if act is not None and act[1] <= MAX_MISSING_S and act[0].size == nq[d] * 900:
            out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ FQI
def transitions(C: pl.DataFrame, F: pl.DataFrame, cut: dt.date) -> dict:
    C = C.filter(pl.col("day") <= cut).join(F, on="day", how="inner").drop_nulls(FEATS).sort("day", "i", "j", "b")
    if C.height == 0:
        return {"n": 0}
    pr = C.unique("day").sort("day")["mean_price"].to_list()
    mark = math.fsum(pr) / len(pr)
    inv = mark * 0.95
    i, b, j = C["i"].to_numpy(), C["b"].to_numpy(), C["j"].to_numpy()
    e0, e1 = LEVELS[i] + DELTAS[b], LEVELS[j] + C["end_gap_mwh"].to_numpy()
    r = C["cash"].to_numpy() + (np.clip(e1, 0, None) - np.clip(e0, 0, 2.0)) * inv
    bn = np.abs(C["end_gap_mwh"].to_numpy()[:, None] - DELTAS[None, :]).argmin(axis=1)
    days = C["day"].to_list()
    dset, one = set(days), dt.timedelta(days=1)
    cont = np.array([(d + one) in dset for d in days])
    X = np.column_stack([C.select(FEATS).to_numpy().astype(float), LEVELS[i], DELTAS[b], LEVELS[j]])
    fidx = {d: k for k, d in enumerate(sorted(dset))}
    Fm = F.filter(pl.col("day").is_in(sorted(dset))).sort("day").select(FEATS).to_numpy().astype(float)
    return dict(X=X, r=r, j=j, bn=bn, cont=cont, nxt_day=np.array([fidx.get(d + one, -1) for d in days]), Fm=Fm,
                n=len(r), mark=mark, days=len(dset))


def _fit(X, y, seed):
    from sklearn.ensemble import ExtraTreesRegressor
    mdl = ExtraTreesRegressor(random_state=seed, n_jobs=-1, **TREES).fit(X, y)
    mdl.n_jobs = 1                                   # sequential prediction: deterministic sums
    return mdl


def q_all(models, f: np.ndarray, li: np.ndarray, db: np.ndarray) -> np.ndarray:
    n = len(li)
    out = np.zeros((n, len(LEVELS)))
    for jj, Lj in enumerate(LEVELS):
        Xj = np.column_stack([f, li, db, np.full(n, Lj)])
        out[:, jj] = np.mean([m.predict(Xj) for m in models], axis=0)
    return out


def greedy(q: np.ndarray) -> np.ndarray:
    pref = np.lexsort((CENTS, np.abs(CENTS - 100)))
    return pref[np.argmax(np.round(q, 9)[:, pref], axis=1)]


def fit_fqi(T: dict, gamma: float = GAMMA, iters: int = ITERS) -> list:
    models = []
    for seed in SEEDS:
        mdl = _fit(T["X"], T["r"], seed)
        for _ in range(iters if gamma > 0 and T["cont"].any() else 0):
            c = T["cont"]
            li, f = LEVELS[T["j"][c]], T["Fm"][T["nxt_day"][c]]
            a = greedy(q_all([mdl], f, li, np.zeros(len(li))))
            y = T["r"].copy()
            y[c] += gamma * mdl.predict(np.column_stack([f, li, DELTAS[T["bn"][c]], LEVELS[a]]))
            mdl = _fit(T["X"], y, seed)
        models.append(mdl)
    return models


# ------------------------------------------------------------------------------------------------ policy and plan
def policy_path(models_by_year: dict, F: pl.DataFrame, gdir: Path) -> tuple[list, dict]:
    G = {(i, j): set(pl.read_parquet(gdir / f"{gname(i, j)}_daily.parquet", columns=["day"])["day"].to_list())
         for i in range(len(LEVELS)) for j in range(len(LEVELS))}
    plan_days = G[(J100, J100)]
    path, i = [], J100
    fb = {"no_model": 0, "feature": 0, "infeasible": 0}
    for row in F.sort("day").iter_rows(named=True):
        d, f = row["day"], [row[c] for c in FEATS]
        models = models_by_year.get(d.year)
        if not models:
            j = J100
            fb["no_model"] += d in plan_days
        elif any(v is None for v in f):
            j = J100
            fb["feature"] += d in plan_days
        else:
            j = int(greedy(q_all(models, np.asarray([f], float), np.asarray([LEVELS[i]]), np.zeros(1)))[0])
            if d in plan_days and d not in G[(i, j)]:
                j = J100
                fb["infeasible"] += 1
        path.append((d, j))
        i = j
    return path, fb


def _eta_dis(cfg: dict) -> float:
    from bess.core.config import profile_battery, profile_config
    return profile_battery(profile_config(cfg["profile"])[0]).eta_dis


def assemble(path: list, gdir: Path, plans_dir: Path, name: str = PLAN, eta_dis: float | None = None) -> None:
    from bess.core.files import atomic_write
    plan_days = set(pl.read_parquet(gdir / f"{gname(J100, J100)}_daily.parquet", columns=["day"])["day"].to_list())
    cq, cd, q, dly, i = {}, {}, [], [], J100
    for d, j in path:
        if d in plan_days:
            key = gname(i, j)
            if key not in cq:
                cq[key] = pl.read_parquet(gdir / f"{key}.parquet")
                cd[key] = pl.read_parquet(gdir / f"{key}_daily.parquet")
            a = cq[key].filter(pl.col("day") == d)
            if a.height == 0:
                raise SystemExit(f"no grid plan {key} on {d}")
            q.append(a)
            dly.append(cd[key].filter(pl.col("day") == d).with_columns(pl.lit(name).alias("plan")))
        i = j
    Q = pl.concat(q)
    D = pl.concat(dly, how="diagonal").sort("day")
    D = D.with_columns((pl.col("day").diff().dt.total_days().fill_null(99) != 1).alias("chain_start"))
    D = chain_terminal(D, eta_dis)
    atomic_write(plans_dir / f"{name}.parquet", Q.write_parquet)
    atomic_write(plans_dir / f"{name}_daily.parquet", D.write_parquet)


def chain_terminal(D: pl.DataFrame, eta_dis: float | None = None) -> pl.DataFrame:
    """terminal_adj_eur / total_adj_eur of the assembled chain, as bess.planning writes them for a planned chain:
    energy left at a chain end minus the energy at the chain start, at the mean price x eta_dis."""
    if eta_dis is None:
        from bess.core.config import profile_battery, profile_config
        eta_dis = profile_battery(profile_config("isea.yaml")[0]).eta_dis
    p_bar = float(D["mean_price"].mean())
    nxt = D["chain_start"].shift(-1, fill_value=True).to_numpy()
    e0 = D.with_columns(pl.when(pl.col("chain_start")).then(pl.col("e_start_mwh")).forward_fill().alias("e0"))["e0"]
    term = np.where(nxt, (D["e_end_mwh"] - e0).to_numpy() * p_bar * eta_dis, 0.0)
    return D.with_columns(pl.Series("terminal_adj_eur", term)).with_columns(
        (pl.col("da_eur") + pl.col("fcr_eur") + pl.col("afrr_eur") + pl.col("terminal_adj_eur")).alias("total_adj_eur"))


def run(cfg: dict, base: dict, fcr: bool) -> None:
    """Step `rl` of a model: grid plans, reward cache, walk-forward FQI per calendar year, the plan rl_fqi."""
    import joblib
    from bess.core import calendar as cal
    from bess.core.files import atomic_write
    start, end = cal.to_date(cfg["start"]), cal.to_date(cfg["end"])
    import shutil
    rd = cfg["results"] / "rl"
    shutil.rmtree(rd, ignore_errors=True)            # no artifact of an earlier run survives
    gdir = rd / "grid"
    gdir.mkdir(parents=True, exist_ok=True)
    grid(base, cfg, gdir)
    years = list(range(start.year, end.year + 1))
    cut_last = min(label_cut(years[-1]), end)
    if cut_last >= start:
        C = cache(cfg, gdir, start, cut_last)
        atomic_write(rd / "cache.parquet", C.write_parquet)
    else:                                            # no label before any gate of the period: fallback throughout
        C = None
    F = features(cfg, fcr, start, end)
    atomic_write(rd / "features.parquet", F.write_parquet)
    models, info = {}, {}
    for y in years:
        cut = label_cut(y)
        T = transitions(C, F, cut) if C is not None and cut >= start else None
        if T is None or T["n"] == 0:
            info[y] = {"labels": None}
            continue
        models[y] = fit_fqi(T)
        atomic_write(rd / f"fqi_{y}.joblib", lambda t, m=models[y]: joblib.dump(m, t))
        info[y] = {"label_cut": str(cut), "label_days": T["days"], "rows": T["n"], "mark": T["mark"]}
        print(f"rl fit {y}: labels to {cut}, {T['days']} days, {T['n']} rows", flush=True)
    path, fb = policy_path(models, F, gdir)
    assemble(path, gdir, cfg["plans_dir"], eta_dis=_eta_dis(cfg))
    acts = pl.DataFrame({"day": [d for d, _ in path], "end_level_mwh": [float(LEVELS[j]) for _, j in path]})
    atomic_write(rd / "actions.parquet", acts.write_parquet)
    by_year = acts.group_by(pl.col("day").dt.year().alias("year"), "end_level_mwh").len().sort("year", "end_level_mwh")
    out = {"fits": {str(k): v for k, v in info.items()}, "fallbacks": fb,
           "actions": [dict(r) for r in by_year.iter_rows(named=True)]}
    atomic_write(rd / "fit.json", lambda t: t.write_text(json.dumps(out, indent=1, default=str) + "\n"))
    print(f"rl: fallbacks {fb}", flush=True)
