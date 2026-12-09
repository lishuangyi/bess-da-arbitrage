"""Steps shared by the two-market and the three-market model: plan, replay, ledger and paired evaluation.

A model (bess.models.two_market, bess.models.three_market) is a set of named plans (bess.planning spec), the replayed
arms (plan x aFRR energy bid), one candidate arm and its controls. Its run settings come from configs/<model>.yaml:
  profile       battery, price data and forecaster (configs/isea.yaml: ISEA index battery, 1 MW / 2 MWh)
  start, end    delivery days planned (inclusive)
  bids          learned aFRR capacity bids (bess.bidding.capacity)
  results_dir   plans/, replay.parquet, summary.csv, paired.csv, maxt.csv
  paths         activation path + recovery price of the replay; the first is primary
  lead          recovery order lead time in quarter hours
  n_procs       parallel processes (each plan / arm is one process)
  fcr_margin_h  (FCR models) planning margin added to the PQ FCR energy band at both ends, hours x P_VL
Every step records in <results>/run.json (provenance) its settings, the code commit, the SHA-256 of the upstream
artifacts it read (learned bids, price forecaster, the content of the run records of the models it reads:
settings and output hashes, not the step times), of every file of the
results directory after the step, and the replayed days per path. `all` starts without a record (a failed run leaves
none) and every output file is replaced atomically. A model that reads another model's results checks that record
(`external_settings`): same profile, lead and primary path, plans and replay made under the recorded upstream
(`all`, or `plan` and `replay` since the last change of settings or upstream), every result file unchanged, enough days.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from bess.core import calendar as cal
from bess.core.config import REPO_ROOT, load_yaml
from bess.core.files import atomic_write, sha256

HURDLE_EUR_DAY = 5.0                 # the candidate must beat each control by at least this much per day (primary)
PENALTY_K = (0.0, 1.0)               # availability penalty scenarios of the ledger reported in the paired table
# development and validation periods of the simultaneous check (train 2022-25 / validation 2026); "all" = both
CHECK_SEGMENTS = [("all", dt.date(1900, 1, 1), dt.date(2100, 1, 1)),
                  ("dev", dt.date(2023, 1, 1), dt.date(2025, 12, 31)),
                  ("val", dt.date(2026, 1, 1), dt.date(2026, 12, 31))]


@dataclass
class Model:
    name: str
    plans: dict                       # plan name -> spec (bess.planning.run_plan)
    arms: list                        # (plan, energy bid) replayed on every path
    candidate: str                    # "plan|energy bid"
    controls: list                    # "plan|energy bid" of this model
    inputs: dict = field(default_factory=dict)     # label -> (model, "plan|energy bid"): technical inputs read from
                                                   # another model's results (never a control: each model is judged
                                                   # only against its own controls)
    summary: str = ""                 # one-line description (command-line help)
    base_candidate: str = ""          # the MILP arm under the RL layer (free day end): the candidate of a run with
                                      # `rl: false` (e.g. the FCR margin sweep), whose controls are the others
    data_inputs: list = field(default_factory=list)  # input files (repo-relative) hashed into the run record

    @property
    def requires(self) -> list:
        """Models whose results this model reads (run before it)."""
        return sorted({m for m, _ in self.inputs.values()})


RL_PLAN = "rl_fqi"                   # plan of the learned day-end value layer (bess.rl.value_layer)


def effective(model: Model, cfg: dict) -> Model:
    """The model as run with these settings: without the RL layer (`rl: false`) its arms lose rl_fqi and the base
    MILP arm is the candidate."""
    from dataclasses import replace
    if cfg.get("rl", True):
        return model
    return replace(model, arms=[a for a in model.arms if a[0] != RL_PLAN], candidate=model.base_candidate,
                   controls=[c for c in model.controls if c != model.base_candidate])


def settings(model: Model, config: str | None = None, **override) -> dict:
    cfg = {**load_yaml(config or f"{model.name}.yaml"), **override}
    cfg["results"] = (REPO_ROOT / cfg["results_dir"]).resolve()
    cfg["plans_dir"] = cfg["results"] / "plans"
    return cfg


def record(cfg: dict) -> dict:
    """The run settings that determine the results (JSON-serialisable; paths and process count left out)."""
    return {k: (str(v) if isinstance(v, (dt.date, Path)) else v) for k, v in sorted(cfg.items())
            if k not in ("results", "plans_dir", "n_procs") and not k.endswith("_config")}


def git_state() -> dict:
    """Commit of the working tree and whether the code (src, configs, lock, Makefile) differs from it."""
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    dirty = run("status", "--porcelain", "--", "src", "configs", "uv.lock", "pyproject.toml", "Makefile")
    return {"commit": run("rev-parse", "HEAD"), "code_dirty": bool(dirty) if dirty is not None else None}


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def upstream(model: Model, cfg: dict) -> dict:
    """SHA-256 of what the model's results are computed from besides the input data: learned bids, price forecaster
    and the run records of the models it reads."""
    from bess.core.config import forecaster_path, profile_config
    out = {}
    bids = REPO_ROOT / cfg["bids"]
    if bids.exists():
        out[_rel(bids)] = sha256(bids)
    fc = forecaster_path(profile_config(cfg["profile"])[0])
    if fc.exists():
        out[_rel(fc)] = sha256(fc)
    for f in model.data_inputs:
        p = REPO_ROOT / f
        out[f] = sha256(p) if p.exists() else "missing"
    for other in model.requires:
        run = read_run(settings(_registry()[other], cfg.get(f"{other}_config"))["results"])
        if run is not None:
            out[f"{other}:run"] = run_content(run)
    return dict(sorted(out.items()))


def run_content(run: dict) -> str:
    """SHA-256 of what a run record says about the results (model, settings, upstream, output hashes), without the
    step times: re-running a step that writes the same files keeps it."""
    keep = {k: run.get(k) for k in ("model", "settings", "upstream", "outputs")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def outputs(cfg: dict) -> dict:
    """SHA-256 of every file of the results directory (run.json excepted), keyed by the path in it."""
    res = cfg["results"]
    return {str(p.relative_to(res)): sha256(p) for p in sorted(res.rglob("*"))
            if p.is_file() and p.name != "run.json" and not p.name.startswith(".")}


def replayed_days(cfg: dict) -> dict:
    """Per path: days replayed for every arm (first, last, count of the days common to the arms)."""
    f = cfg["results"] / "replay.parquet"
    if not f.exists():
        return {}
    rep = pl.read_parquet(f, columns=["plan", "tier", "path", "day"])
    out = {}
    for (path,), g in sorted(rep.group_by(["path"]), key=lambda x: x[0]):
        n_arms = g.select("plan", "tier").unique().height
        days = g.group_by("day").agg(pl.len().alias("n")).filter(pl.col("n") == n_arms)["day"].sort()
        out[path] = {"first": str(days.min()), "last": str(days.max()), "days": days.len(), "arms": n_arms}
    return out


def write_run(cfg: dict, model: Model, step: str) -> None:
    """<results>/run.json: settings of the results, the steps run with them (reset when the settings or the upstream
    artifacts change), the result files and replayed days after the last step. Only a run of every step (`all`)
    vouches for the results as a whole: a single step run afterwards removes `all` from the steps, since it may
    rewrite some files from inputs the others were not computed from."""
    f = cfg["results"] / "run.json"
    rec, up = record(cfg), upstream(model, cfg)
    old = json.loads(f.read_text()) if f.exists() else {}
    same = old.get("model") == model.name and old.get("settings") == rec and old.get("upstream") == up
    steps = {} if step == "all" or not same else {k: v for k, v in old.get("steps", {}).items() if k != "all"}
    steps[step] = {**git_state(), "finished": dt.datetime.now().isoformat(timespec="seconds")}
    run = {"model": model.name, "settings": rec, "upstream": up, "steps": steps, "replayed": replayed_days(cfg),
           "outputs": outputs(cfg)}
    atomic_write(f, lambda t: t.write_text(json.dumps(run, indent=2) + "\n"))


def _registry() -> dict:
    from bess.models import registry
    return registry()


def read_run(results: Path) -> dict | None:
    f = Path(results) / "run.json"
    return json.loads(f.read_text()) if f.exists() else None


def external_settings(cfg: dict, name: str) -> dict:
    """Run settings of another model whose results this model reads (configs/<name>.yaml, or the file named by
    `<name>_config` in this model's config), checked for the same profile and primary path and an existing replay."""
    other = settings(_registry()[name], cfg.get(f"{name}_config"))
    for key in ("profile", "lead"):
        if other.get(key) != cfg.get(key):
            raise SystemExit(f"{name} results use {key} {other.get(key)!r}, this model {cfg.get(key)!r}")
    missing = [p for p in cfg["paths"] if p not in other["paths"]]
    if other["paths"][0] != cfg["paths"][0] or missing:
        raise SystemExit(f"{name} paths {other['paths']} do not start with / contain this model's {cfg['paths']}")
    if not (other["results"] / "replay.parquet").exists():
        raise SystemExit(f"{name} replay missing: {other['results'] / 'replay.parquet'} (python -m bess "
                         f"{name.replace('_', '-')} all)")
    run = read_run(other["results"])
    rerun = f"; rerun python -m bess {name.replace('_', '-')} all"
    if (run is None or run.get("model") != name or run.get("settings") != record(other)
            or "all" not in run.get("steps", {})):     # only a full run vouches for plans, replay and settlement
        raise SystemExit(f"{name} results in {other['results']} were not computed by a full run with its current "
                         f"settings ({other['results'] / 'run.json'}){rerun}")
    if cal.to_date(other["start"]) > cal.to_date(cfg["start"]) or cal.to_date(other["end"]) < cal.to_date(cfg["end"]):
        raise SystemExit(f"{name} results cover {other['start']}..{other['end']}, this model needs "
                         f"{cfg['start']}..{cfg['end']}")
    if run.get("upstream") != upstream(_registry()[name], other):
        raise SystemExit(f"{name} results were computed from other learned bids / forecaster / model results than "
                         f"those present now{rerun}")
    if run.get("outputs") != outputs(other):                  # plans, daily settlement, replay, tables
        changed = sorted(set(run.get("outputs", {}).items()) ^ set(outputs(other).items()))
        raise SystemExit(f"{name} results in {other['results']} differ from its run record "
                         f"({', '.join(sorted({f for f, _ in changed})[:5])}){rerun}")
    return other


def plan_specs(model: Model, cfg: dict, names: list[str]) -> dict:
    """Specs with the configured paths filled in (learned bids file)."""
    out = {}
    for n in names:
        spec = dict(model.plans[n])
        if spec["bid"] == "learned":
            spec["bids_file"] = str(REPO_ROOT / cfg["bids"])
            if not Path(spec["bids_file"]).exists():
                raise SystemExit(f"learned bids missing: {spec['bids_file']} (python -m bess bids walkforward)")
        if spec.get("fcr") is not None:
            spec["fcr_margin_h"] = float(cfg.get("fcr_margin_h", 0.0))
        out[n] = spec
    return out


def plan(model: Model, cfg: dict, names: list[str], extra: dict | None = None) -> None:
    from bess.planning import run_plans
    specs = plan_specs(model, cfg, names)
    for n, kv in (extra or {}).items():
        specs[n].update(kv)
    run_plans(specs, cfg["profile"], cal.to_date(cfg["start"]), cal.to_date(cfg["end"]), cfg["plans_dir"],
              cfg.get("n_procs", 6))


def replay(model: Model, cfg: dict, arms: list | None = None, paths: list | None = None, merge: bool = True) -> None:
    """Replay arms x paths on the days with frequency data within [start, end] on which every replayed plan exists;
    rows merged into <results>/replay.parquet (the evaluation then uses the days common to all arms)."""
    from bess.delivery.replay import replay_days, run_arms
    arms = arms or model.arms
    paths = paths or cfg["paths"]
    plans_dir = cfg["plans_dir"]
    files = [plans_dir / f"{p}.parquet" for p in sorted({p for p, _ in arms})]
    days = replay_days(files, cal.to_date(cfg["start"]), cal.to_date(cfg["end"]))
    print(f"replay {len(days)} days {days[0]}..{days[-1]}: {len(arms)} arms x {len(paths)} paths", flush=True)
    jobs = [(p, plans_dir / f"{p}.parquet", tier, path, cfg.get("lead", 2), days, cfg["profile"])
            for p, tier in arms for path in paths]
    new = run_arms(jobs, cfg.get("n_procs", 6))
    out = cfg["results"] / "replay.parquet"
    if merge and out.exists():
        old = pl.read_parquet(out)
        keys = new.select("plan", "tier", "path").unique()
        old = old.join(keys, on=["plan", "tier", "path"], how="anti")
        new = pl.concat([old, new], how="diagonal")
    new = new.sort("plan", "tier", "path", "day")
    atomic_write(out, new.write_parquet)
    print(f"  {out}: {new.select('plan', 'tier', 'path').unique().height} arms", flush=True)


def daily_net(cfg: dict, k: float = 0.0, mark: float | None = None) -> pl.DataFrame:
    """Daily ledger rows per arm and path with net_eur (bess.delivery.ledger)."""
    from bess.delivery.ledger import ledger, net
    dd = pl.read_parquet(cfg["results"] / "replay.parquet")
    return net(ledger(dd, cfg["plans_dir"], mark), k=k)


def wide(model: Model, cfg: dict, path: str, k: float) -> pl.DataFrame:
    """Days x arms of this model on their common days; one price mark of the stored energy for all of them (this
    model's replayed days)."""
    from bess.delivery.ledger import mark_of
    mark = mark_of(pl.read_parquet(cfg["results"] / "replay.parquet", columns=["day", "mean_price"]))
    W = daily_net(cfg, k, mark).filter(pl.col("path") == path).pivot(on="arm", index="day", values="net_eur")
    return W.drop_nulls().sort("day")


def delivery_metrics(cfg: dict) -> pl.DataFrame:
    """Per arm and path: shortfalls and FCR band exits of the replay (reported, not charged in the ledger)."""
    dd = pl.read_parquet(cfg["results"] / "replay.parquet")
    on = pl.col("fcr_on_s").sum()
    return dd.group_by("plan", "tier", "path").agg(
        pl.len().alias("days"),
        (pl.col("fcr_short_mwh").sum() / pl.len() * 1000).alias("fcr_short_kwh_day"),
        (pl.col("afrr_short_mwh").fill_null(0.0).sum() / pl.len() * 1000).alias("afrr_short_kwh_day"),
        (pl.col("da_short_mwh").sum() / pl.len() * 1000).alias("da_short_kwh_day"),
        pl.when(on > 0).then(pl.col("band_exit_s").sum() / on * 100).alias("fcr_band_exit_pct_of_fcr_s"),
        pl.when(on > 0).then(pl.col("band_exit_10kwh_s").sum() / on * 100).alias("fcr_band_exit_10kwh_pct"),
        (pl.col("turnover_mwh").sum() / pl.len()).alias("recovery_mwh_day"),
    ).with_columns(pl.concat_str("plan", "tier", separator="|").alias("arm")).sort("path", "arm")


def evaluate(model: Model, cfg: dict, draws: int = 5000) -> None:
    from bess.evaluation import SEGMENTS, maxt, paired
    res = cfg["results"]
    controls = model.controls
    summ, pair = [], []
    for path in cfg["paths"]:
        for k in PENALTY_K:
            W = wide(model, cfg, path, k)
            for a in [c for c in W.columns if c != "day"]:
                r = {"path": path, "k": k, "arm": a, "days": W.height, "mean_eur_day": float(W[a].mean())}
                for seg, lo, hi in SEGMENTS:
                    r[seg] = W.filter(pl.col("day").is_between(lo, hi))[a].mean()
                summ.append(r)
            for c in controls:
                pair += [{"path": path, "k": k, **x} for x in paired(W, model.candidate, c)]
    P = pl.DataFrame(pair)
    S = (pl.DataFrame(summ).join(delivery_metrics(cfg).drop("plan", "tier", "days"), on=["arm", "path"], how="left")
         .sort("path", "k", "arm"))              # fixed row order: the file hash depends only on the values
    atomic_write(res / "summary.csv", lambda t: S.write_csv(t, float_precision=2))
    atomic_write(res / "paired.csv", lambda t: P.write_csv(t, float_precision=2))
    # simultaneous check of the candidate against every control: primary path, k = 0; all days, development
    # (2023-25) and validation (2026) separately
    W = wide(model, cfg, cfg["paths"][0], 0.0)
    ms = []
    for seg, lo, hi in CHECK_SEGMENTS:
        w = W.filter(pl.col("day").is_between(lo, hi))
        if w.height < 28:
            continue
        D = np.column_stack([(w[model.candidate] - w[c]).to_numpy() for c in controls])
        ms.append(maxt(D, controls, draws=draws).with_columns(pl.lit(seg).alias("segment")))
    if not ms:                                   # fewer than 28 scored days (smoke runs): no simultaneous check
        print(f"maxt: only {W.height} common days, no simultaneous check", flush=True)
        (res / "maxt.csv").unlink(missing_ok=True)
        with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=220, float_precision=1):
            print(S.filter(pl.col("k") == 0))
        return
    M = pl.concat(ms).with_columns(
        ((pl.col("mean") >= HURDLE_EUR_DAY) & (pl.col("lb_adjusted") > 0)).alias("passes"))
    M = M.rename({"arm": "control"}).with_columns(pl.lit(model.candidate).alias("candidate"),
                                                  pl.lit(cfg["paths"][0]).alias("path"), pl.lit(0.0).alias("k"))
    atomic_write(res / "maxt.csv", lambda t: M.write_csv(t, float_precision=3))
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=220, float_precision=1):
        print(S.filter(pl.col("k") == 0))
        print(P.filter(pl.col("segment") == "all"))
        print(M)


def cli(model: Model, argv: list[str] | None, steps: dict, extra: list | None = None) -> None:
    """Sub-commands of a model: the shared ones plus the model's own `steps` (name -> (help, fn(cfg, args)))."""
    import importlib
    doc = importlib.import_module(f"bess.models.{model.name}").__doc__
    ap = argparse.ArgumentParser(prog=f"python -m bess {model.name.replace('_', '-')}", description=doc,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="steps:\n" + "\n".join(f"  {k:<18}{v[0]}" for k, v in steps.items()))
    ap.add_argument("step", choices=list(steps), metavar="step")
    ap.add_argument("--config", default=None, help=f"run settings (default configs/{model.name}.yaml)")
    ap.add_argument("--plans", default=None, help="comma-separated plan names (plan step; default: all)")
    ap.add_argument("--start", default=None, help="override the first delivery day")
    ap.add_argument("--end", default=None, help="override the last delivery day")
    ap.add_argument("--results", default=None, help="override the results directory")
    ap.add_argument("--n-procs", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a setting of the config (YAML value), e.g. --set fcr_margin_h=0.125 "
                         "--set 'paths=[mid_bid_rid]'")
    for a, kw in extra or []:
        ap.add_argument(*a, **kw)
    args = ap.parse_args(argv)
    if args.plans and args.step != "plan":
        raise SystemExit(f"--plans is an option of the step plan, not {args.step!r}")
    over = {k: getattr(args, k) for k in ("start", "end", "n_procs") if getattr(args, k) is not None}
    if args.results:
        over["results_dir"] = args.results
    over.update(parse_set(args.set))
    cfg = settings(model, args.config, **over)
    cfg["results"].mkdir(parents=True, exist_ok=True)
    if args.step == "all":                       # a run of every step: no record of an earlier run survives a failure
        (cfg["results"] / "run.json").unlink(missing_ok=True)
    t0 = dt.datetime.now()
    steps[args.step][1](cfg, args)
    if len(steps[args.step]) < 3 or steps[args.step][2]:     # (help, fn[, records]): records=False for read-only steps
        write_run(cfg, model, args.step)
    print(f"{model.name} {args.step} done in {(dt.datetime.now() - t0).total_seconds():.0f} s", flush=True)


def parse_set(items: list[str]) -> dict:
    import yaml
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--set needs KEY=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out
