"""Unified command line: `python -m bess <command> [<sub-command>] [options]` (or the `bess` console script).

Every command is a `main(argv)` function in the module that owns it, imported only when the command runs; the same
options as before are accepted (`python -m bess <command> --help` lists them). Pipelines chain commands in the
order of the Makefile targets.

Models: `python -m bess run --model <name> <step> [options]` runs a step of one model; `python -m bess models` lists
them. The model commands (`two-market`, `three-market`, ...) and the `models` pipeline are generated from the model
registry (bess.models), so a new model needs no change here.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import time

# (command, sub-command) -> (module(s) with main(argv), one-line help). Sub-command None = command without one.
COMMANDS: dict[tuple[str, str | None], tuple[tuple[str, ...], str]] = {
    # input data
    ("download", None): (("bess.input.download",), "download and cache the day-ahead prices of a market (SMARD)"),
    ("markets", None): (("bess.cli",), "list the markets of configs/markets.yaml and their status"),
    ("fcr", "fetch"): (("bess.input.fcr",), "German FCR capacity prices per 4-hour block (regelleistung.net)"),
    ("afrr", "fetch"): (("bess.input.afrr",), "German aFRR capacity prices per direction and 4-hour block (regelleistung.net)"),
    ("afrr-energy", None): (("bess.input.afrr_energy",), "aFRR energy: activated volumes (netztransparenz) and anonymous energy bids (regelleistung.net)"),
    ("frequency", "fetch"): (("bess.input.frequency",), "grid frequency 1 s (Energy-Charts) and FCR activation per 15 min"),
    ("intraday", None): (("bess.input.intraday",), "intraday index price (ID-AEP) and imbalance price (reBAP), netztransparenz API"),
    # forecasting and bidding (shared by both models)
    ("forecast", None): (("bess.forecasting.predict",), "gate-closure price forecast of one delivery day"),
    ("train", "xgb"): (("bess.forecasting.train",), "fit the forward-fold XGBoost price forecaster"),
    ("bids", None): (("bess.bidding.capacity",), "learned aFRR capacity bids: dataset, walk-forward quantile XGB"),
    # models (generated below from the registry: one command per model, plus `run --model` and `models`)
    ("run", None): (("bess.cli",), "run a step of a model: run --model <name> <step> [options]"),
    ("models", None): (("bess.cli",), "list the models of the registry (bess.models) and their results"),
    # release: provenance manifest, input snapshot
    ("manifest", None): (("bess.release",), "release manifest: write | verify | snapshot (inputs, artifacts, results)"),
}


RESERVED = {"pipeline", "help"}                # handled by main() before the command table


def _model_commands() -> dict:
    """One command per model of the registry; a model may not take the name of a built-in command."""
    from bess.models import cli_name, modules
    taken = {c for (c, _), (mods, _) in COMMANDS.items() if not mods[0].startswith("bess.models.")} | RESERVED
    out = {}
    for n, m in modules().items():
        c = cli_name(n)
        if c in taken or n in taken:
            raise RuntimeError(f"model bess.models.{n} clashes with the built-in command {c!r}: rename the module")
        out[(c, None)] = ((f"bess.models.{n}",), m.MODEL.summary or n)
    return out


COMMANDS.update(_model_commands())

# Named workflows (same order as the Makefile targets). Steps tagged "cfg" receive the pipeline's --config.
PIPELINES: dict[str, tuple[str, list[tuple[list[str], bool]]]] = {
    "data": ("download the prices of the config's market (--config experiment_at.yaml for Austria)",
             [(["download"], True)]),
}


def _models_pipeline() -> tuple:
    from bess.models import cli_name, modules
    names = list(modules())
    return (f"learned capacity bids, then every model end to end ({', '.join(names)}, in dependency order)",
            [(["bids", "dataset"], False), (["bids", "walkforward"], False)]
            + [([cli_name(n), "all"], False) for n in names])


PIPELINES["models"] = _models_pipeline()


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:          # a parent package is not part of this checkout
        return False


def _available(key) -> bool:
    return all(m == "bess.cli" or _module_present(m) for m in COMMANDS[key][0])


def available_commands() -> list:
    return [k for k in COMMANDS if _available(k)]


def available_pipelines() -> dict:
    def ok(tokens):
        sub = tokens[1] if len(tokens) > 1 and (tokens[0], tokens[1]) in COMMANDS else None
        return (tokens[0], sub) in COMMANDS and _available((tokens[0], sub))
    return {n: v for n, v in PIPELINES.items() if any(ok(tok) for tok, _ in v[1])}


def _step_available(tokens: list[str]) -> bool:
    sub = tokens[1] if len(tokens) > 1 and (tokens[0], tokens[1]) in COMMANDS else None
    return (tokens[0], sub) in COMMANDS and _available((tokens[0], sub))


def _usage() -> str:
    lines = ["usage: python -m bess <command> [<sub-command>] [options]", "",
             "Commands (python -m bess <command> [<sub-command>] --help for the options):"]
    for cmd, sub in available_commands():
        hlp = COMMANDS[(cmd, sub)][1]
        lines.append(f"  {(cmd + ' ' + (sub or '')).strip():<26}{hlp}")
    lines.append(f"  {'pipeline <name>':<26}run a named workflow: {', '.join(available_pipelines())}")
    return "\n".join(lines)


def list_markets(argv: list[str] | None = None) -> None:
    from bess.input.markets import _check_supported, registry
    from bess.input.sources.base import registered_sources

    for mid, spec in registry().items():
        try:
            _check_supported(spec)
            status = "ok"
        except NotImplementedError as e:
            status = f"not supported: {e}"
        cached = (spec.cache_path / "prices_hour.parquet").exists()
        print(f"{mid:<8}{spec.name:<42}source={spec.source.get('kind')}  cache={spec.cache_dir} "
              f"({'present' if cached else 'missing'})  {status}")
    print(f"price sources: {', '.join(registered_sources())}")


def list_models(argv: list[str] | None = None) -> None:
    from bess.models import cli_name, modules
    from bess.models.common import read_run, settings
    for n, m in modules().items():
        M = m.MODEL
        cfg = settings(M)
        run = read_run(cfg["results"])
        state = "no run.json" if run is None else f"steps {', '.join(run['steps'])}"
        req = f"  needs {', '.join(M.requires)}" if M.requires else ""
        print(f"{n:<14}{M.summary}")
        print(f"{'':<14}candidate {M.candidate}; controls {', '.join(M.controls)}{req}")
        print(f"{'':<14}configs/{n}.yaml -> {cfg['results_dir']} ({state}); python -m bess {cli_name(n)} --help")


def run_model(argv: list[str]) -> None:
    """python -m bess run --model <name> <step> [options of the model]."""
    import argparse

    from bess.models import cli_name, modules, resolve
    names = list(modules())
    ap = argparse.ArgumentParser(prog="python -m bess run", add_help=False,
                                 description="run a step of a model; the options after --model are the model's own "
                                             "(python -m bess run --model <name> --help)")
    ap.add_argument("--model", choices=names + [cli_name(n) for n in names if cli_name(n) != n], default=None)
    args, rest = ap.parse_known_args(argv)
    if args.model is None:
        if any(a in ("-h", "--help") for a in rest):
            ap.print_help()
            print("\nmodels: " + ", ".join(names))
            raise SystemExit(0)
        raise SystemExit(f"run needs --model ({', '.join(names)})")
    name = resolve(args.model)
    prog, sys.argv[0] = sys.argv[0], f"python -m bess {cli_name(name)}"
    try:
        modules()[name].main(rest)
    finally:
        sys.argv[0] = prog


_OWN = {("markets", None): list_markets, ("models", None): list_models, ("run", None): run_model}


def run_command(tokens: list[str]) -> None:
    """Run one command given as command-line tokens, e.g. ["backtest", "chain", "--period", "test"]."""
    if not tokens:
        raise SystemExit(_usage())
    cmd = tokens[0]
    sub = tokens[1] if len(tokens) > 1 and (cmd, tokens[1]) in COMMANDS else None
    key = (cmd, sub)
    if key not in COMMANDS or not _available(key):
        subs = [s for (c, s) in available_commands() if c == cmd and s]
        hint = f"; sub-commands of {cmd!r}: {', '.join(subs)}" if subs else ""
        raise SystemExit(f"unknown command {' '.join(tokens[:2])!r}{hint}\n\n{_usage()}")
    rest = tokens[2:] if sub else tokens[1:]
    prog, sys.argv[0] = sys.argv[0], f"python -m bess {cmd}" + (f" {sub}" if sub else "")   # argparse usage line
    try:
        if key in _OWN:
            _OWN[key](rest)
        else:
            _run_modules(COMMANDS[key][0], rest)
    finally:
        sys.argv[0] = prog


def _run_modules(modules: tuple[str, ...], rest: list[str]) -> None:
    for mod in modules:
        importlib.import_module(mod).main(rest)


def run_pipeline(argv: list[str]) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="bess pipeline", description="run a named workflow")
    ap.add_argument("name", choices=list(available_pipelines()))
    ap.add_argument("--config", default=None, help="config passed to the steps that take one (e.g. experiment_at.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print the steps only")
    args = ap.parse_args(argv)
    steps = PIPELINES[args.name][1]
    if args.config and not any(takes_cfg for _, takes_cfg in steps):
        raise SystemExit(f"pipeline {args.name!r} takes no --config")
    for tokens, takes_cfg in steps:
        step = tokens + (["--config", args.config] if takes_cfg and args.config else [])
        if not _step_available(tokens):
            print(f"\n--- skipped (not part of this checkout): python -m bess {' '.join(step)}", flush=True)
            continue
        print(f"\n>>> python -m bess {' '.join(step)}", flush=True)
        if args.dry_run:
            continue
        t0 = time.perf_counter()
        run_command(step)
        print(f"<<< done in {time.perf_counter() - t0:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return
    if argv[0] == "pipeline":
        run_pipeline(argv[1:])
        return
    run_command(argv)
