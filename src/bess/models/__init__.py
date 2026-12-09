"""The models of the project, one module each: bess.models.two_market (aFRR capacity + day-ahead) and
bess.models.three_market (FCR + aFRR capacity + day-ahead). Both use the shared planning (bess.planning), delivery
replay (bess.delivery) and evaluation (bess.evaluation).

A model is found by discovery: every module of this package (except `common`) that defines `MODEL`
(bess.models.common.Model) and `main(argv)` is a model. Adding a model therefore needs one module here and one
config (configs/<name>.yaml); the command line (`python -m bess run --model <name> <step>`, `python -m bess
<name-with-dashes> <step>`), the `models` pipeline and the Makefile pick it up from this registry.
"""
from __future__ import annotations

import importlib
import pkgutil

_SKIP = {"common"}


def _modules() -> dict:
    import bess.models as pkg
    out = {}
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        if info.name in _SKIP or info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"bess.models.{info.name}")
        if hasattr(mod, "MODEL") and hasattr(mod, "main"):
            if mod.MODEL.name != info.name:
                raise RuntimeError(f"bess.models.{info.name}.MODEL.name is {mod.MODEL.name!r}")
            out[info.name] = mod
    return out


def modules() -> dict:
    """name -> module, in run order (a model after the models whose results it reads)."""
    mods = _modules()
    order, seen = [], set()

    def visit(n, stack=()):
        if n in seen:
            return
        if n in stack:
            raise RuntimeError(f"model dependency cycle: {' -> '.join(stack + (n,))}")
        if n not in mods:
            raise RuntimeError(f"model {stack[-1]!r} requires unknown model {n!r}")
        for r in mods[n].MODEL.requires:
            visit(r, stack + (n,))
        seen.add(n)
        order.append(n)
    for n in mods:
        visit(n)
    return {n: mods[n] for n in order}


def registry() -> dict:
    """name -> Model, in run order."""
    return {n: m.MODEL for n, m in modules().items()}


def cli_name(name: str) -> str:
    return name.replace("_", "-")


def resolve(name: str) -> str:
    """Model name from a name or its command-line form (two-market -> two_market)."""
    n = name.replace("-", "_")
    known = list(modules())
    if n not in known:
        raise SystemExit(f"unknown model {name!r}; models: {', '.join(known)}")
    return n
