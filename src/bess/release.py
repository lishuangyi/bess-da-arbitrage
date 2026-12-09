"""Release manifest: what a result set was computed from, and a snapshot of the inputs to restore it.

    python -m bess manifest write      results/manifest.json + results/manifest_files.csv (committed)
    python -m bess manifest verify     check the checkout against the manifest; exit 1 on any difference:
                                       the code (src, configs, lock, Makefile equal to the manifest's commit, no
                                       local change, uv.lock hash), manifest.json against manifest_files.csv, every
                                       listed file (missing or other hash), and no input or result file that the
                                       manifest does not list
        --scope inputs                 only the inputs and shared artifacts (right after restoring a snapshot, before
                                       the rebuild); --scope all (default) also the results of every model and sweep
    python -m bess manifest snapshot   data/snapshots/<commit>.tar: the input files and the artifacts (the manifest
                                       comes with the checkout of the release)

Restore and rebuild from a clean checkout of the release tag (`rebuild` in manifest.json):
    uv sync --locked
    tar -xf data/snapshots/<commit>.tar -C .  &&  uv run --locked python -m bess manifest verify --scope inputs
        (or download everything again: make data inputs PYTHON='uv run --locked python', which gives other files
         once the sources publish more days)
    uv run --locked python -m bess bids dataset && uv run --locked python -m bess bids walkforward
        (and make forecaster PYTHON='uv run --locked python' if not restored)
    uv run --locked python -m bess two-market all && uv run --locked python -m bess three-market all
    make -j4 margin-sweep PYTHON='uv run --locked python'
    uv run --locked python -m bess manifest verify

The manifest records the code (commit, whether src/configs/lock differ from it, uv.lock hash, package versions), the
inputs the models read (INPUTS: day-ahead prices, FCR and aFRR capacity results, aFRR energy bids and activations,
1 s frequency, ID-AEP / reBAP) with their SHA-256 and date coverage, the shared artifacts (price forecaster, learned
capacity bids), per model its run record (<results>/run.json), every result file and the commands that rebuild it,
and the runs of the sweeps (SWEEPS: FCR planning margin) with their choice. Run records are listed in manifest.json
(they hold finishing times) and not hashed. Raw downloads (data/afrr/energy_raw, data/*/raw) are not inputs of the
models and are left out; the data is not redistributed (licences of the sources), so the snapshot stays local.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import tarfile
from pathlib import Path

import polars as pl

from bess.core.config import REPO_ROOT, load_yaml
from bess.core.files import atomic_write, sha256

# group -> glob patterns relative to the repository root (files the models read)
INPUTS = {
    "day_ahead_prices": ["data/prices_hour.parquet", "data/prices_quarterhour.parquet"],
    "fcr_capacity": ["data/fcr/fcr_capacity_de.parquet", "data/fcr/tenders.parquet", "data/fcr/missing.json"],
    "afrr_capacity": ["data/afrr/afrr_capacity_de.parquet"],
    "afrr_energy": ["data/afrr/activated_qh.parquet", "data/afrr/activated_qh_operational.parquet",
                    "data/afrr/energy_bids/**/*.parquet"],
    "frequency": ["data/frequency/raw/*.parquet", "data/frequency/activation_qh.parquet", "data/frequency/missing.json"],
    "intraday": ["data/intraday/id_aep.parquet", "data/intraday/rebap.parquet"],
}
# sweeps that chose a setting of a model: directory -> (model, how it is rebuilt)
SWEEPS = {"results/three_market_margin": ("three_market", "make -j4 margin-sweep PYTHON='uv run --locked python'")}
CODE = ("src", "configs", "uv.lock", "pyproject.toml", "Makefile")
PACKAGES = ("numpy", "polars", "scipy", "xgboost", "scikit-learn", "joblib", "pyyaml", "holidays", "requests")
MANIFEST = REPO_ROOT / "results" / "manifest.json"
FILES = REPO_ROOT / "results" / "manifest_files.csv"
SNAPSHOTS = REPO_ROOT / "data" / "snapshots"


def _rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO_ROOT))


def _glob(patterns: list[str]) -> list[Path]:
    out = set()
    for pat in patterns:
        out |= {p for p in REPO_ROOT.glob(pat) if p.is_file()}
    return sorted(out)


def _coverage(files: list[Path]) -> dict:
    """First and last date of the inputs: from a `day` / `date` / timestamp column or from YYYY-MM-DD file names."""
    lo = hi = None
    for f in files:
        d = None
        if len(f.stem) == 10 and f.stem[4] == "-" and f.stem[7] == "-":
            d = (f.stem, f.stem)
        elif f.suffix == ".parquet":
            cols = pl.read_parquet_schema(f)
            c = next((c for c in ("day", "date", "ts_utc", "qh_utc", "ts", "ts_ms") if c in cols), None)
            if c is not None:
                s = pl.read_parquet(f, columns=[c])[c]
                if c == "ts_ms":
                    s = pl.from_epoch(s, time_unit="ms")
                if s.dtype in (pl.Date, pl.Datetime) or isinstance(s.dtype, pl.Datetime):
                    d = (str(s.min())[:10], str(s.max())[:10])
        if d:
            lo = d[0] if lo is None else min(lo, d[0])
            hi = d[1] if hi is None else max(hi, d[1])
    return {"first": lo, "last": hi}


def _result_files(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).rglob("*") if p.is_file() and p.name != "run.json" and not p.name.startswith("."))


def _models() -> dict:
    from bess.models import cli_name, modules
    from bess.models.common import read_run, settings
    out = {}
    for n, m in modules().items():
        res = settings(m.MODEL)["results"]
        out[n] = {"config": f"configs/{n}.yaml", "results_dir": _rel(res), "run": read_run(res),
                  "rebuild": f"uv run --locked python -m bess {cli_name(n)} all", "requires": m.MODEL.requires,
                  "files": [_rel(p) for p in _result_files(res)]}
    return out


def _sweeps() -> dict:
    from bess.models.common import read_run
    out = {}
    for d, (model, cmd) in SWEEPS.items():
        root = REPO_ROOT / d
        if not root.exists():
            raise SystemExit(f"sweep {d} missing ({cmd})")
        out[d] = {"model": model, "rebuild": cmd,
                  "runs": {_rel(r): read_run(r) for r in sorted(root.glob("m*/")) if r.is_dir()},
                  "files": [_rel(p) for p in _result_files(root)]}
    return out


def _result_dirs() -> list[Path]:
    from bess.models import modules
    from bess.models.common import settings
    return [settings(m.MODEL)["results"] for m in modules().values()] + [REPO_ROOT / d for d in SWEEPS]


def _artifacts() -> list[Path]:
    from bess.core.config import forecaster_path, profile_config
    from bess.models import registry
    out = set()
    for m in registry().values():
        cfg = load_yaml(f"{m.name}.yaml")
        out.add(forecaster_path(profile_config(cfg["profile"])[0]))
        out.add(REPO_ROOT / cfg["bids"])
    bids_dir = REPO_ROOT / "results" / "bidding"
    out |= {p for p in bids_dir.glob("*.parquet")}
    return sorted(p for p in out if p.exists())


def build() -> tuple[dict, pl.DataFrame]:
    from bess.models.common import git_state
    rows = []
    groups = {}
    for g, pats in INPUTS.items():
        files = _glob(pats)
        hs = sorted((_rel(f), f.stat().st_size, sha256(f)) for f in files)
        rows += [{"kind": "input", "group": g, "path": r, "bytes": b, "sha256": h} for r, b, h in hs]
        digest = hashlib.sha256("".join(f"{r}\t{h}\n" for r, _, h in hs).encode()).hexdigest()
        groups[g] = {"files": len(hs), "bytes": sum(b for _, b, _ in hs), "sha256_of_list": digest,
                     **_coverage(files)}
        if not hs:
            raise SystemExit(f"no input files for {g}: {pats}")
    arts = [{"kind": "artifact", "group": "shared", "path": _rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in _artifacts()]
    models, sweeps = _models(), _sweeps()
    res = [{"kind": "result", "group": n, "path": f, "bytes": (REPO_ROOT / f).stat().st_size,
            "sha256": sha256(REPO_ROOT / f)} for grp in (models, sweeps) for n, m in grp.items() for f in m.pop("files")]
    rows += arts + res
    from bess.cli import PIPELINES
    man = {
        "code": {**git_state(), "uv_lock_sha256": sha256(REPO_ROOT / "uv.lock"),
                 "python": platform.python_version(),
                 "packages": {p: _version(p) for p in PACKAGES}},
        "inputs": groups,
        "artifacts": {a["path"]: a["sha256"] for a in arts},
        "models": models,
        "sweeps": sweeps,
        "rebuild": ["uv sync --locked",
                    "tar -xf data/snapshots/<commit12>.tar -C . && uv run --locked python -m bess manifest verify --scope inputs"
                    "  # or download: make data inputs PYTHON='uv run --locked python' (then make forecaster with the same PYTHON)",
                    *[f"uv run --locked python -m bess {' '.join(t)}" for t, _ in PIPELINES["models"][1]],
                    *[v["rebuild"] for v in sweeps.values()],
                    "uv run --locked python -m bess manifest verify"],
        "files": "results/manifest_files.csv (path, bytes, sha256 of every input, artifact and result file)",
    }
    return man, pl.DataFrame(rows).sort("kind", "group", "path")


def _version(p: str) -> str | None:
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return None


def write() -> None:
    man, F = build()
    bad = check_runs(man, F, "inputs") + check_sweep_choice(man)   # full runs, bound to each other; sweep choice
    if bad:
        raise SystemExit("manifest not written: " + "; ".join(f"{p}: {why}" for p, why in bad))
    atomic_write(MANIFEST, lambda t: t.write_text(json.dumps(man, indent=2, default=str) + "\n"))
    atomic_write(FILES, F.write_csv)
    print(f"{MANIFEST}: commit {man['code']['commit']} (code dirty: {man['code']['code_dirty']}); "
          f"{F.height} files, {F['bytes'].sum() / 1e6:.0f} MB")
    for g, v in man["inputs"].items():
        print(f"  {g:<18}{v['files']:>6} files  {v['first']} .. {v['last']}")


def _git(*a) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True)


def check_code(man: dict) -> list[tuple[str, str]]:
    """The code of the checkout against the manifest: same src/configs/lock/Makefile as its commit, no local change,
    same uv.lock."""
    bad = []
    commit = man["code"].get("commit")
    if man["code"].get("code_dirty"):
        bad.append(("code", "the manifest was written from changed code"))
    if not commit or _git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        bad.append(("code", f"commit {commit} of the manifest is not in this repository"))
    elif _git("diff", "--quiet", commit, "--", *CODE).returncode != 0:
        bad.append(("code", f"src/configs/lock/Makefile differ from commit {commit[:12]} (or changed locally)"))
    if sha256(REPO_ROOT / "uv.lock") != man["code"].get("uv_lock_sha256"):
        bad.append(("uv.lock", "differs"))
    return bad


def check_lists(man: dict, F: pl.DataFrame) -> list[tuple[str, str]]:
    """manifest.json against manifest_files.csv: input groups (count, list digest) and artifacts."""
    bad = []
    for g, v in man["inputs"].items():
        rows = F.filter((pl.col("kind") == "input") & (pl.col("group") == g)).sort("path")
        digest = hashlib.sha256("".join(f"{r}\t{h}\n" for r, h in rows.select("path", "sha256").rows()).encode())
        if rows.height != v["files"] or digest.hexdigest() != v["sha256_of_list"]:
            bad.append((f"inputs/{g}", "manifest.json and manifest_files.csv disagree"))
    arts = dict(F.filter(pl.col("kind") == "artifact").select("path", "sha256").rows())
    if arts != man["artifacts"]:
        bad.append(("artifacts", "manifest.json and manifest_files.csv disagree"))
    return bad


def check_runs(man: dict, F: pl.DataFrame, scope: str) -> list[tuple[str, str]]:
    """Run records of manifest.json (models and sweep runs) against manifest_files.csv (every output hash of a record
    is the listed hash of that file) and, for scope all, against the run.json on disk (same content, step times
    aside), and every file a record read is a listed artifact (with the listed hash) or input. Every record must come from a full run (`all` among its steps), and a record bound to another model's
    record (upstream `<model>:run`) must name the content of that model's record in the manifest."""
    from bess.models import modules
    from bess.models.common import read_run, run_content
    listed = dict(F.filter(pl.col("kind") == "result").select("path", "sha256").rows())
    inputs = dict(F.filter(pl.col("kind") == "input").select("path", "sha256").rows())
    arts = dict(F.filter(pl.col("kind") == "artifact").select("path", "sha256").rows())
    data_in = {n: m.MODEL.data_inputs for n, m in modules().items()}
    rec_model = {m["results_dir"]: n for n, m in man["models"].items()}
    rec_model.update({d: s["model"] for s in man.get("sweeps", {}).values() for d in s["runs"]})
    recs = [(m["results_dir"], m["run"]) for m in man["models"].values()]
    recs += [(d, r) for s in man.get("sweeps", {}).values() for d, r in s["runs"].items()]
    model_runs = {name: m["run"] for name, m in man["models"].items()}
    bad = []
    for d, rec in recs:
        if rec is None:
            bad.append((d, "no run record in the manifest"))
            continue
        if "all" not in rec.get("steps", {}):
            bad.append((d, "run record not from a full run (all) of the model"))
        for key, h in rec.get("upstream", {}).items():
            if key.endswith(":run"):
                other = model_runs.get(key[:-4])
                if other is None or run_content(other) != h:
                    bad.append((d, f"upstream {key} is not the run record of that model in the manifest"))
        for f, h in rec.get("upstream", {}).items():     # files the run read: listed shared artifacts or inputs
            if f.endswith(":run"):
                continue
            if f not in arts and f not in inputs:
                bad.append((d, f"file {f} of the run record is not a listed artifact or input"))
            elif f in arts and arts[f] != h:
                bad.append((d, f"artifact {f} of the run record differs from the listed artifact"))
        for f in data_in.get(rec_model.get(d), []):     # input files hashed into the record (e.g. operational K)
            if f not in rec.get("upstream", {}):
                bad.append((d, f"run record lacks the input {f}"))
            elif rec["upstream"][f] != inputs.get(f):
                bad.append((d, f"input {f} of the run record differs from the listed input"))
        for f, h in rec.get("outputs", {}).items():
            if listed.get(f"{d}/{f}") != h:
                bad.append((f"{d}/{f}", "manifest.json run record and manifest_files.csv disagree"))
        mine = {p for p in listed if p.startswith(f"{d}/") and not any(
            p.startswith(f"{o}/") for o, _ in recs if o != d and o.startswith(f"{d}/"))}
        if mine != {f"{d}/{f}" for f in rec.get("outputs", {})}:
            bad.append((d, "result files listed differ from the files of its run record"))
        if scope == "all":
            disk = read_run(REPO_ROOT / d)
            if disk is None or run_content(disk) != run_content(rec):
                bad.append((f"{d}/run.json", "differs from the run record in the manifest"))
            elif "all" not in disk.get("steps", {}):
                bad.append((f"{d}/run.json", "not from a full run (all): a single step was run afterwards"))
    if scope == "all":                               # the choice file is a result of the sweep, not an input
        bad += check_sweep_choice(man)
    return bad


def check_sweep_choice(man: dict) -> list[tuple[str, str]]:
    """A sweep's choice (margin_choice.json) names the content of the sweep runs in the manifest, the runs were made
    without the RL layer, and the model's run uses the chosen value."""
    from bess.models.common import run_content
    bad = []
    for d, s in man.get("sweeps", {}).items():
        f = REPO_ROOT / d / "margin_choice.json"
        if not f.exists():
            bad.append((d, "margin_choice.json missing"))
            continue
        ch = json.loads(f.read_text())
        runs = {r: run_content(rec) for r, rec in s["runs"].items() if rec is not None}
        if ch.get("runs") != runs:
            bad.append((d, "margin_choice.json names other sweep runs than the manifest"))
        if any(rec is None or rec["settings"].get("rl", True) is not False for rec in s["runs"].values()):
            bad.append((d, "a sweep run was made with the RL layer"))
        model = (man["models"].get(s["model"]) or {}).get("run") or {}
        if model.get("settings", {}).get("fcr_margin_h") != ch.get("fcr_margin_h"):
            bad.append((d, f"{s['model']} runs with another fcr_margin_h than the sweep chose"))
    return bad


def verify(scope: str = "all") -> int:
    """Differences of the checkout from the manifest (see the module docstring), printed; their number."""
    if not FILES.exists() or not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} / {FILES} missing (python -m bess manifest write)")
    man, F = json.loads(MANIFEST.read_text()), pl.read_csv(FILES)
    kinds = ["input", "artifact"] + (["result"] if scope == "all" else [])
    bad = check_code(man) + check_lists(man, F) + check_runs(man, F, scope)
    for r in F.filter(pl.col("kind").is_in(kinds)).iter_rows(named=True):
        p = REPO_ROOT / r["path"]
        if not p.exists():
            bad.append((r["path"], "missing"))
        elif p.stat().st_size != r["bytes"] or sha256(p) != r["sha256"]:
            bad.append((r["path"], "differs"))
    known = set(F["path"].to_list())
    new = [_rel(p) for pats in INPUTS.values() for p in _glob(pats)]
    if scope == "all":
        new += [_rel(p) for d in _result_dirs() if d.exists() for p in _result_files(d)]
    bad += [(p, "new") for p in sorted(set(new) - known)]
    for path, why in bad:
        print(f"  {why:<9}{path}")
    n = F.filter(pl.col("kind").is_in(kinds)).height
    print(f"{n} files checked ({scope}, manifest of commit {str(man['code'].get('commit'))[:12]}): "
          f"{len(bad)} differences")
    return len(bad)


def snapshot() -> Path:
    if not FILES.exists():
        raise SystemExit(f"{FILES} missing (python -m bess manifest write)")
    man = json.loads(MANIFEST.read_text())
    F = pl.read_csv(FILES).filter(pl.col("kind").is_in(["input", "artifact"]))
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    out = SNAPSHOTS / f"{(man['code']['commit'] or 'nocommit')[:12]}.tar"
    def write(tmp):                       # an existing snapshot stays intact until the new one is complete
        with tarfile.open(tmp, "w") as tar:
            for r in F.iter_rows(named=True):
                p = REPO_ROOT / r["path"]
                if sha256(p) != r["sha256"]:
                    raise SystemExit(f"{r['path']} differs from the manifest: write the manifest again first")
                tar.add(p, arcname=r["path"])     # the manifest itself stays out: it belongs to the checkout
    atomic_write(out, write)
    print(f"{out}: {F.height} files, {out.stat().st_size / 1e6:.0f} MB (restore: tar -xf {_rel(out)} -C <repo root>)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["write", "verify", "snapshot"])
    ap.add_argument("--scope", choices=["inputs", "all"], default="all",
                    help="verify: inputs and artifacts only (after restoring a snapshot) or everything")
    args = ap.parse_args(argv)
    if args.action == "write":
        write()
    elif args.action == "verify":
        raise SystemExit(1 if verify(args.scope) else 0)
    else:
        snapshot()


if __name__ == "__main__":
    main()
