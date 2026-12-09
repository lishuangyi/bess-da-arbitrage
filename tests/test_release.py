"""Release manifest: verify fails on any difference (changed, missing or unlisted files, inconsistent lists)."""
import json

import polars as pl
import pytest

from bess import release


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "results" / "m").mkdir(parents=True)
    (tmp_path / "data" / "a.parquet").write_bytes(b"input")
    (tmp_path / "results" / "m" / "summary.csv").write_text("x\n1\n")
    monkeypatch.setattr(release, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(release, "MANIFEST", tmp_path / "results" / "manifest.json")
    monkeypatch.setattr(release, "FILES", tmp_path / "results" / "manifest_files.csv")
    monkeypatch.setattr(release, "INPUTS", {"g": ["data/*.parquet"]})
    monkeypatch.setattr(release, "check_code", lambda man: [])
    monkeypatch.setattr(release, "_result_dirs", lambda: [tmp_path / "results" / "m"])
    rows = [("input", "g", "data/a.parquet"), ("result", "m", "results/m/summary.csv")]
    F = pl.DataFrame([{"kind": k, "group": g, "path": p, "bytes": (tmp_path / p).stat().st_size,
                       "sha256": release.sha256(tmp_path / p)} for k, g, p in rows])
    F.write_csv(release.FILES)
    import hashlib
    digest = hashlib.sha256(f"data/a.parquet\t{F['sha256'][0]}\n".encode()).hexdigest()
    run = {"model": "m", "settings": {}, "upstream": {}, "outputs": {"summary.csv": F["sha256"][1]},
           "steps": {"all": {"finished": "t"}}}
    (tmp_path / "results" / "m" / "run.json").write_text(json.dumps(run))
    release.MANIFEST.write_text(json.dumps({"code": {"commit": "x"}, "artifacts": {},
                                            "inputs": {"g": {"files": 1, "sha256_of_list": digest}},
                                            "models": {"m": {"results_dir": "results/m", "run": run}}}))
    return tmp_path


def test_verify_passes_and_fails_on_every_kind_of_difference(repo):
    assert release.verify("all") == 0
    (repo / "data" / "b.parquet").write_bytes(b"new input")                 # unlisted input
    assert release.verify("inputs") == 1
    (repo / "data" / "b.parquet").unlink()
    (repo / "results" / "m" / "extra.csv").write_text("y")                 # unlisted result: only scope all
    assert release.verify("inputs") == 0 and release.verify("all") == 1
    (repo / "results" / "m" / "extra.csv").unlink()
    (repo / "results" / "m" / "summary.csv").write_text("x\n2\n")          # changed result
    assert release.verify("inputs") == 0 and release.verify("all") == 1
    (repo / "results" / "m" / "summary.csv").unlink()                      # missing result (before the rebuild)
    assert release.verify("inputs") == 0 and release.verify("all") == 1
    (repo / "results" / "m" / "summary.csv").write_text("x\n1\n")
    assert release.verify("all") == 0
    man = json.loads(release.MANIFEST.read_text())
    man["models"]["m"]["run"]["outputs"]["summary.csv"] = "0" * 64           # run record and csv disagree
    release.MANIFEST.write_text(json.dumps(man))
    assert release.verify("inputs") >= 1
    man["models"]["m"]["run"]["outputs"]["summary.csv"] = release.sha256(repo / "results" / "m" / "summary.csv")
    release.MANIFEST.write_text(json.dumps(man))
    disk = json.loads((repo / "results" / "m" / "run.json").read_text())
    (repo / "results" / "m" / "run.json").write_text(json.dumps({**disk, "steps": {"replay": {}}}))
    assert release.verify("inputs") == 0 and release.verify("all") == 1    # a single step after the full run
    man["models"]["m"]["run"]["steps"] = {"replay": {}}
    release.MANIFEST.write_text(json.dumps(man))
    assert release.verify("inputs") == 1                                   # manifest record not from a full run
    man["models"]["m"]["run"]["steps"] = {"all": {}}
    man["models"]["m"]["run"]["upstream"] = {"other:run": "0" * 64}
    release.MANIFEST.write_text(json.dumps(man))
    assert release.verify("inputs") == 1                                   # bound to a record not in the manifest
    man["models"]["m"]["run"]["upstream"] = {}
    release.MANIFEST.write_text(json.dumps(man))
    (repo / "results" / "m" / "run.json").write_text(json.dumps({"model": "m", "settings": {"x": 1}}))
    assert release.verify("inputs") == 0 and release.verify("all") == 1    # run.json on disk differs
    man["inputs"]["g"]["sha256_of_list"] = "0" * 64                         # json and csv disagree
    release.MANIFEST.write_text(json.dumps(man))
    assert release.verify("inputs") == 1



def test_run_record_artifacts_against_the_listed_artifacts(repo):
    man = json.loads(release.MANIFEST.read_text())
    F = pl.read_csv(release.FILES)
    art = pl.DataFrame([{"kind": "artifact", "group": "shared", "path": "models/f.pkl", "bytes": 1, "sha256": "a" * 64}])
    F = pl.concat([F, art])
    man["models"]["m"]["run"]["upstream"] = {"models/f.pkl": "a" * 64}
    assert release.check_runs(man, F, "inputs") == []
    man["models"]["m"]["run"]["upstream"] = {"models/f.pkl": "b" * 64}       # record read another forecaster
    assert any("artifact models/f.pkl" in why for _, why in release.check_runs(man, F, "inputs"))
    man["models"]["m"]["run"]["upstream"] = {"models/g.pkl": "a" * 64}       # read an artifact that is not listed
    assert any("not a listed artifact" in why for _, why in release.check_runs(man, F, "inputs"))

def test_lock_records_the_project_version():
    import tomllib
    root = release.REPO_ROOT
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    lock = tomllib.loads((root / "uv.lock").read_text())
    own = [p for p in lock["package"] if p.get("source", {}).get("editable") == "."]
    assert [p["version"] for p in own] == [version]
