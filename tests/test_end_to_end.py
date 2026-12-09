"""End to end on four real delivery days: both models through `python -m bess run --model <name> all` into a
temporary results directory, the three-market model reading the two-market results it was given. Skipped when the
input data, the forecaster or the learned bids of this checkout are missing (they are not committed)."""
import json

import polars as pl
import pytest

from bess import cli
from bess.core.config import REPO_ROOT, forecaster_path, load_yaml, profile_config

START, END = "2025-03-03", "2025-03-06"
NEEDED = [REPO_ROOT / "data" / "prices_hour.parquet", REPO_ROOT / "data" / "fcr" / "fcr_capacity_de.parquet",
          REPO_ROOT / "data" / "afrr" / "afrr_capacity_de.parquet", REPO_ROOT / "data" / "intraday" / "id_aep.parquet",
          REPO_ROOT / "data" / "frequency" / "raw" / "2025-03-04.parquet",
          REPO_ROOT / load_yaml("two_market.yaml")["bids"], forecaster_path(profile_config("isea.yaml")[0])]

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="input data / artifacts not present")]


def test_both_models_end_to_end(tmp_path, model_configs):
    c2, c3 = model_configs(tmp_path, start=START, end=END, n_procs=2)
    import yaml
    t3 = yaml.safe_load(c3.read_text())
    c3.write_text(yaml.safe_dump({**t3, "start": START, "end": END, "n_procs": 2, "fcr_margin_h": 0.125}))
    cli.main(["run", "--model", "two_market", "all", "--config", str(c2)])
    cli.main(["run", "--model", "three-market", "all", "--config", str(c3)])
    for n, arms in (("two", 5), ("three", 5)):
        res = tmp_path / n
        S = pl.read_csv(res / "summary.csv")
        assert {"days", "mean_eur_day", "fcr_band_exit_10kwh_pct"} <= set(S.columns)
        assert S.filter(pl.col("k") == 0)["arm"].n_unique() >= arms
        assert (res / "paired.csv").exists()
        run = json.loads((res / "run.json").read_text())
        assert "all" in run["steps"] and run["settings"]["start"] == START
        # RL layer: no label before the gates of four days in 2025-03 (labels end 2024-10-31 for 2025, the period
        # starts 2025-03-03): every day falls back to the end level 1.00 MWh; the plan rl_fqi is replayed
        fit = json.loads((res / "rl" / "fit.json").read_text())
        assert fit["fallbacks"]["no_model"] == 4 and fit["fits"]["2025"] == {"labels": None}
        dl = pl.read_parquet(res / "plans" / "rl_fqi_daily.parquet")
        assert dl.height == 4 and (dl["e_end_mwh"] - 1.0).abs().max() < 1e-6
        assert len(list((res / "rl" / "grid").glob("g*_daily.parquet"))) == 49
    rep = pl.read_parquet(tmp_path / "three" / "replay.parquet")
    assert rep["day"].min().isoformat() >= START and rep["day"].max().isoformat() <= END
    assert rep.select("plan", "tier", "path").unique().height == 5 * 2                 # 5 arms x 2 paths, fresh
    S3 = pl.read_csv(tmp_path / "three" / "summary.csv")
    assert "two_market" not in S3["arm"].to_list()                                       # judged on its own controls
    assert "two_market" not in pl.read_csv(tmp_path / "three" / "paired.csv")["control"].to_list()
    assert S3.select("path", "k", "arm").rows() == sorted(S3.select("path", "k", "arm").rows())   # fixed order
    # FCR pay per quarter adds up to the day's settlement; the replay prices the seconds outside the band
    q = pl.read_parquet(tmp_path / "three" / "plans" / "fcr_share.parquet").group_by("day").agg(pl.col("fcr_eur_q").sum())
    d = pl.read_parquet(tmp_path / "three" / "plans" / "fcr_share_daily.parquet").join(q, on="day")
    assert (d["fcr_eur_q"] - d["fcr_eur"]).abs().max() < 1e-6
    assert rep["fcr_exit_eur"].is_not_nan().all() and (rep["fcr_exit_eur"] >= 0).all()
    run3 = json.loads((tmp_path / "three" / "run.json").read_text())
    assert run3["outputs"]["replay.parquet"] and "two_market:run" in run3["upstream"]
    assert run3["replayed"]["mid_bid_rid"]["days"] >= 3
    # a changed two-market setting invalidates its results for the K calibration of the three-market model
    c2.write_text(c2.read_text().replace("lead: 2", "lead: 3"))
    with pytest.raises(SystemExit, match="lead"):
        cli.main(["run", "--model", "three_market", "calibrate", "--config", str(c3)])
