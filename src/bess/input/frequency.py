"""Grid frequency at 1-second resolution (Energy-Charts, measurement point DE-Freiburg) and the FCR activation it implies.

Usage: python -m bess frequency fetch [--start 2022-06-01] [--end yesterday] [--pause 3.0] [--parse-only]

Source: https://api.energy-charts.info/v2/frequency?region=DE-Freiburg&start=...&end=... (1 s, Hz, UTC time stamps;
licence CC BY 4.0, attribution energy-charts.info). One request per local delivery day; "no content available" days
are listed in data/frequency/missing.json. The API rate-limits (HTTP 429): the fetch waits and retries.

Stored: data/frequency/raw/<day>.parquet (ts UTC, f_hz as float32) and data/frequency/activation_qh.parquet with,
per quarter hour (UTC start), the FCR activation of a unit offering 1 MW:
  a(t) = -(f(t) - 50 Hz) / 0.2 Hz, set to 0 inside the +-10 mHz deadband, clipped to [-1, 1]
         (positive = the unit discharges, frequency below 50 Hz; full activation at +-200 mHz, PQ-Bedingungen);
  up_mwh = sum max(a, 0) x 1 s, down_mwh = sum max(-a, 0) x 1 s (MWh per MW offered), n_s = seconds with data,
  max_abs = max |a|.
Missing seconds are not filled; quarter hours with less than 90 % coverage are kept with their n_s so users can drop them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np
import polars as pl
import requests

from bess.core import calendar as cal
from bess.core.config import REPO_ROOT

API = "https://api.energy-charts.info/v2/frequency"
UA = {"User-Agent": "bess-research/0.1 (non-commercial research)"}
FREQ_DIR = REPO_ROOT / "data" / "frequency"
TABLE = FREQ_DIR / "activation_qh.parquet"
DEADBAND_HZ = 0.010
FULL_HZ = 0.200


def activation(f_hz: np.ndarray) -> np.ndarray:
    """FCR activation per MW offered (positive = discharge) for frequencies in Hz."""
    df = np.asarray(f_hz, float) - 50.0
    a = np.clip(-df / FULL_HZ, -1.0, 1.0)
    a[np.abs(df) <= DEADBAND_HZ] = 0.0
    return a


def parse(payload: dict) -> pl.DataFrame:
    rows = payload.get("data") or payload.get("values") or []
    if not rows:
        return pl.DataFrame(schema={"ts": pl.Datetime("us", "UTC"), "f_hz": pl.Float32})
    ts = [r["timestamp"] for r in rows]
    f = [r["values"]["frequency"] for r in rows]
    return (pl.DataFrame({"ts": ts, "f_hz": f}, schema_overrides={"f_hz": pl.Float64})
            .with_columns(pl.col("ts").str.to_datetime(time_zone="UTC", time_unit="us"), pl.col("f_hz").cast(pl.Float32))
            .drop_nulls().unique("ts").sort("ts"))


def fetch_day(s: requests.Session, day: dt.date, pause_s: float) -> pl.DataFrame | None:
    """1-second frequency of one local day; None if the source has no data for it."""
    a, b = cal.day_start_utc(day), cal.day_start_utc(day + dt.timedelta(days=1))
    params = {"region": "DE-Freiburg", "start": a.strftime("%Y-%m-%dT%H:%MZ"),
              "end": (b - dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    wait = max(pause_s, 5.0)
    for _ in range(12):
        try:
            r = s.get(API, params=params, headers=UA, timeout=120)
        except (requests.Timeout, requests.ConnectionError):      # transient: wait and retry
            time.sleep(wait)
            wait = min(wait * 2, 600)
            continue
        if r.status_code == 429 or (r.status_code == 200 and r.text.startswith("Too Many")):
            time.sleep(wait)
            wait = min(wait * 2, 600)
            continue
        if r.text.strip().startswith("no content"):
            return None
        r.raise_for_status()
        return parse(r.json())
    raise RuntimeError(f"{day}: still rate-limited or timing out after retries")


def quarter_hours(raw: pl.DataFrame) -> pl.DataFrame:
    a = activation(raw["f_hz"].to_numpy())
    return (raw.with_columns(pl.Series("a", a)).group_by(pl.col("ts").dt.truncate("15m").alias("qh_utc"))
            .agg((pl.col("a").clip(lower_bound=0).sum() / 3600).alias("up_mwh"),
                 ((-pl.col("a")).clip(lower_bound=0).sum() / 3600).alias("down_mwh"),
                 pl.len().alias("n_s"), pl.col("a").abs().max().alias("max_abs")).sort("qh_utc"))


def build_table() -> pl.DataFrame:
    files = sorted((FREQ_DIR / "raw").glob("*.parquet"))
    df = pl.concat([quarter_hours(pl.read_parquet(f)) for f in files]).sort("qh_utc")
    df.write_parquet(TABLE)
    print(f"{TABLE}: {df.height} quarter hours from {len(files)} days, "
          f"{df['qh_utc'].min()} .. {df['qh_utc'].max()}; coverage >= 90 %: {(df['n_s'] >= 810).mean():.3f}")
    return df


def fetch(start: dt.date, end: dt.date, pause_s: float = 3.0) -> None:
    raw_dir = FREQ_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    miss_path = FREQ_DIR / "missing.json"
    missing = set(json.loads(miss_path.read_text())) if miss_path.exists() else set()
    s = requests.Session()
    n = 0
    for day in cal.daterange(start, end):
        out = raw_dir / f"{day}.parquet"
        if out.exists() or str(day) in missing:
            continue
        df = fetch_day(s, day, pause_s)
        if df is None or df.is_empty():
            missing.add(str(day))
            miss_path.write_text(json.dumps(sorted(missing), indent=0))
        else:
            df.write_parquet(out, compression="zstd")
        n += 1
        if n % 25 == 0:
            print(f"  {day}: {n} days fetched, {len(missing)} without data", flush=True)
        time.sleep(pause_s)
    print(f"fetched {n} days; {len(missing)} days without data", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2022-06-01")
    ap.add_argument("--end", default=None, help="default: yesterday")
    ap.add_argument("--pause", type=float, default=3.0, help="seconds between requests")
    ap.add_argument("--parse-only", action="store_true", help="only rebuild the quarter-hour table")
    args = ap.parse_args(argv)
    if not args.parse_only:
        end = cal.to_date(args.end) if args.end else dt.date.today() - dt.timedelta(days=1)
        fetch(cal.to_date(args.start), end, args.pause)
    build_table()


if __name__ == "__main__":
    main()
