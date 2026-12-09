"""German aFRR capacity auction results per direction and 4-hour block (regelleistung.net).

Usage: python -m bess afrr fetch [--start 2022-06-01] [--end today] [--pause 1.0] [--parse-only]

Source: https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview
            ?date=YYYY-MM-DD&exportFormat=xlsx&market=CAPACITY&productTypes=aFRR
One xlsx per delivery day (data/afrr/raw/<day>.xlsx): products POS_HH_HH and NEG_HH_HH (six 4-hour blocks, local time),
German minimum / average / marginal capacity price in (EUR/MW)/h, allocated volume and offered volume.

Market rules used downstream (bess.planning):
- capacity auction D-1 09:00 local (after the FCR auction at 08:00), pay-as-bid, one product per direction and block;
- capacity price unit (EUR/MW)/h: a block pays price x 4 h x MW;
- aFRR energy is a separate market (bids until 25 minutes before the quarter hour, cleared in PICASSO at a 4-second
  cross-border marginal price); its activation is replayed in bess.delivery.

Stored: data/afrr/afrr_capacity_de.parquet with day, direction ("POS"/"NEG"), block 0..5, min/avg/marginal price
(EUR/MW/h), allocated_mw, offered_mw.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests

from bess.core import calendar as cal
from bess.core.config import REPO_ROOT

API = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview"
UA = {"User-Agent": "bess-research/0.1 (non-commercial research)"}
AFRR_DIR = REPO_ROOT / "data" / "afrr"
TABLE = AFRR_DIR / "afrr_capacity_de.parquet"
FIRST_DAY = dt.date(2022, 6, 1)
_PRODUCT = re.compile(r"^(POS|NEG)_(\d\d)_(\d\d)$")
COLS = {"min": "GERMANY_MIN_CAPACITY_PRICE_[(EUR/MW)/h]", "avg": "GERMANY_AVERAGE_CAPACITY_PRICE_[(EUR/MW)/h]",
        "marginal": "GERMANY_MARGINAL_CAPACITY_PRICE_[(EUR/MW)/h]", "allocated_mw": "GERMANY_ALLOCATED_VOLUME_[MW]",
        "offered_mw": "GERMANY_SUM_OF_OFFERED_CAPACITY_[MW]"}
SCHEMA = {"day": pl.Date, "direction": pl.String, "block": pl.Int8, "min": pl.Float64, "avg": pl.Float64,
          "marginal": pl.Float64, "allocated_mw": pl.Float64, "offered_mw": pl.Float64}


def parse_day(content: bytes, day: dt.date) -> pl.DataFrame:
    raw = pl.read_excel(io.BytesIO(content), engine="calamine", infer_schema_length=0)
    if raw.height == 0:
        return pl.DataFrame(schema=SCHEMA)

    def num(c: str) -> pl.Expr:
        if c not in raw.columns:
            return pl.lit(None, pl.Float64)
        return pl.col(c).str.strip_chars().replace({"-": None, "": None}).cast(pl.Float64)

    df = raw.filter(pl.col("PRODUCT").is_not_null()).select(
        pl.col("DATE_FROM").str.slice(0, 10).str.to_date().alias("day"), pl.col("PRODUCT").alias("product"),
        *[num(c).alias(k) for k, c in COLS.items()])
    g = df["product"].str.extract_groups(_PRODUCT.pattern)
    if g.struct.field("1").null_count():
        raise ValueError(f"{day}: unexpected products {df['product'].to_list()}")
    h0, h1 = g.struct.field("2").cast(pl.Int32), g.struct.field("3").cast(pl.Int32)
    h1 = pl.Series(np.where(h1.to_numpy() == 0, 24, h1.to_numpy()))
    if ((h1 - h0) != 4).any() or (h0 % 4 != 0).any():
        raise ValueError(f"{day}: products are not 4-hour blocks: {df['product'].to_list()}")
    if (df["day"] != day).any():
        raise ValueError(f"{day}: file is for {df['day'].unique().to_list()}")
    out = df.with_columns(g.struct.field("1").alias("direction"), (h0 // 4).cast(pl.Int8).alias("block"))
    out = out.select(list(SCHEMA)).sort("direction", "block")
    if out.height != 12:
        raise ValueError(f"{day}: expected 12 products, got {out.height}")
    return out


def fetch(start: dt.date, end: dt.date, pause_s: float = 1.0) -> int:
    raw_dir = AFRR_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with requests.Session() as s:
        for d in cal.daterange(start, end):
            f = raw_dir / f"{d}.xlsx"
            if f.exists() and f.stat().st_size > 0:
                continue
            for attempt in range(3):
                try:
                    r = s.get(API, params={"date": str(d), "exportFormat": "xlsx", "market": "CAPACITY",
                                           "productTypes": "aFRR"}, headers=UA, timeout=60)
                    r.raise_for_status()
                    break
                except requests.RequestException as e:
                    if attempt == 2:
                        raise
                    print(f"  {d}: {e}; retry", flush=True)
                    time.sleep(10 * (attempt + 1))
            if r.content[:2] != b"PK":
                raise RuntimeError(f"{d}: not an xlsx file: {r.content[:200]!r}")
            f.write_bytes(r.content)
            n += 1
            if n % 100 == 0:
                print(f"  {n} files, at {d}", flush=True)
            time.sleep(pause_s)
    return n


def build_table() -> pl.DataFrame:
    frames, bad = [], []
    for f in sorted((AFRR_DIR / "raw").glob("*.xlsx")):
        d = dt.date.fromisoformat(f.stem)
        try:
            frames.append(parse_day(f.read_bytes(), d))
        except ValueError as e:
            bad.append(f"{d}: {e}")
    df = pl.concat(frames).sort("day", "direction", "block")
    df.write_parquet(TABLE)
    print(f"{TABLE}: {df.height} rows, {df['day'].n_unique()} days {df['day'].min()}..{df['day'].max()}; "
          f"{len(bad)} files not parsed" + (f" (first: {bad[0]})" if bad else ""))
    return df


class AFRRPrices:
    """Capacity prices per (day, direction) as arrays of six blocks."""

    def __init__(self, df: pl.DataFrame):
        self.table = {}
        for (d, di), g in df.group_by("day", "direction"):
            g = g.sort("block")
            if g.height == 6:
                self.table[(d, di)] = {k: g[k].to_numpy().astype(float) for k in ("min", "avg", "marginal")}

    @classmethod
    def load(cls, path: Path | None = None) -> "AFRRPrices":
        return cls(pl.read_parquet(path or TABLE))

    def has(self, day) -> bool:
        return (day, "POS") in self.table and (day, "NEG") in self.table

    def get(self, day, direction: str, kind: str = "avg") -> np.ndarray:
        return self.table[(day, direction)][kind]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default=str(FIRST_DAY))
    ap.add_argument("--end", default=None, help="default: today")
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.parse_only:
        end = cal.to_date(args.end) if args.end else dt.date.today()
        print(f"fetched {fetch(cal.to_date(args.start), end, args.pause)} new files", flush=True)
    build_table()


if __name__ == "__main__":
    main()
