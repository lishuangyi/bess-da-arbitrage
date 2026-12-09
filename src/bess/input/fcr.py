"""German FCR capacity prices (regelleistung.net auction results), one row per day and 4-hour block.

Usage: python -m bess fcr fetch [--start 2021-01-01] [--end yesterday] [--pause 1.0] [--parse-only]

Source: the results overview of the daily FCR capacity auction on regelleistung.net (no login), one xlsx per
delivery day:
  https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview
      ?date=YYYY-MM-DD&exportFormat=xlsx&market=CAPACITY&productTypes=FCR
Six rows per day (products NEGPOS_00_04 ... NEGPOS_20_24, local time, symmetric), with the cross-border price and,
per country, demand, settlement capacity price and import/export. The German columns were called `DE_...` in
early files and `GERMANY_...` later; both are read. The price is the pay-as-cleared settlement price in EUR per MW
for the whole 4-hour product (the ISEA FCR index is reproduced with this unit, see bess experiment fcr).

Rules used by the experiments (verified 2026-12-02): auction D-1 08:00 (gate closure), six 4-hour symmetric
products, minimum bid 1 MW; a storage unit may offer P_VL <= P_max / 1.25 and must keep its stored energy within
[P_VL x h, E - P_VL x h], h = 0.25 h up to PQ-Bedingungen v1.05 and 1/3 h from v1.06 (bess.core.markets.fcr).

The xlsx export is the only format the source offers for the prices (its API client defines no other); the files
are read with polars (`pl.read_excel`, calamine engine) and everything after that is polars/parquet.
The tender list of the same site's JSON API (apps/crds/api/v2/tenders) gives each auction's gate closure, allocation
deadline and cancelled / fallback flags; it is stored next to the prices and checked: the results of delivery day D-1
are allocated by D-2 08:30, so they are known when bidding for D at D-1 08:00.

Raw files: data/fcr/raw/<day>.xlsx (kept, so --parse-only re-reads them). Tables: data/fcr/fcr_capacity_de.parquet,
data/fcr/tenders.parquet. Days without a complete first-auction German price (e.g. 2021-10-03: only a second auction, closing D-1 13:00, after
the DA results) are listed in data/fcr/missing.json and never interpolated; the battery bids in the first auction
only, on the same DA information as the DA gate closure (the DA prices of D are published at 13:00).
Time stamps: the first-auction gate closure is D-1 08:00 local throughout, but the API's stamps up to delivery day
2026-11-11 are that time converted to UTC twice (06:00 UTC = 07:00 CET in winter, 06:00 CEST in summer); from
2026-11-12 they are right (07:00 UTC = 08:00 CET). The allocation deadlines carry the same shift, so the check
that D-1 results are known before the gate closure of D holds either way; `check_tenders` counts both patterns.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests

from bess.core import calendar as cal
from bess.core.config import REPO_ROOT

API = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview"
TENDERS = "https://www.regelleistung.net/apps/crds/api/v2/tenders"
UA = {"User-Agent": "bess-research/0.1 (non-commercial research)"}
FCR_DIR = REPO_ROOT / "data" / "fcr"
TABLE = FCR_DIR / "fcr_capacity_de.parquet"
FIRST_DAY = dt.date(2021, 1, 1)
N_BLOCKS = 6
BLOCK_MINUTES = 240
P_FACTOR = 1.25                    # P_max >= 1.25 x P_VL (PQ-Bedingungen eq. 3.9)

_PRICE = re.compile(r"^(DE|GERMANY)_SETTLEMENTCAPACITY_PRICE")
_DEMAND = re.compile(r"^(DE|GERMANY)_DEMAND")
_PRODUCT = re.compile(r"^NEGPOS_(\d\d)_(\d\d)$")


# --------------------------------------------------------------------------- parsing (polars)

def parse_day(content: bytes, day: dt.date) -> pl.DataFrame:
    """The six German block prices of one results file (empty frame if the file has no data rows)."""
    import io

    raw = pl.read_excel(io.BytesIO(content), engine="calamine", infer_schema_length=0)   # all text; "-" = no value

    def num(c: str) -> pl.Expr:
        return pl.col(c).str.strip_chars().replace({"-": None, "": None}).cast(pl.Float64)

    empty = pl.DataFrame(schema={"day": pl.Date, "tender": pl.Int8, "block": pl.Int8, "product": pl.String,
                                 "price_eur_mw": pl.Float64,
                                 "demand_mw": pl.Float64, "crossborder_price_eur_mw": pl.Float64})
    if raw.height == 0:
        return empty
    price = [c for c in raw.columns if _PRICE.match(c)]
    demand = [c for c in raw.columns if _DEMAND.match(c)]
    cross = [c for c in raw.columns if c.startswith("CROSSBORDER_SETTLEMENTCAPACITY_PRICE")]
    if len(price) != 1:
        raise ValueError(f"{day}: expected one German price column, got {raw.columns}")
    df = raw.filter(pl.col("PRODUCTNAME").is_not_null()).select(
        pl.col("DATE_FROM").str.slice(0, 10).str.to_date().alias("day"),
        (num("TENDER_NUMBER").cast(pl.Int8) if "TENDER_NUMBER" in raw.columns else pl.lit(1, pl.Int8)).alias("tender"),
        pl.col("PRODUCTNAME").cast(pl.String).alias("product"),
        num(price[0]).alias("price_eur_mw"),
        (num(demand[0]) if demand else pl.lit(None, pl.Float64)).alias("demand_mw"),
        (num(cross[0]) if cross else pl.lit(None, pl.Float64)).alias("crossborder_price_eur_mw"))
    hh = df["product"].str.extract_groups(_PRODUCT.pattern)
    if hh.struct.field("1").null_count():
        raise ValueError(f"{day}: unexpected products {df['product'].to_list()}")
    h0, h1 = hh.struct.field("1").cast(pl.Int32), hh.struct.field("2").cast(pl.Int32)
    if ((h1 - h0) != 4).any() or (h0 % 4 != 0).any():
        raise ValueError(f"{day}: products are not 4-hour blocks: {df['product'].to_list()}")
    if (df["day"] != day).any():
        raise ValueError(f"{day}: file is for {df['day'].unique().to_list()}")
    df = df.with_columns((h0 // 4).cast(pl.Int8).alias("block")).select(empty.columns).sort("tender", "block")
    for k, g in df.group_by("tender"):
        if sorted(g["block"].to_list()) != list(range(N_BLOCKS)):
            raise ValueError(f"{day}: tender {k[0]} has blocks {g['block'].to_list()}")
    return df


def first_auction_complete(df: pl.DataFrame) -> bool:
    """True if the D-1 morning auction (tender 1) has a German price for all six blocks."""
    first = df.filter(pl.col("tender") == 1)
    return first.height == N_BLOCKS and first["price_eur_mw"].null_count() == 0


# --------------------------------------------------------------------------- download

def fetch(start: dt.date, end: dt.date, pause_s: float = 1.0, raw_dir: Path | None = None) -> int:
    raw_dir = raw_dir or FCR_DIR / "raw"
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
                                           "productTypes": "FCR"}, headers=UA, timeout=60)
                    r.raise_for_status()
                    break
                except requests.RequestException as e:
                    if attempt == 2:
                        raise
                    print(f"  {d}: {e}; retry", flush=True)
                    time.sleep(10 * (attempt + 1))
            if r.content[:2] != b"PK":
                raise RuntimeError(f"{d}: not an xlsx file ({r.headers.get('content-type')}): {r.content[:200]!r}")
            f.write_bytes(r.content)
            n += 1
            if n % 100 == 0:
                print(f"  {n} files, at {d}", flush=True)
            time.sleep(pause_s)
    return n


def fetch_tenders(start: dt.date, end: dt.date, out: Path | None = None) -> pl.DataFrame:
    """FCR capacity tenders (one per delivery day) from the JSON API, one request per year."""
    out = out or FCR_DIR / "tenders.parquet"
    frames = []
    with requests.Session() as s:
        for y in range(start.year, end.year + 1):
            a, b = max(start, dt.date(y, 1, 1)), min(end, dt.date(y, 12, 31))
            r = s.get(TENDERS, params={"from": str(a), "to": str(b), "productTypes": "FCR", "markets": "CAPACITY",
                                       "pageSize": 1000}, headers=UA, timeout=60)
            r.raise_for_status()
            frames.append(pl.DataFrame(r.json(), infer_schema_length=None))
            time.sleep(1.0)
    ts = ["gateOpenTime", "gateClosureTime", "allocationDeadline"]
    df = (pl.concat(frames, how="diagonal_relaxed")
          .with_columns(pl.col("periodFrom").str.to_date().alias("day"),
                        *[pl.col(c).str.to_datetime(time_zone="UTC") for c in ts])
          .sort("day"))
    df.write_parquet(out)
    return df


def check_tenders(tenders: pl.DataFrame) -> dict:
    """Information rule check: the results of delivery day D-1 must be allocated before D-1 08:00 local (the FCR
    gate closure for D). Returns counts; raises if a tender breaks the rule."""
    t = tenders.filter(pl.col("tenderType") == "DAILY")
    nxt_gc = t.select("day", "gateClosureTime").with_columns((pl.col("day") - pl.duration(days=1)).alias("prev"))
    j = t.select(pl.col("day").alias("prev"), "allocationDeadline").join(nxt_gc, on="prev", how="inner")
    late = j.filter(pl.col("allocationDeadline") >= pl.col("gateClosureTime"))
    if late.height:
        raise RuntimeError(f"results allocated after the next gate closure: {late.head()}")
    gc_local = t["gateClosureTime"].dt.convert_time_zone(cal.TZ)
    # first auctions: official D-1 08:00 local, or that time converted to UTC twice (the API's stamps up to 2026-11-11)
    d1 = t.filter(pl.col("iterationNumber") == 1).with_columns(
        (pl.col("day") - pl.duration(days=1)).cast(pl.Datetime("us")).dt.offset_by("8h")
        .dt.replace_time_zone(cal.TZ).dt.convert_time_zone("UTC").alias("official"))
    shift = d1.with_columns((pl.col("official").dt.replace_time_zone(None).dt.replace_time_zone(cal.TZ)
                             .dt.convert_time_zone("UTC")).alias("twice"))
    n_official = int((shift["gateClosureTime"] == shift["official"]).sum())
    n_twice = int((shift["gateClosureTime"] == shift["twice"]).sum())
    if n_official + n_twice != d1.height:
        odd = shift.filter((pl.col("gateClosureTime") != pl.col("official")) & (pl.col("gateClosureTime") != pl.col("twice")))
        raise RuntimeError(f"first-auction gate closure neither D-1 08:00 local nor its double UTC shift: {odd.head()}")
    return {"first_auction_gc_0800_local": n_official, "first_auction_gc_shifted_twice": n_twice,
            "tenders": t.height, "cancelled": int(t["isCancelled"].sum()), "fallback": int(t["fallback"].sum()),
            "multiple_per_day": int(t.group_by("day").len().filter(pl.col("len") > 1).height),
            "gate_closure_local": sorted({f"D-{(d - g.date()).days} {g:%H:%M}"
                                         for d, g in zip(t["day"].to_list(), gc_local.to_list())}),
            "max_allocation_after_gc_min": float((t["allocationDeadline"] - t["gateClosureTime"])
                                                 .dt.total_minutes().max())}


def build_table(raw_dir: Path | None = None, out: Path | None = None) -> pl.DataFrame:
    raw_dir, out = raw_dir or FCR_DIR / "raw", out or TABLE
    frames, missing = [], []
    for f in sorted(raw_dir.glob("*.xlsx")):
        d = cal.to_date(f.stem)
        got = parse_day(f.read_bytes(), d)
        if got.height:
            frames.append(got)
        if not first_auction_complete(got):
            missing.append(str(d))
    df = pl.concat(frames).sort("day", "tender", "block")
    df.write_parquet(out)
    (out.parent / "missing.json").write_text(json.dumps({"days_without_results": missing}, indent=1))
    return df


# --------------------------------------------------------------------------- access

class FCRPrices:
    """German FCR settlement prices (EUR/MW per 4-hour block) by delivery day."""

    def __init__(self, df: pl.DataFrame):
        # the D-1 08:00 auction (tender 1); on some days of 2024 a second auction (D-1 afternoon) bought the rest
        df = df.filter(pl.col("tender") == 1) if "tender" in df.columns else df
        full = df.group_by("day").agg((pl.col("price_eur_mw").is_not_null().sum() == N_BLOCKS).alias("ok"))
        self.df = df.join(full.filter("ok").select("day"), on="day").sort("day", "block")  # complete days only
        self._by_day = {d: g.sort("block")["price_eur_mw"].to_numpy()
                        for (d,), g in self.df.group_by(["day"], maintain_order=True)}
        self.days = sorted(self._by_day)

    @classmethod
    def load(cls, path: Path | None = None) -> "FCRPrices":
        path = path or TABLE
        if not Path(path).exists():
            raise SystemExit(f"{path} missing - run `python -m bess fcr fetch`")
        return cls(pl.read_parquet(path))

    def has(self, day) -> bool:
        return cal.to_date(day) in self._by_day

    def realised(self, day) -> np.ndarray:
        """Settlement prices of the six blocks of `day` (for settlement and perfect foresight only)."""
        return self._by_day[cal.to_date(day)].copy()

    def known_for(self, day, lookback: int) -> dict[dt.date, np.ndarray]:
        """Results usable when bidding for delivery day D at D-1 08:00: delivery days D-lookback .. D-1 (those were
        auctioned on D-2 08:00 or earlier, so their results are out). Missing days are left out."""
        d = cal.to_date(day)
        out = {}
        for k in range(1, lookback + 1):
            x = d - dt.timedelta(days=k)
            if x in self._by_day:
                out[x] = self._by_day[x].copy()
        return out


def block_of_steps(day, dt_h: float) -> np.ndarray:
    """FCR block (0..5) of every delivery period of `day`, by local wall-clock time (00-04 ... 20-24). On the DST days
    block 0 has 3 or 5 hours."""
    return (cal.day_local_minutes(day, dt_h) // BLOCK_MINUTES).astype(int)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default=str(FIRST_DAY))
    ap.add_argument("--end", default=None, help="last delivery day (default: today, Berlin)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--parse-only", action="store_true", help="rebuild the table from data/fcr/raw only")
    args = ap.parse_args(argv)
    end = cal.to_date(args.end) if args.end else dt.datetime.now(cal.ZONE).date()
    if not args.parse_only:
        n = fetch(cal.to_date(args.start), end, args.pause)
        print(f"downloaded {n} new files", flush=True)
    if not args.parse_only:
        tenders = fetch_tenders(cal.to_date(args.start), end)
    else:
        tenders = pl.read_parquet(FCR_DIR / "tenders.parquet")
    print("tenders:", check_tenders(tenders), flush=True)
    df = build_table()
    miss = json.loads((FCR_DIR / "missing.json").read_text())["days_without_results"]
    print(f"-> {TABLE}: {df.height} rows, {df['day'].n_unique()} days {df['day'].min()}..{df['day'].max()}; "
          f"{len(miss)} days without results {miss[:10]}{' ...' if len(miss) > 10 else ''}")
    print("days with a second auction:", df.filter(pl.col("tender") > 1)["day"].n_unique())
    print(df.filter(pl.col("tender") == 1).group_by(pl.col("day").dt.year().alias("year")).agg(
        pl.col("price_eur_mw").mean().round(2).alias("mean_eur_mw_block"),
        pl.col("price_eur_mw").median().round(2).alias("median"), pl.len().alias("rows")).sort("year"))


if __name__ == "__main__":
    main()
