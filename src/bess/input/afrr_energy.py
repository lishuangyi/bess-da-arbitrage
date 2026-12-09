"""German aFRR energy market data: activated volumes per quarter hour and the anonymous energy merit order.

Usage:
  python -m bess afrr-energy activated [--start 2022-01-01] [--end tomorrow]
  python -m bess afrr-energy operational [--start 2022-01-01] [--end tomorrow]
  python -m bess afrr-energy bids [--start 2022-06-22] [--end today] [--pause 1.0] [--parse-only]

1) Activated aFRR, Germany, MW (quarter-hour mean of the activated power, positive and negative direction), from the
   public CSV download of netztransparenz.de ("Aktivierte aFRR"; no account needed):
     https://www.netztransparenz.de/DesktopModules/LotesCharts/CsvDownloadHandler.ashx?request=<base64 JSON>
   The quality-assured series (product 1) is used where present, the operational series (product 2) for the recent
   weeks it does not cover yet. Times are requested in UTC.
   Stored: data/afrr/activated_qh.parquet with ts_utc, pos_mw, neg_mw, quality_assured.
   The operational series alone (what is published at a gate; the quality-assured version follows by the 20th working
   day of the next month): data/afrr/activated_qh_operational.parquet (ts_utc, pos_mw, neg_mw), written by
   `python -m bess afrr-energy operational`; used for the point-in-time K of the three-market model.

2) Anonymous aFRR energy bids per delivery day (regelleistung.net, market ENERGY, from 2020-11):
     https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/anonymousresults
         ?date=YYYY-MM-DD&exportFormat=xlsx&market=ENERGY&productTypes=aFRR
   One xlsx per day (data/afrr/energy_raw/<day>.xlsx, about 4 MB): products POS_001..NEG_096 (local quarter hours;
   92 / 100 on clock-change days), energy price, payment direction, offered MW. Prices are converted to what the
   provider receives (GRID_TO_PROVIDER: +price, PROVIDER_TO_GRID: -price); the TSOs activate the lowest received
   price first in both directions. Stored per day: data/afrr/energy_bids/<day>.parquet with direction, q (local
   quarter index), country (DE; AT bids appear in the common merit order of the former AT/DE cooperation), ts_utc,
   price_rx (EUR/MWh), mw (offered MW summed over bids with the same price), sorted by
   direction, q, price_rx.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import re
import time

import polars as pl
import requests

from bess.core import calendar as cal
from bess.core.config import REPO_ROOT

AFRR_DIR = REPO_ROOT / "data" / "afrr"
ACTIVATED = AFRR_DIR / "activated_qh.parquet"
ACTIVATED_OP = AFRR_DIR / "activated_qh_operational.parquet"
BIDS_DIR = AFRR_DIR / "energy_bids"
RAW_DIR = AFRR_DIR / "energy_raw"
NTP_CSV = "https://www.netztransparenz.de/DesktopModules/LotesCharts/CsvDownloadHandler.ashx"
RL_ANON = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/anonymousresults"
UA = {"User-Agent": "bess-research/0.1 (non-commercial research)"}
_PRODUCT = re.compile(r"^(POS|NEG)_(\d{3})$")
BID_SCHEMA = {"country": pl.String, "direction": pl.String, "q": pl.Int16, "ts_utc": pl.Datetime("us", "UTC"), "price_rx": pl.Float64,
              "mw": pl.Float64}


# --- activated volumes (netztransparenz.de) ---------------------------------------------------------------------------
def _ntp_request(product_id: int, start: dt.date, end: dt.date) -> str:
    settings = {"DataType": 20, "ProduktId": product_id, "CultureName": "en-US", "Title": "aFRR", "DiagramType": "line",
                "TimeInterval": 15, "DataUnit": "MW", "CsvColumns": ["50Hertz", "Amprion", "TenneT TSO", "TransnetBW"],
                "TsoIds": [0, 1, 2, 3, 4], "NrvDirection": 3, "WebApiRoute": "",
                "WebApiBaseUri": "https://lotes-UNB-svc-netzt.corp.transmission-it.de/StatistikApi/"}
    req = {"LocalFrom": str(start), "LocalTo": str(end), "ResultTimeZone": "utc", "Settings": settings}
    return base64.b64encode(json.dumps(req, separators=(",", ":")).encode()).decode()


def _ntp_csv(product_id: int, start: dt.date, end: dt.date) -> pl.DataFrame:
    for attempt in range(3):
        try:
            r = requests.get(NTP_CSV, params={"request": _ntp_request(product_id, start, end)}, headers=UA, timeout=600)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 2:
                raise
            print(f"  netztransparenz {product_id}: {e}; retry", flush=True)
            time.sleep(20 * (attempt + 1))
    if "csv" not in (r.headers.get("content-type") or ""):
        raise RuntimeError(f"netztransparenz {product_id}: not a CSV: {r.content[:200]!r}")
    df = pl.read_csv(io.BytesIO(r.content), separator=";", infer_schema_length=0, encoding="utf8-lossy")
    df = df.rename({c: c.lstrip("﻿") for c in df.columns})
    need = ["Datum", "von", "Einheit", "Deutschland pos", "Deutschland neg"]
    if any(c not in df.columns for c in need):
        raise RuntimeError(f"netztransparenz {product_id}: unexpected columns {df.columns}")
    if set(df["Einheit"].drop_nulls().unique().to_list()) - {"MW"}:
        raise RuntimeError(f"netztransparenz {product_id}: unexpected units {df['Einheit'].unique().to_list()}")

    def num(c: str) -> pl.Expr:
        return pl.col(c).str.strip_chars().replace({"": None, "-": None, "N.A.": None}).cast(pl.Float64)

    return df.select(
        (pl.col("Datum") + " " + pl.col("von")).str.to_datetime("%Y-%m-%d %H:%M", time_zone="UTC").alias("ts_utc"),
        num("Deutschland pos").alias("pos_mw"), num("Deutschland neg").alias("neg_mw"))


def fetch_activated(start: dt.date, end: dt.date) -> pl.DataFrame:
    """Quality-assured series where present, else the operational series; one request per calendar year."""
    parts = {1: [], 2: []}
    y = start.year
    while dt.date(y, 1, 1) <= end:
        a, b = max(start, dt.date(y, 1, 1)), min(end, dt.date(y + 1, 1, 1))
        for pid in (1, 2):
            parts[pid].append(_ntp_csv(pid, a, b))
            time.sleep(2)
        print(f"  {y}: fetched", flush=True)
        y += 1
    qa = pl.concat(parts[1]).unique("ts_utc", keep="last").drop_nulls(["pos_mw", "neg_mw"])
    op = pl.concat(parts[2]).unique("ts_utc", keep="last").drop_nulls(["pos_mw", "neg_mw"])
    df = pl.concat([qa.with_columns(pl.lit(True).alias("quality_assured")),
                    op.join(qa.select("ts_utc"), on="ts_utc", how="anti")
                      .with_columns(pl.lit(False).alias("quality_assured"))]).sort("ts_utc")
    if (df["ts_utc"].diff().drop_nulls() <= dt.timedelta(0)).any():
        raise RuntimeError("activated aFRR: timestamps not strictly increasing")
    if (df["pos_mw"] < 0).any() or (df["neg_mw"] < 0).any():
        raise RuntimeError("activated aFRR: negative values (direction convention changed?)")
    ACTIVATED.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(ACTIVATED)
    n_exp = int((df["ts_utc"].max() - df["ts_utc"].min()) / dt.timedelta(minutes=15)) + 1
    print(f"{ACTIVATED}: {df.height} quarter hours ({n_exp - df.height} missing) {df['ts_utc'].min()} .. "
          f"{df['ts_utc'].max()}; quality-assured to {df.filter('quality_assured')['ts_utc'].max()}")
    return df


def fetch_operational(start: dt.date, end: dt.date) -> pl.DataFrame:
    """The operational series (product 2) alone, one request per calendar year."""
    parts, y = [], start.year
    while dt.date(y, 1, 1) <= end:
        parts.append(_ntp_csv(2, max(start, dt.date(y, 1, 1)), min(end, dt.date(y + 1, 1, 1))))
        time.sleep(2)
        y += 1
    op = pl.concat(parts).unique("ts_utc", keep="last").drop_nulls(["pos_mw", "neg_mw"]).sort("ts_utc")
    if (op["pos_mw"] < 0).any() or (op["neg_mw"] < 0).any():
        raise RuntimeError("operational aFRR: negative values")
    op.write_parquet(ACTIVATED_OP)
    print(f"{ACTIVATED_OP}: {op.height} quarter hours {op['ts_utc'].min()} .. {op['ts_utc'].max()}")
    return op


def activated_table(series: str = "qa") -> pl.DataFrame:
    """Activated aFRR per quarter: "qa" the stored series (quality-assured where present), "operational" the
    operational series alone (a quarter it lacks has no activation data: counted by the replay, never filled with
    the later quality-assured value)."""
    if series == "qa":
        return pl.read_parquet(ACTIVATED).select("ts_utc", "pos_mw", "neg_mw")
    if series != "operational":
        raise ValueError(f"unknown activation series {series!r}")
    if not ACTIVATED_OP.exists():
        raise SystemExit(f"{ACTIVATED_OP} missing (python -m bess afrr-energy operational)")
    return pl.read_parquet(ACTIVATED_OP).select("ts_utc", "pos_mw", "neg_mw")


# --- anonymous energy bids (regelleistung.net) ------------------------------------------------------------------------
def parse_bids(content: bytes, day: dt.date) -> pl.DataFrame:
    raw = pl.read_excel(io.BytesIO(content), engine="calamine", infer_schema_length=0)
    if raw.height == 0:
        return pl.DataFrame(schema=BID_SCHEMA)
    need = ["DELIVERY_DATE", "PRODUCT", "ENERGY_PRICE_[EUR/MWh]", "ENERGY_PRICE_PAYMENT_DIRECTION",
            "OFFERED_CAPACITY_[MW]"]
    if any(c not in raw.columns for c in need):
        raise ValueError(f"{day}: unexpected columns {raw.columns}")
    raw = raw.filter(pl.col("PRODUCT").is_not_null())
    if "COUNTRY" not in raw.columns:
        raw = raw.with_columns(pl.lit("DE").alias("COUNTRY"))
    if set(raw["COUNTRY"].drop_nulls().unique().to_list()) - {"DE", "AT"} or raw["COUNTRY"].null_count():
        raise ValueError(f"{day}: bids from {raw['COUNTRY'].unique().to_list()}")
    dates = set(raw["DELIVERY_DATE"].str.slice(0, 10).unique().to_list())
    if dates != {str(day)}:
        raise ValueError(f"{day}: file is for {sorted(dates)}")
    pay = set(raw["ENERGY_PRICE_PAYMENT_DIRECTION"].unique().to_list())
    if pay - {"GRID_TO_PROVIDER", "PROVIDER_TO_GRID"}:
        raise ValueError(f"{day}: unexpected payment directions {pay}")
    g = raw["PRODUCT"].str.extract_groups(_PRODUCT.pattern)
    if g.struct.field("1").null_count():
        raise ValueError(f"{day}: unexpected products {raw['PRODUCT'].unique().to_list()[:5]}")
    n_q = round(cal.day_hours(day) * 4)
    q = g.struct.field("2").cast(pl.Int16) - 1
    if q.min() < 0 or q.max() >= n_q:
        raise ValueError(f"{day}: product index outside 1..{n_q}")
    price = pl.col("ENERGY_PRICE_[EUR/MWh]").str.strip_chars().cast(pl.Float64)
    df = raw.select(
        pl.col("COUNTRY").alias("country"), g.struct.field("1").alias("direction"), q.alias("q"),
        pl.when(pl.col("ENERGY_PRICE_PAYMENT_DIRECTION") == "GRID_TO_PROVIDER").then(price).otherwise(-price)
          .alias("price_rx"),
        pl.col("OFFERED_CAPACITY_[MW]").str.strip_chars().cast(pl.Float64).alias("mw"))
    t0 = cal.day_start_utc(day)
    df = (df.group_by("country", "direction", "q", "price_rx").agg(pl.col("mw").sum())
            .with_columns((pl.lit(t0).dt.replace_time_zone("UTC") + pl.duration(minutes=15 * pl.col("q").cast(pl.Int64)))
                          .dt.cast_time_unit("us").alias("ts_utc"))
            .select(list(BID_SCHEMA)).sort("direction", "q", "price_rx", "country"))
    return df            # products without bids (a few quarters on some days) are simply absent


def fetch_bids(start: dt.date, end: dt.date, pause_s: float = 1.0, parse_only: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BIDS_DIR.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    with requests.Session() as s:
        for d in cal.daterange(start, end):
            f, out = RAW_DIR / f"{d}.xlsx", BIDS_DIR / f"{d}.parquet"
            if out.exists():
                continue
            if not (f.exists() and f.stat().st_size > 0):
                if parse_only:
                    continue
                for attempt in range(4):
                    try:
                        r = s.get(RL_ANON, params={"date": str(d), "exportFormat": "xlsx", "market": "ENERGY",
                                                   "productTypes": "aFRR"}, headers=UA, timeout=180)
                        r.raise_for_status()
                        break
                    except requests.RequestException as e:
                        if attempt == 3:
                            raise
                        print(f"  {d}: {e}; retry", flush=True)
                        time.sleep(15 * (attempt + 1))
                if r.content[:2] != b"PK":
                    raise RuntimeError(f"{d}: not an xlsx file: {r.content[:200]!r}")
                f.write_bytes(r.content)
                time.sleep(pause_s)
            try:
                parse_bids(f.read_bytes(), d).write_parquet(out)
            except ValueError as e:
                bad += 1
                print(f"  {d}: not parsed: {e}", flush=True)
            n += 1
            if n % 50 == 0:
                print(f"  {n} days, at {d} ({bad} not parsed)", flush=True)
    print(f"bids: {n} days processed, {bad} not parsed; {len(list(BIDS_DIR.glob('*.parquet')))} day files in {BIDS_DIR}")


def load_bids(day: dt.date) -> pl.DataFrame | None:
    f = BIDS_DIR / f"{day}.parquet"
    return pl.read_parquet(f) if f.exists() else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("activated", "operational"):
        a = sub.add_parser(name)
        a.add_argument("--start", default="2022-01-01")
        a.add_argument("--end", default=str(dt.date.today() + dt.timedelta(days=1)))
    b = sub.add_parser("bids")
    b.add_argument("--start", default="2022-06-22")   # PICASSO accession; before: 4-hour energy products
    b.add_argument("--end", default=str(dt.date.today()))
    b.add_argument("--pause", type=float, default=1.0)
    b.add_argument("--parse-only", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "activated":
        fetch_activated(cal.to_date(args.start), cal.to_date(args.end))
    elif args.cmd == "operational":
        fetch_operational(cal.to_date(args.start), cal.to_date(args.end))
    else:
        fetch_bids(cal.to_date(args.start), cal.to_date(args.end), args.pause, args.parse_only)


if __name__ == "__main__":
    main()
