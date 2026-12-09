"""German intraday index price (ID-AEP) and uniform imbalance price (reBAP) per quarter hour, from the
netztransparenz.de data API (OAuth client credentials; free registration at https://api-portal.netztransparenz.de).

Usage:
  python -m bess intraday download [--start 2023-01-01] [--end 2026-12-01] [--pause 1.2]
  python -m bess intraday parse

Credentials come only from the environment: NTP_CLIENT_ID and NTP_CLIENT_SECRET (e.g. `source ~/.config/bess/ntp.env`);
they are never written anywhere. The API allows at most 2 requests per second per IP (repeated violations block the IP
for 2 hours), so requests are sequential with a pause.

  ID-AEP   GET https://ds.netztransparenz.de/api/v1/data/IdAep/<from>/<to>
           Index Ausgleichsenergiepreis: volume-weighted price of the continuous intraday trades of the quarter hour
           (the intraday component of the imbalance price), EUR/MWh.
  reBAP    GET https://ds.netztransparenz.de/api/v1/data/NrvSaldo/reBAP/Qualitaetsgesichert/<from>/<to>
           Uniform imbalance price, columns for a short ("unterdeckt") and a long ("ueberdeckt") balancing group.

Raw monthly CSVs: data/raw/netztransparenz/<kind>_<YYYY-MM>.csv.
Stored: data/intraday/id_aep.parquet (ts_utc, id_aep) and data/intraday/rebap.parquet (ts_utc, rebap_short,
rebap_long); ts_utc is the start of the quarter hour.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import time

import polars as pl
import requests

from bess.core.config import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "netztransparenz"
OUT = REPO_ROOT / "data" / "intraday"
TOKEN_URL = "https://identity.netztransparenz.de/users/connect/token"
API = "https://ds.netztransparenz.de/api/v1/data"
KINDS = {"id_aep": "IdAep", "rebap": "NrvSaldo/reBAP/Qualitaetsgesichert"}


def token() -> str:
    cid, sec = os.environ.get("NTP_CLIENT_ID"), os.environ.get("NTP_CLIENT_SECRET")
    if not cid or not sec:
        raise SystemExit("set NTP_CLIENT_ID and NTP_CLIENT_SECRET (e.g. source ~/.config/bess/ntp.env)")
    r = requests.post(TOKEN_URL, data={"grant_type": "client_credentials", "client_id": cid, "client_secret": sec},
                      timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


def months(start: dt.date, end: dt.date):
    d = start.replace(day=1)
    while d < end:
        n = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield d, min(n, end)
        d = n


def download(start: dt.date, end: dt.date, pause: float = 1.2) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    tok, t0 = token(), time.time()
    for kind, ep in KINDS.items():
        for a, b in months(start, end):
            f = RAW / f"{kind}_{a:%Y-%m}.csv"
            full = (b - a).days >= 28 and b <= dt.date.today() - dt.timedelta(days=40)   # quality-assured, final
            if f.exists() and full:
                continue
            if time.time() - t0 > 3000:                  # tokens live 1 h
                tok, t0 = token(), time.time()
            url = f"{API}/{ep}/{a:%Y-%m-%d}T00:00:00/{b:%Y-%m-%d}T00:00:00"
            for attempt in range(3):
                r = requests.get(url, headers={"Authorization": f"Bearer {tok}"}, timeout=120)
                time.sleep(pause)
                if r.status_code == 200:
                    break
                print(f"  {kind} {a:%Y-%m}: HTTP {r.status_code}, retry")
                time.sleep(10 * (attempt + 1))
            r.raise_for_status()
            f.write_text(r.text, encoding="utf-8")
            print(f"  {kind} {a:%Y-%m}: {r.text.count(chr(10)) - 1} rows")


def _num(c: str) -> pl.Expr:
    return pl.col(c).str.replace_all(r"\.", "").str.replace(",", ".").cast(pl.Float64, strict=False)


def parse() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        parts = []
        for f in sorted(RAW.glob(f"{kind}_*.csv")):
            df = pl.read_csv(io.StringIO(f.read_text(encoding="utf-8")), separator=";", infer_schema_length=0)
            if df.is_empty():
                continue
            if kind == "id_aep":                           # Datum von;(Uhrzeit) von;Zeitzone;(Uhrzeit) bis;Zeitzone;ID AEP
                c = df.columns
                parts.append(df.select(
                    (pl.col(c[0]) + " " + pl.col(c[1])).str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M")
                    .dt.replace_time_zone("UTC").alias("ts_utc"), _num(c[5]).alias("id_aep")))
            else:                                          # Datum;Zeitzone;von;bis;...;reBAP unterdeckt;reBAP ueberdeckt
                c = df.columns
                parts.append(df.select(
                    (pl.col(c[0]) + " " + pl.col(c[2])).str.strptime(pl.Datetime("us"), "%d.%m.%Y %H:%M")
                    .dt.replace_time_zone("UTC").alias("ts_utc"),
                    _num(c[7]).alias("rebap_short"), _num(c[8]).alias("rebap_long")))
        d = pl.concat(parts).unique("ts_utc", keep="last").sort("ts_utc")
        d.write_parquet(OUT / f"{kind}.parquet")
        print(f"{kind}: {d.height} quarter hours {d['ts_utc'].min()} .. {d['ts_utc'].max()}, "
              f"nulls {d.null_count().sum_horizontal().item()}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bess intraday")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2023, 1, 1))
    d.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    d.add_argument("--pause", type=float, default=1.2)
    sub.add_parser("parse")
    args = ap.parse_args(argv)
    if args.cmd == "download":
        download(args.start, args.end, args.pause)
        parse()
    else:
        parse()


if __name__ == "__main__":
    main()
