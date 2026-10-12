"""Fill daily price gaps from NSE's public bhavcopy archive into stock_data.nse_bhavcopy_daily.

The bhavcopy is NSE's official end-of-day file: one row per security per trading day
(open, high, low, close, last, previous close, volume, turnover, trades). This is the
same data NSE's bhavcopy MCP service serves.

    python tools/fill_bhavcopy.py                          # 2026-04-09 -> today
    python tools/fill_bhavcopy.py --start 2025-01-01 --end 2025-12-31

- Writes only to its own table (created if missing); INSERT IGNORE, so re-running is safe
  and never changes a row already stored.
- Keeps each downloaded zip in data/bhavcopy/ (gitignored); a day already on disk is not
  downloaded again.
- Weekends and holidays have no file (404) and are skipped.
- Reads both NSE formats: UDiFF (since 2024-07-08) and the older cmDDMONYYYYbhav.csv
  (before that), so history back to 2021 and earlier can be filled.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import pymysql
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "bhavcopy"
URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
OLD_URL = "https://nsearchives.nseindia.com/content/historical/EQUITIES/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
UDIFF_START = dt.date(2024, 7, 8)
TABLE = "nse_bhavcopy_daily"

DDL = f"""CREATE TABLE IF NOT EXISTS `{TABLE}` (
  trade_date  DATE         NOT NULL,
  symbol      VARCHAR(32)  NOT NULL,
  series      VARCHAR(4)   NOT NULL,
  isin        VARCHAR(16),
  name        VARCHAR(128),
  instrument  VARCHAR(8),
  open        DECIMAL(16,4),
  high        DECIMAL(16,4),
  low         DECIMAL(16,4),
  close       DECIMAL(16,4),
  last        DECIMAL(16,4),
  prev_close  DECIMAL(16,4),
  volume      BIGINT,
  turnover    DECIMAL(22,2),
  trades      BIGINT,
  source_file VARCHAR(64),
  loaded_at   DATETIME     NOT NULL,
  PRIMARY KEY (trade_date, symbol, series),
  KEY idx_symbol_date (symbol, trade_date)
)"""

COLUMNS = ("trade_date", "symbol", "series", "isin", "name", "instrument", "open", "high", "low",
           "close", "last", "prev_close", "volume", "turnover", "trades", "source_file", "loaded_at")


def connect():
    pw = os.environ.get("BRANCH_A_MYSQL_PASSWORD")
    secrets = ROOT / "secrets.local.ps1"
    if not pw and secrets.exists():
        m = re.search(r'BRANCH_A_MYSQL_PASSWORD\s*=\s*"([^"]*)"', secrets.read_text(encoding="utf-8"))
        pw = m.group(1) if m else None
    return pymysql.connect(host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ.get("BRANCH_A_MYSQL_USER", "root"),
                           password=pw, database="stock_data", connect_timeout=10, autocommit=False)


def file_name(day: dt.date) -> str:
    if day >= UDIFF_START:
        return f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    return f"cm{day:%d}{day.strftime('%b').upper()}{day:%Y}bhav.csv.zip"


def file_url(day: dt.date) -> str:
    if day >= UDIFF_START:
        return URL.format(ymd=f"{day:%Y%m%d}")
    return OLD_URL.format(yyyy=f"{day:%Y}", mon=day.strftime("%b").upper(), dd=f"{day:%d}")


def download(day: dt.date, session: requests.Session) -> bytes | None:
    """The day's zip from cache or NSE; None if NSE has no file (weekend / holiday)."""
    name = file_name(day)
    cached = CACHE / name
    if cached.exists():
        return cached.read_bytes()
    for attempt in range(4):
        try:
            r = session.get(file_url(day), headers={"User-Agent": UA}, timeout=30)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200 and r.content[:2] == b"PK":
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(cached)
            return r.content
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{day}: download failed after retries")


def _num(v: str):
    v = (v or "").strip()
    return None if v == "" else v


def parse(blob: bytes, day: dt.date) -> list[tuple]:
    z = zipfile.ZipFile(io.BytesIO(blob))
    name = z.namelist()[0]
    reader = csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
    now = dt.datetime.now().replace(microsecond=0)
    rows = []
    if "SYMBOL" in (reader.fieldnames or []):          # pre-2024-07-08 format
        for r in reader:
            if not (r.get("SYMBOL") or "").strip():
                continue
            trade = dt.datetime.strptime(r["TIMESTAMP"].strip(), "%d-%b-%Y").date()
            if trade != day:
                raise ValueError(f"{name}: row dated {trade}, expected {day}")
            rows.append((trade, r["SYMBOL"].strip(), r["SERIES"].strip(), (r.get("ISIN") or "").strip(),
                         "", "STK", _num(r["OPEN"]), _num(r["HIGH"]), _num(r["LOW"]), _num(r["CLOSE"]),
                         _num(r.get("LAST")), _num(r.get("PREVCLOSE")), _num(r.get("TOTTRDQTY")),
                         _num(r.get("TOTTRDVAL")), _num(r.get("TOTALTRADES")), name[:64], now))
        return rows
    for r in reader:
        trade = dt.date.fromisoformat(r["TradDt"].strip())
        if trade != day:
            raise ValueError(f"{name}: row dated {trade}, expected {day}")
        rows.append((trade, r["TckrSymb"].strip(), (r.get("SctySrs") or "").strip(), r.get("ISIN", "").strip(),
                     (r.get("FinInstrmNm") or "").strip()[:128], (r.get("FinInstrmTp") or "").strip(),
                     _num(r["OpnPric"]), _num(r["HghPric"]), _num(r["LwPric"]), _num(r["ClsPric"]),
                     _num(r.get("LastPric")), _num(r.get("PrvsClsgPric")), _num(r.get("TtlTradgVol")),
                     _num(r.get("TtlTrfVal")), _num(r.get("TtlNbOfTxsExctd")), name[:64], now))
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2026-04-09")
    p.add_argument("--end", default=dt.date.today().isoformat())
    a = p.parse_args()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)

    conn = connect()
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()
    sql = (f"INSERT IGNORE INTO `{TABLE}` ({', '.join(COLUMNS)}) "
           f"VALUES ({', '.join(['%s'] * len(COLUMNS))})")

    session = requests.Session()
    days = files = parsed = inserted = 0
    day = start
    while day <= end:
        if day.weekday() < 5:
            days += 1
            was_cached = (CACHE / file_name(day)).exists()
            blob = download(day, session)
            if blob is not None:
                rows = parse(blob, day)
                with conn.cursor() as cur:
                    n = cur.executemany(sql, rows)
                conn.commit()
                files += 1
                parsed += len(rows)
                inserted += n or 0
                print(f"{day}: {len(rows):>5} rows, {n or 0:>5} new", flush=True)
            else:
                why = "not published yet" if day == dt.date.today() else "holiday"
                print(f"{day}: no file ({why})", flush=True)
            if not was_cached:
                time.sleep(1.0)    # be polite to NSE's archive
        day += dt.timedelta(days=1)
    conn.close()
    print(f"DONE: {days} weekdays, {files} trading days, {parsed} rows read, {inserted} new rows "
          f"in stock_data.{TABLE}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
