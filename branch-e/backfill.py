"""
Collect NSE announcement history, one month per CSV, resumable.

    python backfill.py                          # 2021-01 -> this month
    python backfill.py --start 2023-01 --end 2023-12

Writes data/nse/<YYYY-MM>.csv. A month is written only when every day in it came back,
so a month file on disk is complete; re-running skips those and picks up the rest. The
current month is always re-fetched (it is still growing).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

from nse_scraper import fetch

ROOT = Path(__file__).resolve().parent


def months(start: dt.date, end: dt.date):
    m = start.replace(day=1)
    while m <= end:
        nxt = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield m, min(nxt - dt.timedelta(days=1), end)
        m = nxt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2021-01", help="first month, YYYY-MM")
    p.add_argument("--end", default=dt.date.today().strftime("%Y-%m"), help="last month, YYYY-MM")
    p.add_argument("--out", default="data/nse", help="output folder")
    a = p.parse_args()

    today = dt.date.today()
    start = dt.datetime.strptime(a.start, "%Y-%m").date()
    end_m = dt.datetime.strptime(a.end, "%Y-%m").date()
    end = min((end_m.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1), today)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    failed = []
    for first, last in months(start, end):
        path = out / f"{first:%Y-%m}.csv"
        current = first <= today <= last
        if path.exists() and not current:
            print(f"{first:%Y-%m}: already done, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            anns = fetch(from_date=first, to_date=last, verbose=False)
        except Exception as exc:          # keep going; a re-run retries this month
            print(f"{first:%Y-%m}: FAILED ({exc!r:.150}) -- will retry on the next run", flush=True)
            failed.append(f"{first:%Y-%m}")
            time.sleep(30)
            continue
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            rows = [x.as_dict() for x in anns]
            fields = list(rows[0].keys()) if rows else ["news_id"]
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
        print(f"{first:%Y-%m}: {len(anns):>6} announcements, "
              f"{len({x.symbol for x in anns})} companies ({time.time() - t0:.0f}s)", flush=True)

    print("DONE" + (f" -- failed months: {', '.join(failed)} (run again to retry)" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
