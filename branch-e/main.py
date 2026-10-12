"""
Corporate announcement scraper (NSE or BSE).

    scrape -> save to CSV

Usage
    python main.py                      # NSE, today
    python main.py --days 3             # last 3 days
    python main.py --symbol RELIANCE    # NSE, single company
    python main.py --source bse         # BSE instead of NSE
    python main.py --source bse --scrip 500325   # BSE, single company (e.g. Reliance)
    python main.py --limit 20           # cap announcements (useful while testing)
    python main.py --out data           # output folder (default: data/)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args) -> int:
    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=max(0, args.days))
    company = args.symbol if args.source == "nse" else args.scrip

    print(f"Scraping {args.source.upper()} announcements {from_date} -> {to_date}"
          + (f" for {company}" if company else ""))
    if args.source == "nse":
        from nse_scraper import fetch
        anns = fetch(from_date=from_date, to_date=to_date, symbol=args.symbol or "")
    else:
        from bse_scraper import fetch
        anns = fetch(from_date=from_date, to_date=to_date, scrip_code=args.scrip or "")
    print(f"Scraped {len(anns)} announcements.")
    if not anns:
        print("Nothing to save.")
        return 0

    if args.limit:
        anns = anns[:args.limit]
        print(f"Limited to {len(anns)} for this run.")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.source}_announcements_{from_date:%Y%m%d}_{to_date:%Y%m%d}"
    if company:
        name += f"_{company}"
    path = out_dir / f"{name}.csv"

    rows = [a.as_dict() for a in anns]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} announcements to {path}")

    for a in anns[:5]:
        print(f"  [{getattr(a, 'symbol', '') or getattr(a, 'scrip_code', '')}] {a.company} | "
              f"{a.category} | {a.headline[:100]}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Scrape NSE or BSE corporate announcements to CSV.")
    p.add_argument("--source", choices=("nse", "bse"), default="nse", help="exchange (default: nse)")
    p.add_argument("--days", type=int, default=0, help="also fetch this many days back")
    p.add_argument("--symbol", default="", help="NSE: restrict to one symbol, e.g. RELIANCE")
    p.add_argument("--scrip", default="", help="BSE: restrict to one scrip code, e.g. 500325")
    p.add_argument("--limit", type=int, default=0, help="cap announcements saved")
    p.add_argument("--out", default="data", help="output folder (default: data/)")
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
