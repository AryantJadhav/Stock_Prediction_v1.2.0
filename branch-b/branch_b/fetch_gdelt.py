"""Fetch per-symbol daily GDELT 2.0 Event Database features via Google BigQuery.

Produces exactly the schema covariates.py already expects in ``data/events/``:
    date,event_count,goldstein_mean,goldstein_min,goldstein_max,tone_mean,
    tone_min,tone_max,tone_std,total_mentions,conflict_intensity,cooperation_intensity

That schema was reverse-engineered from the two existing files
(RELIANCE_gdelt_events_daily.csv, TCS_gdelt_events_daily.csv) -- there is no
original generation script in this repo, so the exact formula that produced
them is not guaranteed to match this one. In particular:

  - conflict_intensity / cooperation_intensity here are defined as the
    fraction of that day's matched events whose CAMEO QuadClass is
    3/4 (verbal/material conflict) or 1/2 (verbal/material cooperation)
    respectively. This is a reasonable, defensible definition consistent
    with the column names and the 0.0-heavy values already on disk, but it
    is *my* definition, not a confirmed original one.
  - goldstein_mean/min/max and tone_mean/min/max/std are plain
    AVG/MIN/MAX/STDDEV over GoldsteinScale and AvgTone for that symbol/day.

GDELT does not index events by stock ticker. Matching is done by substring
search of a company-supplied alias list against Actor1Name/Actor2Name, which
are GDELT's own normalized (CAMEO) actor names -- not always identical to a
company's formal/legal name and not comprehensive for smaller regional
companies. You must supply the symbol -> alias mapping yourself (see
--company-names below); this script will not guess company names for you.

Requires: pip install google-cloud-bigquery, and a Google Cloud project with
BigQuery enabled + billing configured (GDELT's public dataset is free to
query up to BigQuery's 1TB/month free processing tier, but scanning the full
Event Database across many years can approach that limit -- use --dry-run
first to see the estimated bytes scanned before running for real).

Usage:
    python -m branch_b.fetch_gdelt --project my-gcp-project \\
        --company-names data/nse_company_names.csv \\
        --output-dir ../data/events --dry-run

    python -m branch_b.fetch_gdelt --project my-gcp-project \\
        --company-names data/nse_company_names.csv \\
        --output-dir ../data/events
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

from google.cloud import bigquery
from tqdm.auto import tqdm

# events_partitioned (NOT plain "events") is date-partitioned by ingestion time.
# A WHERE/_PARTITIONTIME filter against this table lets BigQuery skip whole
# partitions before billing you for bytes scanned. The plain "events" table has
# no such partitioning, so a SQLDATE filter against it is applied *after*
# reading every row -- every query costs the same as scanning the entire
# table's history, regardless of date range. (Confirmed the hard way: a
# --dry-run against "events" showed an identical ~51GB for every single
# year-chunk, including a partial 7-month one -- the tell that no pruning was
# happening at all.)
EVENTS_TABLE = "gdelt-bq.gdeltv2.events_partitioned"
# GDELT 2.0's Event Database starts here; matches the earliest row already
# present in RELIANCE_gdelt_events_daily.csv (2015-07-05).
GDELT_V2_START = date(2015, 2, 18)
OUTPUT_COLUMNS = ["date", "event_count", "goldstein_mean", "goldstein_min", "goldstein_max",
                  "tone_mean", "tone_min", "tone_max", "tone_std", "total_mentions",
                  "conflict_intensity", "cooperation_intensity"]

QUERY = """
WITH aliases AS (
  SELECT symbol, alias FROM UNNEST(@alias_pairs)
),
matched AS (
  SELECT
    a.symbol AS symbol,
    e.SQLDATE AS sql_date,
    e.GoldsteinScale AS goldstein,
    e.AvgTone AS tone,
    e.NumMentions AS mentions,
    e.QuadClass AS quad_class
  FROM `{table}` AS e
  JOIN aliases AS a
    ON STRPOS(UPPER(e.Actor1Name), a.alias) > 0
    OR STRPOS(UPPER(e.Actor2Name), a.alias) > 0
  -- _PARTITIONTIME bounds are what actually prune bytes scanned; the SQLDATE
  -- bounds are kept alongside as a belt-and-suspenders exactness check in
  -- case ingestion-time partitioning ever drifts a day from the event date.
  WHERE e._PARTITIONTIME >= TIMESTAMP(@start_ts) AND e._PARTITIONTIME < TIMESTAMP(@end_ts)
    AND e.SQLDATE BETWEEN @start_date AND @end_date
)
SELECT
  symbol,
  sql_date,
  COUNT(*) AS event_count,
  AVG(goldstein) AS goldstein_mean,
  MIN(goldstein) AS goldstein_min,
  MAX(goldstein) AS goldstein_max,
  AVG(tone) AS tone_mean,
  MIN(tone) AS tone_min,
  MAX(tone) AS tone_max,
  STDDEV(tone) AS tone_std,
  SUM(mentions) AS total_mentions,
  AVG(CASE WHEN quad_class IN (3, 4) THEN 1.0 ELSE 0.0 END) AS conflict_intensity,
  AVG(CASE WHEN quad_class IN (1, 2) THEN 1.0 ELSE 0.0 END) AS cooperation_intensity
FROM matched
GROUP BY symbol, sql_date
ORDER BY symbol, sql_date
""".format(table=EVENTS_TABLE)


def load_company_aliases(path: Path) -> dict[str, list[str]]:
    """Read symbol -> [alias, ...] from a CSV with columns symbol,aliases.

    ``aliases`` is a single field with alternatives separated by "|", e.g.
        RELIANCE,RELIANCE INDUSTRIES|RELIANCE IND
        TCS,TATA CONSULTANCY|TCS LIMITED

    Aliases should be distinctive uppercase substrings of how GDELT's CAMEO
    actor dictionary is likely to name the company -- a too-generic alias
    (e.g. just "TATA" for TCS) will over-match every Tata group company.
    """
    mapping: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or {"symbol", "aliases"} - set(reader.fieldnames):
            raise ValueError(f"{path} must have header columns: symbol,aliases")
        for row in reader:
            symbol = row["symbol"].strip().upper()
            aliases = [alias.strip().upper() for alias in row["aliases"].split("|") if alias.strip()]
            if symbol and aliases:
                mapping[symbol] = aliases
    if not mapping:
        raise ValueError(f"{path} contained no usable symbol,aliases rows")
    return mapping


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into per-calendar-year (date, date) bounds, inclusive.

    Chunking keeps each BigQuery job bounded and independently resumable --
    a crash or a paused run only loses the in-progress year, not everything.
    """
    chunks = []
    for year in range(start.year, end.year + 1):
        lo = max(date(year, 1, 1), start)
        hi = min(date(year, 12, 31), end)
        chunks.append((lo, hi))
    return chunks


def build_query_job_config(mapping: dict[str, list[str]], start: date, end: date, dry_run: bool) -> bigquery.QueryJobConfig:
    alias_pairs = [
        bigquery.StructQueryParameter(None,
            bigquery.ScalarQueryParameter("symbol", "STRING", symbol),
            bigquery.ScalarQueryParameter("alias", "STRING", alias))
        for symbol, aliases in mapping.items() for alias in aliases
    ]
    # _PARTITIONTIME upper bound must be exclusive and one day past `end` to
    # include all of `end`'s own partition.
    start_ts = f"{start.isoformat()} 00:00:00"
    end_ts = f"{(end + timedelta(days=1)).isoformat()} 00:00:00"
    return bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("alias_pairs", "STRUCT", alias_pairs),
            bigquery.ScalarQueryParameter("start_ts", "STRING", start_ts),
            bigquery.ScalarQueryParameter("end_ts", "STRING", end_ts),
            bigquery.ScalarQueryParameter("start_date", "INT64", int(start.strftime("%Y%m%d"))),
            bigquery.ScalarQueryParameter("end_date", "INT64", int(end.strftime("%Y%m%d"))),
        ],
        dry_run=dry_run,
        use_query_cache=True,
    )


def fetch_year(client: bigquery.Client, mapping: dict[str, list[str]], start: date, end: date) -> list[dict]:
    job_config = build_query_job_config(mapping, start, end, dry_run=False)
    job = client.query(QUERY, job_config=job_config)
    return [dict(row) for row in job.result()]


def estimate_bytes(client: bigquery.Client, mapping: dict[str, list[str]], start: date, end: date) -> int:
    job_config = build_query_job_config(mapping, start, end, dry_run=True)
    job = client.query(QUERY, job_config=job_config)
    return job.total_bytes_processed


def write_symbol_csv(output_dir: Path, symbol: str, rows: list[dict], overwrite: bool) -> Path:
    destination = output_dir / f"{symbol}_gdelt_events_daily.csv"
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {destination} (pass --overwrite)")
    rows = sorted(rows, key=lambda r: r["date"])
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def run(project: str, company_names: Path, output_dir: Path, start: date, end: date,
        overwrite: bool, cache_dir: Path | None) -> dict:
    mapping = load_company_aliases(company_names)
    client = bigquery.Client(project=project)
    cache_dir = cache_dir or (output_dir / ".gdelt_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_symbol: dict[str, list[dict]] = {symbol: [] for symbol in mapping}
    chunks = year_chunks(start, end)
    # The cache key must include the alias mapping, not just the year: a cached
    # year fetched with an older/smaller company list must NOT be reused after
    # the list changes, or every newly added symbol silently reports "no matched
    # events" without a single query being sent. (This exact failure happened:
    # a 2-symbol test run populated the cache, and a later 519-symbol run
    # completed "instantly" against it, returning nothing for the 517 new ones.)
    mapping_key = hashlib.sha256(
        json.dumps({s: sorted(a) for s, a in sorted(mapping.items())}).encode()
    ).hexdigest()[:16]
    for chunk_start, chunk_end in tqdm(chunks, desc="Fetching GDELT by year", unit="year"):
        cache_file = cache_dir / f"{chunk_start.year}_{mapping_key}.json"
        if cache_file.exists():
            rows = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            rows = fetch_year(client, mapping, chunk_start, chunk_end)
            # dates come back as bigquery.Row -> dict with a datetime.date object;
            # normalize to isoformat strings before caching to plain JSON.
            for row in rows:
                row["date"] = row.pop("sql_date")
                row["date"] = f"{str(row['date'])[:4]}-{str(row['date'])[4:6]}-{str(row['date'])[6:8]}"
            cache_file.write_text(json.dumps(rows), encoding="utf-8")
        for row in rows:
            symbol = row["symbol"]
            if symbol in by_symbol:
                by_symbol[symbol].append({key: row[key] for key in OUTPUT_COLUMNS})

    written, skipped = {}, {}
    for symbol, rows in by_symbol.items():
        if not rows:
            skipped[symbol] = "no matched events in range"
            continue
        try:
            path = write_symbol_csv(output_dir, symbol, rows, overwrite)
            written[symbol] = {"file": str(path), "rows": len(rows)}
        except FileExistsError as error:
            skipped[symbol] = str(error)

    manifest = {"symbols_requested": len(mapping), "symbols_written": len(written),
                "symbols_skipped": len(skipped), "skipped": skipped, "written": written,
                "date_range": [start.isoformat(), end.isoformat()]}
    (output_dir / "gdelt_fetch_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="GCP project ID used for BigQuery billing/quota")
    parser.add_argument("--company-names", type=Path, required=True,
                         help="CSV with columns symbol,aliases (aliases pipe-separated). You must supply "
                              "this yourself -- e.g. from NSE's official EQUITY_L.csv symbol/company list. "
                              "This script does not guess company names.")
    parser.add_argument("--output-dir", type=Path, default=Path("../data/events"),
                         help="Where to write {SYMBOL}_gdelt_events_daily.csv (default matches --events-dir "
                              "in train.py/evaluate.py/tune.py)")
    parser.add_argument("--start-date", type=date.fromisoformat, default=GDELT_V2_START)
    parser.add_argument("--end-date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing per-symbol CSVs")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print estimated bytes scanned per year (and total) without querying for real")
    parser.add_argument("--cache-dir", type=Path, default=None,
                         help="Where per-year raw query results are cached for resumability "
                              "(default: <output-dir>/.gdelt_cache)")
    args = parser.parse_args()
    mapping = load_company_aliases(args.company_names)
    client = bigquery.Client(project=args.project)

    if args.dry_run:
        total = 0
        for chunk_start, chunk_end in year_chunks(args.start_date, args.end_date):
            bytes_scanned = estimate_bytes(client, mapping, chunk_start, chunk_end)
            total += bytes_scanned
            print(f"{chunk_start}..{chunk_end}: {bytes_scanned / 1e9:.2f} GB")
        print(f"TOTAL estimated: {total / 1e9:.2f} GB (BigQuery free tier is 1 TB = 1000 GB / month)")
        return

    result = run(args.project, args.company_names, args.output_dir, args.start_date, args.end_date,
                 args.overwrite, args.cache_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
