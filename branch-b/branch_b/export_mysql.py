"""Read-only MySQL to Branch B canonical-Parquet exporter."""
from __future__ import annotations
import argparse, json, os, re
from pathlib import Path

import mysql.connector
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .data import RAW_COLUMNS

IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REQUIRED = ("date", "open", "high", "low", "close", "volume")
COLUMN_ALIASES = {
    "date": ("date", "record_date"),
    "open": ("open", "open_price"),
    "high": ("high", "high_price"),
    "low": ("low", "low_price"),
    "close": ("close", "close_price"),
    "volume": ("volume",),
}


def setting(name: str) -> str:
    value = os.environ.get(name) or os.environ.get(name.replace("BRANCH_B", "BRANCH_A"))
    if not value:
        raise RuntimeError(f"Set {name} (or its BRANCH_A equivalent)")
    return value


def connect():
    return mysql.connector.connect(
        host=setting("BRANCH_B_MYSQL_HOST"),
        port=int(os.environ.get("BRANCH_B_MYSQL_PORT") or os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=setting("BRANCH_B_MYSQL_DATABASE"),
        user=setting("BRANCH_B_MYSQL_USER"),
        password=setting("BRANCH_B_MYSQL_PASSWORD"),
        connection_timeout=15,
    )


def identifier(value: str) -> str:
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid MySQL table name: {value!r}")
    return value


def table_names(connection, requested: list[str] | None) -> list[str]:
    if requested:
        return [identifier(name) for name in requested]
    cursor = connection.cursor()
    try:
        cursor.execute("SHOW TABLES")
        return [identifier(str(row[0])) for row in cursor.fetchall()]
    finally:
        cursor.close()


def column_mapping(connection, table: str) -> dict[str, str]:
    cursor = connection.cursor()
    try:
        quoted = lambda name: chr(96) + name + chr(96)
        cursor.execute(f"SHOW COLUMNS FROM {quoted(table)}")
        available = {str(row[0]).lower(): str(row[0]) for row in cursor.fetchall()}
    finally:
        cursor.close()
    mapping, missing = {}, []
    for canonical_name, choices in COLUMN_ALIASES.items():
        actual = next((available[name] for name in choices if name in available), None)
        if actual is None:
            missing.append(canonical_name)
        else:
            mapping[canonical_name] = actual
    if missing:
        raise ValueError(f"{table} lacks full OHLCV columns: {missing}")
    return mapping


def assert_schema(connection, table: str) -> dict[str, str]:
    return column_mapping(connection, table)


# --- company metadata -------------------------------------------------------
#
# The per-stock price tables carry no descriptive fields, so sector/industry
# were previously hardcoded to "Unknown" here -- which silently reduced four of
# data.py's STATIC_CATEGORICALS to a single constant value each, making them
# dead weight in the TFT's static covariate encoder. The `company` table has
# the real values, so we join them in.
#
# `company_master` has an identical schema but is EMPTY (0 rows as of
# 2026-08-11); `company` is the authoritative one. Do not switch without
# re-checking row counts.
#
# Coverage in `company` is partial and that is expected, not a bug:
#   sector        434/530   industry      505/530
#   sub_industry   13/530   market_cap      0/530  (entirely NULL)
# Missing values stay "Unknown"/NaN rather than failing the export -- an
# unlabelled company is still perfectly good price data.
METADATA_FIELDS = ("sector", "industry", "sub_industry")

_SYMBOL_UNSAFE = re.compile(r"[^a-z0-9_]")
_SYMBOL_UNSAFE_KEEP_HYPHEN = re.compile(r"[^a-z0-9_-]")


def symbol_variants(symbol: str) -> tuple[str, ...]:
    """Candidate table names for a `company.symbol` value, best match first.

    Table names normalise NSE symbols inconsistently, so both spellings are
    tried: "M&M" drops the ampersand entirely (-> `mm`), while "BAJAJ-AUTO"
    keeps its hyphen (-> `bajaj-auto`). A few tables also carry a granularity
    suffix ("360ONE" -> `360one_minute`).

    All of these are mechanical. Genuine corporate renames -- a symbol whose
    table still carries the former company's name -- are deliberately NOT
    guessed at; they stay unmatched and are reported by load_company_metadata,
    so a wrong sector label is never invented.
    """
    stripped = str(symbol).strip().lower()
    plain = _SYMBOL_UNSAFE.sub("", stripped)
    hyphenated = _SYMBOL_UNSAFE_KEEP_HYPHEN.sub("", stripped)
    # dict.fromkeys dedupes while preserving order (the two forms are equal for
    # the ~99% of symbols that contain no punctuation at all).
    return tuple(dict.fromkeys([plain, hyphenated, f"{plain}_minute", f"{hyphenated}_minute"]))


def load_company_metadata(connection, tables: list[str]) -> tuple[dict[str, dict], dict]:
    """Map per-stock table name -> descriptive fields from the `company` table.

    Returns (metadata_by_table, coverage_report). Never raises on a missing or
    unreadable `company` table: the exporter's job is price data, and losing
    the descriptive join should degrade the features, not abort the run.
    """
    wanted = set(tables)
    metadata: dict[str, dict] = {}
    unmatched: list[str] = []
    cursor = connection.cursor()
    try:
        columns = ", ".join(chr(96) + name + chr(96) for name in ("symbol", *METADATA_FIELDS, "market_cap", "exchange"))
        cursor.execute(f"SELECT {columns} FROM `company`")
        rows = cursor.fetchall()
    except Exception as error:  # noqa: BLE001 - see docstring
        print(f"[metadata] WARNING: could not read `company` ({error}); "
              f"falling back to Unknown for all descriptive fields", flush=True)
        return {}, {"available": False, "reason": str(error)}
    finally:
        cursor.close()

    for symbol, sector, industry, sub_industry, market_cap, exchange in rows:
        table = next((name for name in symbol_variants(symbol) if name in wanted), None)
        if table is None:
            unmatched.append(str(symbol))
            continue
        metadata[table] = {
            "symbol": str(symbol),
            "sector": sector or "Unknown",
            "industry": industry or "Unknown",
            "sub_industry": sub_industry or "Unknown",
            "market_cap": float(market_cap) if market_cap is not None else float("nan"),
            "exchange": exchange or "NSE",
        }

    report = {
        "available": True,
        "company_rows": len(rows),
        "tables_matched": len(metadata),
        "tables_without_metadata": sorted(wanted - set(metadata)),
        "symbols_without_table": sorted(unmatched),
        "non_unknown": {field: sum(1 for row in metadata.values() if row[field] != "Unknown")
                        for field in METADATA_FIELDS},
    }
    print(f"[metadata] matched {len(metadata)}/{len(wanted)} tables from `company` "
          f"({report['non_unknown']['sector']} with a real sector, "
          f"{report['non_unknown']['industry']} with a real industry)", flush=True)
    if unmatched:
        print(f"[metadata] {len(unmatched)} company symbols matched no table "
              f"(left Unknown): {', '.join(unmatched[:10])}", flush=True)
    return metadata, report


def canonical(frame: pd.DataFrame, table: str, timezone: str, metadata: dict | None = None) -> pd.DataFrame:
    timestamp = pd.to_datetime(frame["date"], errors="raise")
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize(timezone)
    else:
        timestamp = timestamp.dt.tz_convert(timezone)
    # Falling back to the table name for `symbol` keeps every downstream
    # identifier populated when a company has no `company` row at all.
    fields = {"symbol": table, "exchange": "NSE", "sector": "Unknown",
              "industry": "Unknown", "sub_industry": "Unknown", "market_cap": float("nan")}
    fields.update(metadata or {})
    result = pd.DataFrame({
        "date": timestamp.dt.tz_localize(None),
        "open": pd.to_numeric(frame["open"], errors="coerce"),
        "high": pd.to_numeric(frame["high"], errors="coerce"),
        "low": pd.to_numeric(frame["low"], errors="coerce"),
        "close": pd.to_numeric(frame["close"], errors="coerce"),
        "volume": pd.to_numeric(frame["volume"], errors="coerce"),
        # company_id stays the TABLE name, never the exchange symbol: it is the
        # join key behind series_id and the GroupNormalizer's per-company scale,
        # so it must stay stable even when `company` is unavailable or renamed.
        "company_id": table,
        "symbol": fields["symbol"], "exchange": fields["exchange"],
        "sector": fields["sector"], "industry": fields["industry"],
        "sub_industry": fields["sub_industry"],
        "market_cap": fields["market_cap"],
    })
    return result.loc[:, RAW_COLUMNS]


def export(output: Path, requested: list[str] | None, chunk_rows: int, timezone: str,
           metadata: dict[str, dict] | None = None) -> dict:
    """metadata=None loads the `company` join itself; export_per_stock passes a
    preloaded map so 500+ single-table calls don't each re-read the same table."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    connection, writer, totals = connect(), None, {}
    try:
        tables = table_names(connection, requested)
        if not tables:
            raise ValueError("No tables selected")
        for table in tables:
            assert_schema(connection, table)
        if metadata is None:
            metadata, _ = load_company_metadata(connection, tables)
        for table in tables:
            mapping = assert_schema(connection, table)
            cursor, count = connection.cursor(), 0
            try:
                quoted = lambda name: chr(96) + name + chr(96)
                selected = ", ".join(f"{quoted(mapping[name])} AS {quoted(name)}" for name in REQUIRED)
                cursor.execute(f"SELECT {selected} FROM {quoted(table)} WHERE {quoted(mapping['date'])} IS NOT NULL ORDER BY {quoted(mapping['date'])}")
                while rows := cursor.fetchmany(chunk_rows):
                    output_frame = canonical(pd.DataFrame(rows, columns=REQUIRED), table, timezone,
                                             metadata.get(table))
                    arrow = pa.Table.from_pandas(output_frame, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(output, arrow.schema, compression="zstd")
                    writer.write_table(arrow)
                    count += len(output_frame)
            finally:
                cursor.close()
            totals[table] = count
    finally:
        if writer is not None:
            writer.close()
        connection.close()
    if not any(totals.values()):
        raise ValueError("No rows exported")
    report = {"output": str(output), "rows": sum(totals.values()), "rows_by_table": totals,
              "source_timezone": timezone,
              "metadata_source": "company table" if metadata else "defaults (NSE and Unknown)"}
    output.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def export_per_stock(output_dir: Path, requested: list[str] | None, chunk_rows: int, timezone: str) -> dict:
    """Export one canonical Parquet file per selected MySQL symbol table, resumably."""
    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output_dir}")
    connection = connect()
    try:
        tables = table_names(connection, requested)
        if not tables:
            raise ValueError("No tables selected")
        skipped, valid_tables = {}, []
        for table in tables:
            try:
                assert_schema(connection, table)
                valid_tables.append(table)
            except ValueError as error:
                skipped[table] = str(error)
        # Loaded once here rather than inside each export() call below, which
        # would otherwise re-read `company` several hundred times.
        metadata, metadata_report = load_company_metadata(connection, valid_tables)
    finally:
        connection.close()
    if not valid_tables:
        raise ValueError("No tables with the required OHLCV schema were found")
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    total = len(valid_tables)
    for index, table in enumerate(valid_tables, start=1):
        output = output_dir / f"{table}.parquet"
        report_path = output.with_suffix(".report.json")
        if output.exists() and report_path.exists():
            # Resumed from a prior run -- still counted and printed, so a
            # restart's progress line reflects real position, not the
            # impression that work restarted from zero.
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            print(f"[{index}/{total}] {table}: already exported "
                  f"({existing['rows']:,} rows) - skipping", flush=True)
            reports.append((table, existing))
            continue
        if output.exists():
            # A .parquet with no matching .report.json is not a finished
            # export -- the report is only written after a table completes,
            # so this is the signature of a run that was killed mid-table
            # (e.g. `docker restart` landing while this table was writing).
            # export() unconditionally refuses to overwrite an existing file,
            # which is the right default for a genuinely finished table but
            # turns an interrupted one into a permanent crash on every
            # resume. Since there is no report, nothing downstream has ever
            # read this file as complete, so it is safe to discard and redo.
            print(f"[{index}/{total}] {table}: found partial {output.name} "
                  f"with no report - discarding and re-exporting", flush=True)
            output.unlink()
        try:
            report = export(output, [table], chunk_rows, timezone, metadata)
            print(f"[{index}/{total}] {table}: {report['rows']:,} rows -> {output.name}", flush=True)
            reports.append((table, report))
        except ValueError as error:
            print(f"[{index}/{total}] {table}: skipped ({error})", flush=True)
            skipped[table] = str(error)
    manifest = {
        "output_dir": str(output_dir),
        "stock_count": len(reports),
        "skipped_table_count": len(skipped),
        "skipped_tables": skipped,
        "company_metadata": metadata_report,
        "rows": sum(report["rows"] for _, report in reports),
        "files": [{"table": table, "file": f"{table}.parquet", "rows": report["rows"]}
                  for table, report in reports],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, default=Path("data/branch_b_canonical_dataset.parquet"),
                             help="Write all selected stocks to one Parquet file (default)")
    destination.add_argument("--per-stock-dir", type=Path,
                             help="Write one Parquet file per stock table into this new directory")
    parser.add_argument("--tables", help="Comma-separated symbol tables; default: all tables")
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--source-timezone", default="Asia/Kolkata")
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")
    tables = [name.strip() for name in args.tables.split(",") if name.strip()] if args.tables else None
    result = (export_per_stock(args.per_stock_dir, tables, args.chunk_rows, args.source_timezone)
              if args.per_stock_dir else export(args.output, tables, args.chunk_rows, args.source_timezone))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
