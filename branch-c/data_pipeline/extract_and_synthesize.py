"""Data Pipeline: Extract from MySQL & Synthesize 7 Timeframes into Parquet.

Connects to MySQL database (configurable host/port, default: localhost:3307 or 3306),
reads 1-minute historical data for all stocks, and synthesizes the 7 locked timeframes:
  1m, 3m, 5m, 15m, 45m, 1h, 1d

Output structure:
  <output_dir>/
    1m/<symbol>.parquet
    3m/<symbol>.parquet
    5m/<symbol>.parquet
    15m/<symbol>.parquet
    45m/<symbol>.parquet
    1h/<symbol>.parquet
    1d/<symbol>.parquet
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("extract_and_synthesize")

# Reuse Branch B's OHLC repair rather than a second copy that could drift; the
# two branches must agree bar-for-bar or Branch C's cross-check is meaningless.
# branch_b.data pulls in pytorch_forecasting at import time, so stub the heavy
# deps -- the function needed here is pure pandas.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "branch-b"))
import types  # noqa: E402
for _name in ("pytorch_forecasting", "pytorch_forecasting.data", "torch",
              "lightning", "lightning.pytorch", "sklearn", "sklearn.preprocessing"):
    if _name not in sys.modules:
        _stub = types.ModuleType(_name)
        _stub.__spec__ = None
        for _attr in ("TimeSeriesDataSet", "GroupNormalizer", "NaNLabelEncoder",
                      "TemporalFusionTransformer"):
            setattr(_stub, _attr, type(_attr, (), {}))
        sys.modules[_name] = _stub

from branch_b.data import repair_ohlc_envelope  # noqa: E402

# Matches branch_b's DataConfig default. Above this, a bar is treated as
# corruption and raises rather than being quietly clamped.
OHLC_TOLERANCE = 0.02

try:
    import mysql.connector
except ImportError:
    mysql = None


def connect_mysql(
    host: str = "localhost",
    port: int = 3307,
    user: str = "root",
    password: str = "Madhura@2105",
    database: str = "stock_data",
):
    if mysql is None:
        raise ImportError("mysql-connector-python is required: pip install mysql-connector-python")
    return mysql.connector.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
    )


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample 1-minute OHLCV DataFrame into higher timeframe bars.

    Respects NSE trading session boundaries (no cross-day merging).
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()

    # Group by trading date first to prevent cross-day bar contamination
    resampled_days: List[pd.DataFrame] = []

    for date_val, day_group in df.groupby(df.index.date):
        day_resampled = day_group.resample(rule, label="left", closed="left").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "company_id": "first",
        }).dropna(subset=["open", "close"])

        resampled_days.append(day_resampled)

    if not resampled_days:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "company_id"])

    out_df = pd.concat(resampled_days).reset_index()
    out_df = out_df.rename(columns={"index": "timestamp"})
    return out_df


def synthesize_all_timeframes(df_1m: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Given a 1m clean DataFrame, synthesize all 7 timeframes."""
    resample_rules = {
        "1m": None,  # already 1m
        "3m": "3min",
        "5m": "5min",
        "15m": "15min",
        "45m": "45min",
        "1h": "60min",
        "1d": "1D",
    }

    results: Dict[str, pd.DataFrame] = {"1m": df_1m}

    for tf, rule in resample_rules.items():
        if rule is not None:
            results[tf] = resample_ohlcv(df_1m, rule)

    return results


def export_stock(
    conn,
    table_name: str,
    output_dir: Path,
    min_rows: int = 1000,
) -> bool:
    """Read stock from MySQL, synthesize 7 timeframes, and write Parquet files."""
    cursor = conn.cursor()
    cursor.execute(f"DESCRIBE `{table_name}`")
    cols = [c[0] for c in cursor.fetchall()]

    date_col = "record_date" if "record_date" in cols else "date"
    open_col = "open_price" if "open_price" in cols else "open"
    high_col = "high_price" if "high_price" in cols else "high"
    low_col = "low_price" if "low_price" in cols else "low"
    close_col = "close_price" if "close_price" in cols else "close"
    vol_col = "volume" if "volume" in cols else "volume"

    query = f"""
        SELECT `{date_col}`, `{open_col}`, `{high_col}`, `{low_col}`, `{close_col}`, `{vol_col}`
        FROM `{table_name}`
        ORDER BY `{date_col}` ASC
    """
    cursor.execute(query)
    rows = cursor.fetchall()
    if len(rows) < min_rows:
        return False

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["company_id"] = table_name
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop nulls / invalid
    df = df.dropna()

    # A bar whose high/low envelope misses its own open or close is REPAIRED,
    # not deleted. On 2024-06-25 the 09:15 bar of 72 stocks carries a pre-open
    # auction `open` a paisa or two below the continuous-session `low`; dropping
    # it discarded 1-5% of that day's real volume and made Branch C disagree
    # with Branch B. repair_ohlc_envelope widens low/high just enough to contain
    # the body, and still RAISES on errors beyond its tolerance, so genuine
    # corruption is not silently smoothed into a plausible-looking bar.
    df = df.rename(columns={"timestamp": "date"})
    df, _ohlc = repair_ohlc_envelope(df, OHLC_TOLERANCE)
    df = df.rename(columns={"date": "timestamp"})

    # Synthesize timeframes
    timeframe_dfs = synthesize_all_timeframes(df)

    # Write each to output_dir/<tf>/<table_name>.parquet
    for tf, tf_df in timeframe_dfs.items():
        tf_dir = output_dir / tf
        tf_dir.mkdir(parents=True, exist_ok=True)
        out_file = tf_dir / f"{table_name}.parquet"
        tf_df.to_parquet(out_file, index=False)

    return True


def main():
    parser = argparse.ArgumentParser(description="Export MySQL stock data & synthesize 7 timeframes")
    parser.add_argument("--host", default=os.environ.get("MYSQL_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MYSQL_PORT", "3307")))
    parser.add_argument("--user", default=os.environ.get("MYSQL_USER", "root"))
    parser.add_argument("--password", default=os.environ.get("MYSQL_PASSWORD", "Madhura@2105"))
    parser.add_argument("--database", default=os.environ.get("MYSQL_DB", "stock_data"))
    parser.add_argument("--output-dir", default="./data")
    parser.add_argument("--limit-stocks", type=int, default=None)
    args = parser.parse_args()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Connecting to MySQL on %s:%d (db: %s)", args.host, args.port, args.database)
    conn = connect_mysql(args.host, args.port, args.user, args.password, args.database)
    cursor = conn.cursor()

    cursor.execute("SHOW TABLES")
    all_tables = [t[0] for t in cursor.fetchall()]
    meta = {"company", "company_index", "index_master", "app_settings", "data_quality_summary"}
    price_tables = [t for t in all_tables if t not in meta]

    if args.limit_stocks:
        price_tables = price_tables[: args.limit_stocks]

    logger.info("Exporting and synthesizing %d stocks to %s", len(price_tables), out_path)
    count = 0
    for tbl in price_tables:
        try:
            if export_stock(conn, tbl, out_path):
                count += 1
                if count % 25 == 0:
                    logger.info("Processed %d / %d stocks...", count, len(price_tables))
        except Exception as e:
            logger.warning("Error processing %s: %s", tbl, e)

    conn.close()
    logger.info("Export complete: %d stocks synthesized into 7 timeframes at %s", count, out_path)


if __name__ == "__main__":
    main()
