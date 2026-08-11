"""Daily macro/event covariates merged onto the per-minute training frame.

VIX and GDELT event features are both lagged by one full calendar day before
being attached: a session trading on date T only ever sees the prior day's
close/event totals. VIX's own close for date T is not observed until after
that day's markets have closed, and GDELT's daily aggregates for date T are
not finalized until after date T ends -- using either same-day would leak
information a real trader would not have had yet.

GDELT coverage in this repo is currently sparse: only RELIANCE and TCS have
a data/events/*_gdelt_events_daily.csv file (2 of 500+ symbols in
parquet_stocks_final as of 2026-08-01). Symbols without a file fall back to
neutral defaults (0 events, 0 tone) rather than erroring, so training still
runs -- but the event covariates are effectively inert for almost every
symbol until more GDELT files are added.

Note: the symbol used to resolve a GDELT filename is whatever is in the
frame's "symbol" column at call time, which by the time this runs inside
prepare_minute_frame() has already passed through _mlflow_safe_category()
sanitization (e.g. "M&M" -> "M_M"). RELIANCE/TCS are unaffected since they
contain no special characters, but a future GDELT file for a symbol that
*does* need sanitizing (rare -- tickers are almost all plain alphanumerics)
must be named using the sanitized form for the lookup below to find it.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .calendars import (
    days_to_monthly_expiry,
    days_to_next_rbi_policy,
    is_monthly_expiry_day,
    is_rbi_policy_day,
)

VIX_COLUMN = "vix_prev_close"
EVENT_COLUMNS = ("event_count_prev", "goldstein_mean_prev", "tone_mean_prev")
CALENDAR_KNOWN_REALS = (VIX_COLUMN, "days_to_next_rbi_policy", "days_to_monthly_expiry", *EVENT_COLUMNS)
CALENDAR_KNOWN_CATEGORICALS = ("is_rbi_policy_day", "is_monthly_expiry_day")


def _lagged_daily_series(csv_path: Path, value_column: str, out_name: str) -> pd.DataFrame:
    """Read a date-indexed daily csv, forward-fill weekends/holidays, then lag
    by one day so a session on date T only ever sees the value known as of the
    close of T-1."""
    frame = pd.read_csv(csv_path, usecols=["date", value_column])
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    full_range = pd.date_range(frame.index.min(), frame.index.max(), freq="D")
    daily = frame[value_column].reindex(full_range).ffill()
    lagged = daily.shift(1)
    return lagged.rename(out_name).rename_axis("date").reset_index()


@lru_cache(maxsize=4)
def _cached_vix_daily(vix_csv: str) -> pd.DataFrame:
    return _lagged_daily_series(Path(vix_csv), "Close", VIX_COLUMN)


@lru_cache(maxsize=2048)
def _cached_event_daily(events_dir: str, symbol: str) -> pd.DataFrame:
    """Per-symbol GDELT daily events, lagged by 1 day. Empty (not an error)
    when no file exists for this symbol -- see module docstring."""
    path = Path(events_dir) / f"{symbol.upper()}_gdelt_events_daily.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", *EVENT_COLUMNS])
    frame = pd.read_csv(path, usecols=["date", "event_count", "goldstein_mean", "tone_mean"])
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    full_range = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    frame = frame.set_index("date").reindex(full_range).rename_axis("date").reset_index()
    # A day absent from GDELT genuinely means "no reported events" -- 0/neutral,
    # not a forward-filled stale reading (unlike VIX, which is always quoted).
    frame[["event_count", "goldstein_mean", "tone_mean"]] = frame[["event_count", "goldstein_mean", "tone_mean"]].fillna(0.0)
    for source, target in zip(("event_count", "goldstein_mean", "tone_mean"), EVENT_COLUMNS):
        frame[target] = frame[source].shift(1)
    return frame[["date", *EVENT_COLUMNS]]


def load_vix_daily(vix_csv: Path | str | None) -> pd.DataFrame | None:
    if vix_csv is None:
        return None
    path = Path(vix_csv)
    if not path.exists():
        raise FileNotFoundError(f"--macro-vix-csv does not exist: {path}")
    return _cached_vix_daily(str(path))


def attach_calendar_covariates(
    data: pd.DataFrame,
    vix_daily: pd.DataFrame | None,
    events_dir: Path | str | None,
) -> tuple[pd.DataFrame, dict]:
    """Attaches VIX + per-symbol GDELT covariates and the RBI policy calendar
    onto a frame already produced by prepare_minute_frame (must have
    "session_date" and "symbol" columns). Idempotent: calling this twice on an
    already-attached frame is a cheap no-op, since build_tft_dataset() and
    train.py both independently call prepare_minute_frame() on the same data.

    Uses Series.map() / .loc-based assignment throughout rather than
    DataFrame.merge(), deliberately: merge() resets the row index, and a
    naive re-merge here would silently misalign the RBI calendar columns
    assigned afterwards. map()/.loc preserve the caller's original index.
    """
    if VIX_COLUMN in data.columns:
        return data, {"already_attached": True}
    out = data.copy()
    if out.empty:
        for column in CALENDAR_KNOWN_REALS:
            out[column] = pd.Series(dtype="float64")
        for column in CALENDAR_KNOWN_CATEGORICALS:
            out[column] = pd.Series(dtype=object)  # matches is_rbi_policy_day()'s plain-str dtype
        return out, {"symbols_total": 0, "symbols_with_event_data": 0}

    join_date = pd.to_datetime(out["session_date"])

    if vix_daily is not None:
        vix_lookup = vix_daily.set_index("date")[VIX_COLUMN]
        out[VIX_COLUMN] = join_date.map(vix_lookup)
        # Fallback for dates outside VIX.csv's own coverage: its historical mean
        # is a far more neutral default than a literal 0, which VIX never reads.
        vix_fallback = float(vix_lookup.mean()) if vix_lookup.notna().any() else 0.0
    else:
        out[VIX_COLUMN] = np.nan
        vix_fallback = 0.0
    out[VIX_COLUMN] = out[VIX_COLUMN].fillna(vix_fallback)

    for column in EVENT_COLUMNS:
        out[column] = 0.0
    events_dir_str = str(events_dir) if events_dir is not None else None
    symbols_with_event_data: set[str] = set()
    if events_dir_str is not None:
        for symbol, idx in out.groupby("symbol", sort=False).groups.items():
            events = _cached_event_daily(events_dir_str, symbol)
            if events.empty:
                continue
            symbols_with_event_data.add(symbol)
            lookup = events.set_index("date")
            sub_dates = join_date.loc[idx]
            for column in EVENT_COLUMNS:
                out.loc[idx, column] = sub_dates.map(lookup[column]).fillna(0.0)

    out["days_to_next_rbi_policy"] = days_to_next_rbi_policy(join_date)
    out["is_rbi_policy_day"] = is_rbi_policy_day(join_date)
    out["days_to_monthly_expiry"] = days_to_monthly_expiry(join_date)
    out["is_monthly_expiry_day"] = is_monthly_expiry_day(join_date)

    coverage = {
        "symbols_total": int(out["symbol"].nunique()),
        "symbols_with_event_data": len(symbols_with_event_data),
    }
    return out, coverage
