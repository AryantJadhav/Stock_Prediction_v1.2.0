"""
Diagnostic for the BSE endpoint. Run when fetch() returns 0 rows:

    python debug_bse.py

Prints the raw HTTP status, response size, JSON keys and the field names on the
first row, then retries with a few parameter variations. The point is to tell
apart the three failure modes that all look identical from the outside:

  * throttling / IP block   -> 200 with an empty or tiny body
  * changed parameters      -> 200, valid JSON, "Table" present but empty
  * renamed fields          -> rows come back, but under different key names
"""
from __future__ import annotations

import datetime as dt
import json

import requests

from bse_scraper import API, ANN_PAGE, HEADERS


def probe(session: requests.Session, label: str, params: dict) -> int:
    print(f"\n--- {label} ---")
    print("    params:", json.dumps(params, separators=(",", ":")))
    try:
        resp = session.get(API, params=params, headers=HEADERS, timeout=30)
    except requests.RequestException as exc:
        print(f"    REQUEST FAILED: {exc}")
        return 0

    body = resp.text or ""
    print(f"    HTTP {resp.status_code} | {len(body)} bytes | "
          f"content-type: {resp.headers.get('Content-Type', '?')}")

    if not body.strip():
        print("    EMPTY BODY - this is what a block/throttle looks like.")
        return 0

    try:
        data = resp.json()
    except ValueError:
        print(f"    NOT JSON. First 300 chars:\n    {body[:300]!r}")
        return 0

    if not isinstance(data, dict):
        print(f"    Unexpected top-level type: {type(data).__name__}")
        return 0

    print(f"    top-level keys: {list(data.keys())}")
    for key, value in data.items():
        if isinstance(value, list):
            print(f"      {key}: {len(value)} rows")

    rows = data.get("Table") or []
    if not rows:
        print("    'Table' is empty -> endpoint reachable, but no data for these params.")
        return 0

    print(f"    FIRST ROW FIELDS: {list(rows[0].keys())}")
    print("    sample values:")
    for key in list(rows[0].keys())[:12]:
        val = str(rows[0][key])[:70]
        print(f"      {key:<24} = {val}")
    return len(rows)


def main() -> None:
    today = dt.date.today()
    ymd = today.strftime("%Y%m%d")
    print(f"Today: {today} ({ymd})")

    session = requests.Session()
    print("\nWarming session on the announcements page...")
    try:
        warm = session.get(ANN_PAGE, headers=HEADERS, timeout=20)
        print(f"    HTTP {warm.status_code} | cookies: {list(session.cookies.keys()) or 'none'}")
        if warm.status_code != 200:
            print("    ! Warm-up did not return 200. BSE may be blocking this IP.")
    except requests.RequestException as exc:
        print(f"    warm-up failed: {exc}")

    base = {
        "pageno": 1,
        "strCat": "-1",
        "strPrevDate": ymd,
        "strScrip": "",
        "strSearch": "P",
        "strToDate": ymd,
        "strType": "C",
        "subcategory": "-1",
    }

    yesterday = (today - dt.timedelta(days=1)).strftime("%Y%m%d")
    week_ago = (today - dt.timedelta(days=7)).strftime("%Y%m%d")

    variants = [
        ("current settings (today)", base),
        ("blank strSearch", {**base, "strSearch": ""}),
        ("last 7 days", {**base, "strPrevDate": week_ago}),
        ("yesterday only", {**base, "strPrevDate": yesterday, "strToDate": yesterday}),
        ("subcategory blank", {**base, "subcategory": ""}),
        ("single scrip: Reliance 500325", {**base, "strScrip": "500325",
                                           "strPrevDate": week_ago}),
    ]

    found = {}
    for label, params in variants:
        found[label] = probe(session, label, params)

    print("\n" + "=" * 58)
    print("SUMMARY")
    for label, count in found.items():
        print(f"  {count:>4} rows  {label}")

    if not any(found.values()):
        print("\nEverything returned 0.")
        print("  - If bodies were EMPTY: you are being throttled. Wait 15-30 min.")
        print("  - If bodies were valid JSON with an empty Table: the parameters or")
        print("    the endpoint changed. Compare against the real site's network tab.")
    elif found["current settings (today)"] == 0:
        print("\nToday is empty but another variant worked - so the endpoint is fine.")
        print("Either there genuinely are no filings under these exact parameters yet,")
        print("or the date window needs adjusting. Check LOOKBACK_DAYS.")


if __name__ == "__main__":
    main()
