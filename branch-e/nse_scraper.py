from __future__ import annotations

import datetime as dt
import html
import re
import time
from dataclasses import dataclass, asdict, field

import requests
# pyrefly: ignore [missing-import]
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

API = "https://www.nseindia.com/api/corporate-announcements"
ANN_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-announcements"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": ANN_PAGE,
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean(value) -> str:
    """NSE returns the literal string 'None' for empty fields; treat it as empty."""
    if value is None:
        return ""
    text = _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", str(value)))).strip()
    return "" if text == "None" else text


@dataclass
class Announcement:
    news_id: str
    symbol: str
    isin: str
    company: str
    category: str
    headline: str
    announced_at: str          # NSE dissemination timestamp
    exchange_received_at: str
    time_taken: str            # NSE's own "difference" -- delay between filing and dissemination
    has_xbrl: str
    attachment_url: str
    nse_url: str
    scraped_at: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))

    def as_dict(self) -> dict:
        return asdict(self)


def normalise(row: dict) -> Announcement:
    symbol = clean(row.get("symbol"))
    return Announcement(
        news_id=clean(row.get("seq_id")) or f"{symbol}-{clean(row.get('dt'))}",
        symbol=symbol,
        isin=clean(row.get("sm_isin")),
        company=clean(row.get("sm_name")),
        category=clean(row.get("desc")),
        headline=clean(row.get("attchmntText")),
        announced_at=clean(row.get("exchdisstime")) or clean(row.get("an_dt")),
        exchange_received_at=clean(row.get("an_dt")),
        time_taken=clean(row.get("difference")),
        has_xbrl=clean(row.get("hasXbrl")),
        attachment_url=clean(row.get("attchmntFile")),
        nse_url=f"https://www.nseindia.com/get-quotes/equity?symbol={symbol}" if symbol else "",
    )


class SessionExpired(RuntimeError):
    """NSE answered 401/403 -- its cookies have expired; the page must be visited again."""


def new_session() -> requests.Session:
    """Open the announcements page first, as a browser would, so NSE hands over its cookies."""
    session = requests.Session()
    try:
        session.get(ANN_PAGE, headers={"User-Agent": HEADERS["User-Agent"],
                                       "Accept-Language": HEADERS["Accept-Language"]}, timeout=20)
    except requests.RequestException:
        pass
    time.sleep(1.0)
    return session


@retry(retry=retry_if_exception_type((requests.RequestException, ValueError)),
       stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1.5, min=2, max=20), reraise=True)
def _get(session: requests.Session, params: dict) -> list[dict]:
    resp = session.get(API, params=params, headers=HEADERS, timeout=30)
    if resp.status_code in (401, 403):
        raise SessionExpired(f"NSE returned {resp.status_code}")
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict):     # some queries wrap the rows
        data = data.get("data") or []
    return data


def _fetch_day(session: requests.Session, day: dt.date, symbol: str) -> list[Announcement]:
    d = day.strftime("%d-%m-%Y")
    params = {"index": "equities", "from_date": d, "to_date": d}
    if symbol:
        params["symbol"] = symbol
    return [normalise(row) for row in _get(session, params)]


def fetch(
    from_date: dt.date | None = None,
    to_date: dt.date | None = None,
    symbol: str = "",
    verbose: bool = True,
    pause: float = 1.0,
) -> list[Announcement]:
    """Pull every announcement in the window, one calendar day at a time.

    NSE returns a whole day in one response (no pagination). Walking day by day keeps
    each response small and mirrors the BSE scraper. If NSE's cookies expire mid-run
    (401/403), the page is visited once more and the day is retried.
    """
    to_date = to_date or dt.date.today()
    from_date = from_date or to_date
    if from_date > to_date:
        from_date, to_date = to_date, from_date

    session = new_session()
    out: list[Announcement] = []
    seen: set[str] = set()
    day = from_date
    while day <= to_date:
        try:
            items = _fetch_day(session, day, symbol)
        except SessionExpired:
            session = new_session()
            items = _fetch_day(session, day, symbol)
        new = 0
        for ann in items:
            if ann.news_id in seen:
                continue
            seen.add(ann.news_id)
            out.append(ann)
            new += 1
        if verbose and from_date != to_date:
            print(f"  {day}: {new}")
        day += dt.timedelta(days=1)
        if day <= to_date:
            time.sleep(pause)   # be polite
    return out


if __name__ == "__main__":
    # Quick smoke test: python nse_scraper.py
    today = dt.date.today()
    items = fetch(from_date=today, to_date=today)
    print(f"\nFetched {len(items)} announcements for {today}")
    for a in items[:5]:
        print(f"  [{a.symbol}] {a.company} | {a.category}")
        print(f"      {a.headline[:140]}")
