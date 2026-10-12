from __future__ import annotations

import datetime as dt
import html
import re
import threading
import time
from dataclasses import dataclass, asdict, field
from typing import Iterable

import requests
# pyrefly: ignore [missing-import]
from tenacity import retry, stop_after_attempt, wait_exponential

API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
ATTACH_BASE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
ANN_PAGE = "https://www.bseindia.com/corporates/ann.html"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": ANN_PAGE,
    "Origin": "https://www.bseindia.com",
    "Sec-Fetch-Site": "same-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
    "Connection": "keep-alive",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean(value) -> str:
    """BSE embeds HTML entities and stray tags in the subject/headline fields."""
    if value is None:
        return ""
    text = _TAG_RE.sub(" ", str(value))
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


@dataclass
class Announcement:
    news_id: str
    scrip_code: str
    company: str
    category: str
    subcategory: str
    headline: str
    summary: str
    announced_at: str          # BSE dissemination timestamp
    exchange_received_at: str
    time_taken: str            # BSE's own "TimeDiff" -- delay between filing and dissemination
    is_critical: str
    attachment: str
    attachment_url: str
    bse_url: str
    scraped_at: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def text_for_llm(self) -> str:
        parts = [
            f"Company: {self.company} (BSE code {self.scrip_code})",
            f"Category: {self.category} / {self.subcategory}",
            f"Headline: {self.headline}",
        ]
        if self.summary and self.summary != self.headline:
            parts.append(f"Detail: {self.summary}")
        parts.append(f"Filed: {self.announced_at}")
        return "\n".join(parts)


def _pick(row: dict, *keys, default="") -> str:
    """BSE has renamed fields more than once; try each candidate in order."""
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return clean(row[key])
    return default


def normalise(row: dict) -> Announcement:
    attachment = _pick(row, "ATTACHMENTNAME", "Attachmentname", "MORE")
    news_id = _pick(row, "NEWSID", "NewsId") or f"{_pick(row, 'SCRIP_CD')}-{_pick(row, 'DT_TM')}"
    return Announcement(
        news_id=news_id,
        scrip_code=_pick(row, "SCRIP_CD", "ScripCode"),
        company=_pick(row, "SLONGNAME", "Slongname", "COMPANYNAME"),
        category=_pick(row, "CATEGORYNAME", "News_category", "ANNOUNCEMENT_TYPE"),
        subcategory=_pick(row, "SUBCATNAME", "News_sub_category"),
        headline=_pick(row, "NEWSSUB", "HEADLINE", "NEWS_SUBJECT"),
        summary=_pick(row, "MORE", "HEADLINE", "NEWSSUB"),
        announced_at=_pick(row, "DissemDT", "News_submission_dt", "DT_TM"),
        exchange_received_at=_pick(row, "News_submission_dt", "NEWS_DT", "DT_TM"),
        time_taken=_pick(row, "TimeDiff"),
        is_critical=_pick(row, "CRITICALNEWS"),
        attachment=attachment,
        attachment_url=(ATTACH_BASE + attachment) if attachment.lower().endswith(".pdf") else "",
        bse_url=f"https://www.bseindia.com/stock-share-price/x/x/{_pick(row, 'SCRIP_CD')}/corp-announcements/",
    )


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1.5, min=2, max=20))
def _get(session: requests.Session, params: dict) -> dict:
    resp = session.get(API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    if not resp.text.strip():
        raise RuntimeError("BSE returned an empty body (usually a blocked/missing Referer header)")
    return resp.json()


def _fetch_day(
    session: requests.Session,
    day: dt.date,
    scrip_code: str,
    category: str,
    max_pages: int,
    verbose: bool,
) -> list[Announcement]:
    """Every announcement for a single date, following pagination to the end."""
    ymd = day.strftime("%Y%m%d")
    out: list[Announcement] = []
    seen: set[str] = set()
    page_size = 0
    total_pages = 0

    for page in range(1, max_pages + 1):
        params = {
            "pageno": page,
            "strCat": category,
            "strPrevDate": ymd,
            "strScrip": scrip_code,
            "strSearch": "P",
            "strToDate": ymd,
            "strType": "C",
            "subcategory": "-1",
        }
        data = _get(session, params)
        rows: Iterable[dict] = data.get("Table") or []
        if not rows:
            break

        rows = list(rows)
        for row in rows:
            ann = normalise(row)
            if ann.news_id in seen:
                continue
            seen.add(ann.news_id)
            out.append(ann)

        if verbose:
            print(f"    page {page}: +{len(rows)} rows (running total {len(out)})")

        # BSE tells us how far to go in two different places, neither reliably.
        # Learn the page size from page 1 rather than hard-coding it.
        if page == 1:
            page_size = len(rows)
            try:
                total_pages = int(rows[0].get("TotalPageCnt") or 0)
            except (TypeError, ValueError, AttributeError):
                total_pages = 0

        total_rows = 0
        table1 = data.get("Table1") or []
        if table1:
            try:
                total_rows = int(table1[0].get("ROWCNT") or table1[0].get("Rowcnt") or 0)
            except (TypeError, ValueError):
                total_rows = 0

        if total_rows and len(out) >= total_rows:
            break
        if total_pages and page >= total_pages:
            break
        if page_size and len(rows) < page_size:  # short page = last page
            break
        time.sleep(0.6)  # be polite; BSE throttles aggressive clients

    return out


def fetch(
    from_date: dt.date | None = None,
    to_date: dt.date | None = None,
    scrip_code: str = "",
    category: str = "-1",
    max_pages: int = 60,
    verbose: bool = True,
) -> list[Announcement]:
    """Pull every announcement in the window, one calendar day at a time.

    The endpoint accepts strPrevDate/strToDate as a range, but a range spanning
    more than one day returns a bare `{}` instead of data - silently, with HTTP
    200. Passing the same date for both bounds works. So we walk the window day
    by day and merge, which also keeps each pagination cursor small.
    """
    to_date = to_date or dt.date.today()
    from_date = from_date or to_date
    if from_date > to_date:
        from_date, to_date = to_date, from_date

    session = requests.Session()
    # Warm the session so BSE hands us its cookies before the XHR.
    try:
        session.get(ANN_PAGE, headers=HEADERS, timeout=20)
    except requests.RequestException:
        pass

    out: list[Announcement] = []
    seen: set[str] = set()
    multi_day = from_date != to_date

    day = from_date
    while day <= to_date:
        if verbose and multi_day:
            print(f"  {day}:")
        for ann in _fetch_day(session, day, scrip_code, category, max_pages, verbose):
            if ann.news_id in seen:
                continue
            seen.add(ann.news_id)
            out.append(ann)
        day += dt.timedelta(days=1)
        if day <= to_date:
            time.sleep(0.6)

    return out


def fetch_pdf_text(url: str, cache_dir=None, max_chars: int = 12000) -> str:
    """Best-effort text extraction from the announcement PDF. Never raises."""
    if not url:
        return ""
    try:
        import pdfplumber
    except ImportError:
        return ""

    import io
    from pathlib import Path

    try:
        if cache_dir:
            cached = Path(cache_dir) / (url.rsplit("/", 1)[-1] + ".txt")
            if cached.exists():
                return cached.read_text(encoding="utf-8")[:max_chars]

        resp = requests.get(url, headers=HEADERS, timeout=45)
        resp.raise_for_status()
        chunks = []
        with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
            for page in pdf.pages[:15]:
                chunks.append(page.extract_text() or "")
        text = _WS_RE.sub(" ", "\n".join(chunks)).strip()

        if cache_dir:
            # Deep analysis runs multi-threaded, so two workers can land on the same
            # attachment. Write to a unique temp file and rename, so a reader never
            # sees a half-written cache entry.
            import os
            tmp = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, cached)
        return text[:max_chars]
    except Exception:
        return ""


if __name__ == "__main__":
    # Quick smoke test: python bse_scraper.py
    today = dt.date.today()
    items = fetch(from_date=today, to_date=today)
    print(f"\nFetched {len(items)} announcements for {today}")
    for a in items[:5]:
        print(f"  [{a.scrip_code}] {a.company} | {a.category}/{a.subcategory}")
        print(f"      {a.headline[:140]}")
