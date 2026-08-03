"""Thin, defensive client for marketaux's /v1/news/all endpoint.

Verified against https://www.marketaux.com/documentation on 2026-08-01:
- Auth is a query param, api_token=..., not a header.
- symbols= filters by ticker; published_after/published_before accept
  "YYYY-MM-DD" (or a full ISO datetime).
- Pagination is limit + page; marketaux caps limit * page at 20,000 total.
- IMPORTANT LIMITATION: the /v1/news/all response does NOT include full
  article body text. Each article only has "title", "description" (meta
  description) and "snippet" (a short excerpt) -- there is no full-text
  field on this endpoint at any documented plan tier. FinBERT therefore
  only ever sees title+description+snippet here, not the full article.
  This is a weaker signal than full-article sentiment scoring would give;
  it is a limit of the data source, not a bug in this client.
- marketaux also returns its own per-entity sentiment_score (-1..1) for
  free, independent of whatever FinBERT computes -- both are kept in the
  output so you can compare them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime

import requests

from .config import NewsConfig


class MarketauxError(RuntimeError):
    pass


class MarketauxRateLimitError(MarketauxError):
    """HTTP 429 -- too many requests in the last 60s; caller should back off."""


class MarketauxQuotaExceededError(MarketauxError):
    """HTTP 402 -- plan's usage limit reached; retrying immediately won't help."""


@dataclass
class Article:
    uuid: str
    symbol: str
    title: str
    description: str
    snippet: str
    url: str
    published_at: datetime | None
    source: str
    marketaux_sentiment_score: float | None

    @property
    def text_for_sentiment(self) -> str:
        """Best available text for this article. See module docstring: this is
        title + description + snippet, never the full article body -- marketaux
        doesn't return that on this endpoint."""
        parts = [self.title, self.description, self.snippet]
        return " ".join(p.strip() for p in parts if p and p.strip())


def _parse_published_at(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_articles(payload: dict, requested_symbol: str) -> list[Article]:
    """Pure parsing, no I/O -- kept separate from fetch_news() so it's unit
    testable without a live API call."""
    articles = []
    for item in payload.get("data", []):
        entities = item.get("entities") or []
        match = next((e for e in entities if e.get("symbol") == requested_symbol), None)
        articles.append(Article(
            uuid=item.get("uuid", ""),
            symbol=requested_symbol,
            title=item.get("title") or "",
            description=item.get("description") or "",
            snippet=item.get("snippet") or "",
            url=item.get("url") or "",
            published_at=_parse_published_at(item.get("published_at")),
            source=item.get("source") or "",
            marketaux_sentiment_score=(match.get("sentiment_score") if match else None),
        ))
    return articles


def fetch_news(
    config: NewsConfig,
    symbol: str,
    published_after: str | date,
    published_before: str | date,
    *,
    max_retries: int = 3,
    backoff_seconds: float = 5.0,
) -> list[Article]:
    """Fetch all news for one symbol in [published_after, published_before),
    paginating up to config.max_pages_per_symbol pages (safety cap so one
    symbol can't silently burn your whole daily quota).

    Raises MarketauxQuotaExceededError / MarketauxRateLimitError rather than
    swallowing them, so a caller looping over many symbols can decide whether
    to stop the whole run (quota) or just retry (rate limit already retried
    internally up to max_retries).
    """
    def _fmt(value: str | date) -> str:
        return value.isoformat() if isinstance(value, date) else value

    all_articles: list[Article] = []
    for page in range(1, config.max_pages_per_symbol + 1):
        params = {
            "symbols": symbol,
            "published_after": _fmt(published_after),
            "published_before": _fmt(published_before),
            "language": "en",
            "limit": config.page_limit,
            "page": page,
            "api_token": config.marketaux_api_key,
        }
        response = None
        for attempt in range(max_retries):
            response = requests.get(config.marketaux_base_url, params=params, timeout=config.request_timeout_seconds)
            if response.status_code == 429:
                time.sleep(backoff_seconds * (attempt + 1))
                continue
            break
        if response is None:
            raise MarketauxError(f"No response for {symbol} page {page} after {max_retries} retries")
        if response.status_code == 402:
            raise MarketauxQuotaExceededError(f"marketaux usage limit reached (HTTP 402): {response.text[:300]}")
        if response.status_code == 429:
            raise MarketauxRateLimitError(f"marketaux rate limit still exceeded after {max_retries} retries")
        if response.status_code != 200:
            raise MarketauxError(f"marketaux HTTP {response.status_code} for {symbol} page {page}: {response.text[:300]}")

        payload = response.json()
        page_articles = _parse_articles(payload, symbol)
        all_articles.extend(page_articles)

        meta = payload.get("meta", {})
        found = meta.get("found", 0)
        returned = meta.get("returned", len(page_articles))
        if returned == 0 or page * config.page_limit >= found:
            break
    return all_articles
