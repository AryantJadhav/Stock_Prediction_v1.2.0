"""Environment-driven configuration. The marketaux API key is read from a
.env file (or the real environment) and never hardcoded into source -- see
branch-e/.env.example for the template and branch-e/.gitignore for why the
real .env is never committed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Loads branch-e/.env regardless of the caller's current working directory.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class NewsConfig:
    marketaux_api_key: str
    marketaux_base_url: str = "https://api.marketaux.com/v1/news/all"
    request_timeout_seconds: float = 15.0
    # marketaux "limit" per page is plan-dependent; 100 is a safe default across
    # tiers. page * limit cannot exceed marketaux's own 20,000-result ceiling.
    page_limit: int = 100
    max_pages_per_symbol: int = 5


def load_news_config() -> NewsConfig:
    key = os.environ.get("MARKETAUX_API_KEY")
    if not key:
        raise RuntimeError(
            "MARKETAUX_API_KEY is not set. Copy branch-e/.env.example to "
            "branch-e/.env and fill in your real key, or export it in your shell."
        )
    return NewsConfig(marketaux_api_key=key)
