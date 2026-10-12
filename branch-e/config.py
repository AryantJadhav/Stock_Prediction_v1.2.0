"""Central config. Everything is read from .env so no secrets live in code."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "y")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Triage runs on every announcement (~1,700/day in results season), so it needs the
# cheap high-throughput model. Deep analysis runs on a handful, with a PDF attached.
TRIAGE_MODEL = os.getenv("TRIAGE_MODEL", "gemini-3.6-flash").strip()
DEEP_MODEL = os.getenv("DEEP_MODEL", "gemini-3.1-pro-preview").strip()

# --- Google Sheets ---
# Two ways to authenticate, tried in this order:
#   1. Service-account key file  - simplest, but many orgs now block key creation
#      via the iam.disableServiceAccountKeyCreation policy.
#   2. OAuth desktop client      - you log in as yourself once; no key file exists,
#      so the policy does not apply. See README.
GOOGLE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
GOOGLE_OAUTH_CLIENT_JSON = os.getenv("GOOGLE_OAUTH_CLIENT_JSON", "").strip()
GOOGLE_SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "").strip()
SHEET_TAB = os.getenv("SHEET_TAB", "Announcements").strip()

# --- Telegram ---
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# --- Behaviour ---
LOOKBACK_DAYS = _int("LOOKBACK_DAYS", 0)
ALERT_MIN_SCORE = _int("ALERT_MIN_SCORE", 3)
DEEP_MIN_SCORE = _int("DEEP_MIN_SCORE", 2)
TRIAGE_BATCH_SIZE = _int("TRIAGE_BATCH_SIZE", 12)
# Deep-analysis calls run in parallel. Raise for speed, lower if you hit 429s.
DEEP_CONCURRENCY = _int("DEEP_CONCURRENCY", 6)
# BSE often files one event several times (results + board-meeting outcome + the
# PDF re-filed under another category). Collapse a company to its single strongest
# alert per digest so the phone buzzes once per event, not three times.
ONE_ALERT_PER_COMPANY = _bool("ONE_ALERT_PER_COMPANY", True)
FETCH_PDF = _bool("FETCH_PDF", True)
PDF_MAX_CHARS = _int("PDF_MAX_CHARS", 12000)

# --- Local state ---
STATE_DIR = ROOT / ".state"
STATE_DIR.mkdir(exist_ok=True)
SEEN_FILE = STATE_DIR / "seen_newsids.txt"
CACHE_DIR = STATE_DIR / "pdf_cache"
CACHE_DIR.mkdir(exist_ok=True)
# Cached OAuth refresh token. Treat this like a password.
GOOGLE_TOKEN_FILE = STATE_DIR / "google_token.json"


def oauth_client_file() -> Path | None:
    """Path to the OAuth desktop-client secrets, explicit or auto-discovered."""
    if GOOGLE_OAUTH_CLIENT_JSON:
        path = Path(GOOGLE_OAUTH_CLIENT_JSON)
        return path if path.exists() else None
    # Google names these downloads client_secret_<long-id>.json; just find one.
    for candidate in sorted(ROOT.glob("client_secret*.json")):
        return candidate
    return None


def service_account_file() -> Path | None:
    if not GOOGLE_SERVICE_ACCOUNT_JSON:
        return None
    path = Path(GOOGLE_SERVICE_ACCOUNT_JSON)
    return path if path.exists() else None


def sheet_key() -> str:
    """Accept either a bare key or a full Google Sheets URL."""
    raw = GOOGLE_SHEET_ID
    if "/spreadsheets/d/" in raw:
        return raw.split("/spreadsheets/d/")[1].split("/")[0]
    return raw
