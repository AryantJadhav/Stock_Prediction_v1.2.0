"""Google Sheets sink. Appends only genuinely new announcements, keyed on NEWSID.

Authentication supports both a service-account key file and an OAuth desktop login.
Many Google Cloud organisations enforce `iam.disableServiceAccountKeyCreation`, which
makes the key file impossible to obtain; the OAuth path exists for that case, since
it never creates a long-lived key and so falls outside the policy.
"""
from __future__ import annotations

import gspread

import config

# Only the Sheets scope. gspread needs Drive access for open_by_title() and for
# listing files, but we address the sheet by key, so the broader (and more
# consent-hostile) Drive scope is unnecessary.
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def _service_account_credentials(path):
    from google.oauth2.service_account import Credentials
    return Credentials.from_service_account_file(str(path), scopes=SCOPES)


def _save_token(creds) -> None:
    config.GOOGLE_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    try:  # best effort on Windows; harmless if it fails
        config.GOOGLE_TOKEN_FILE.chmod(0o600)
    except OSError:
        pass


def _oauth_credentials(allow_browser: bool):
    """Cached refresh token, refreshed silently; browser consent only when asked."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials as UserCredentials

    creds = None
    if config.GOOGLE_TOKEN_FILE.exists():
        try:
            creds = UserCredentials.from_authorized_user_file(
                str(config.GOOGLE_TOKEN_FILE), SCOPES
            )
        except Exception:
            creds = None

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save_token(creds)
            return creds
        except Exception as exc:
            # Refresh tokens die if the consent screen is still in "Testing"
            # (7-day expiry) or if access was revoked. Fall through to re-consent.
            if not allow_browser:
                raise RuntimeError(
                    f"Google login expired ({exc}). Run:  python main.py --google-login"
                ) from exc

    if not allow_browser:
        raise RuntimeError(
            "No Google login cached. Run this once:  python main.py --google-login"
        )

    client_file = config.oauth_client_file()
    if client_file is None:
        raise RuntimeError(
            "No OAuth client file found. Download the Desktop-app OAuth client JSON "
            "from Google Cloud Console into the project folder, or point "
            "GOOGLE_OAUTH_CLIENT_JSON at it. See the README."
        )

    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(str(client_file), SCOPES)
    # port=0 lets the OS pick a free port; the redirect URI is registered
    # automatically for Desktop-app clients.
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
    _save_token(creds)
    return creds


def credentials(allow_browser: bool = False):
    """Service account if a usable key exists, otherwise OAuth."""
    sa_file = config.service_account_file()
    if sa_file is not None:
        return _service_account_credentials(sa_file)
    return _oauth_credentials(allow_browser)


def login() -> None:
    """Interactive one-time consent. Caches the refresh token; raises on failure."""
    _oauth_credentials(allow_browser=True)


HEADERS = [
    "news_id", "scraped_at", "announced_at", "scrip_code", "company",
    "category", "subcategory", "headline",
    "impact_score", "direction", "confidence", "materiality", "event_type", "horizon",
    "expected_move", "summary", "why_it_matters", "key_numbers", "read_across",
    "counter_case", "missing_info", "alerted", "attachment_url",
]


def _open_ws(allow_browser: bool = False):
    if not config.sheet_key():
        raise RuntimeError("GOOGLE_SHEET_ID is not set in .env")

    sheet = gspread.authorize(credentials(allow_browser)).open_by_key(config.sheet_key())

    try:
        ws = sheet.worksheet(config.SHEET_TAB)
    except gspread.WorksheetNotFound:
        ws = sheet.add_worksheet(title=config.SHEET_TAB, rows=2000, cols=len(HEADERS))

    first_row = ws.row_values(1)
    if first_row != HEADERS:
        ws.update(range_name="A1", values=[HEADERS])
        ws.freeze(rows=1)
        ws.format("A1:W1", {"textFormat": {"bold": True},
                            "backgroundColor": {"red": 0.15, "green": 0.18, "blue": 0.23},
                            "horizontalAlignment": "LEFT"})
        try:
            ws.format("A1:W1", {"textFormat": {"bold": True, "foregroundColor":
                     {"red": 1, "green": 1, "blue": 1}}})
        except Exception:
            pass
    return ws


def existing_ids(ws) -> list[str]:
    """Ids already in the sheet, in row order (oldest first), deduped.

    Returns a list rather than a set so callers can preserve chronology when
    merging into the local seen-file.
    """
    return list(dict.fromkeys(v for v in ws.col_values(1)[1:] if v))


def _join(value) -> str:
    if isinstance(value, (list, tuple)):
        return " | ".join(str(v) for v in value if v)
    return str(value or "")


def build_row(ann, record: dict, score: int, alerted: bool) -> list:
    triage = record.get("triage") or {}
    deep = record.get("deep") or {}
    return [
        ann.news_id, ann.scraped_at, ann.announced_at, ann.scrip_code, ann.company,
        ann.category, ann.subcategory, ann.headline,
        score,
        deep.get("direction", ""),
        deep.get("confidence", triage.get("confidence", "")),
        triage.get("materiality", ""),
        deep.get("event_type", triage.get("event_type", "")),
        deep.get("horizon", ""),
        deep.get("expected_move", ""),
        deep.get("summary", triage.get("one_line", "")),
        deep.get("why_it_matters", ""),
        _join(deep.get("key_numbers")),
        _join(deep.get("read_across")),
        deep.get("counter_case", ""),
        deep.get("missing_info", ""),
        "YES" if alerted else "",
        ann.attachment_url,
    ]


def write(ws, rows: list[list]) -> int:
    if not rows:
        return 0
    ws.append_rows(rows, value_input_option="RAW")
    return len(rows)


def open_worksheet(allow_browser: bool = False):
    return _open_ws(allow_browser)
