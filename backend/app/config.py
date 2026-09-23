"""Settings, read from the environment and an optional backend/.env file.

Everything has a default so the server can always boot. A missing Supabase key,
encryption key or database is a reportable state (see /api/health), not a
startup failure -- the old backend once exited on an unreachable database and
every page then showed ERR_CONNECTION_REFUSED.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Bound to loopback on purpose: this is a local app, and the old server
    # listened on every interface with an unauthenticated price socket.
    host: str = "127.0.0.1"
    # 8081, unchanged, so the origin already allowed in the Clerk dashboard
    # keeps working.
    port: int = 8081

    clerk_issuer: str = "https://loved-orca-28.clerk.accounts.dev"
    # Public by design (it identifies the Clerk instance to the browser). Must belong to
    # the same instance as clerk_issuer.
    clerk_publishable_key: str = "pk_test_bG92ZWQtb3JjYS0yOC5jbGVyay5hY2NvdW50cy5kZXYk"
    session_ttl_hours: int = 12

    supabase_url: str = ""
    supabase_service_key: str = ""
    app_encryption_key: str = ""

    mysql_host: str = Field("localhost", validation_alias=AliasChoices("BRANCH_A_MYSQL_HOST", "mysql_host"))
    mysql_port: int = Field(3306, validation_alias=AliasChoices("BRANCH_A_MYSQL_PORT", "mysql_port"))
    mysql_user: str = Field("root", validation_alias=AliasChoices("BRANCH_A_MYSQL_USER", "mysql_user"))
    mysql_password: str = Field("", validation_alias=AliasChoices("BRANCH_A_MYSQL_PASSWORD", "mysql_password"))
    mysql_database: str = Field("Stock_market_new_data", validation_alias=AliasChoices("MARKET_DB", "mysql_database"))

    sharekhan_customer_id: str = ""
    # Optional Sharekhan settings. A version id switches the login handshake to
    # the URL-safe variant, so leave it blank unless Sharekhan gave you one.
    sharekhan_vendor_key: str = ""
    sharekhan_version_id: str = ""
    sharekhan_state: int = 12345

    # Where the BUILT UI lives (`npm run build` in frontend/). Served at "/" when it exists.
    frontend_dir: Path = BACKEND_DIR.parent / "frontend" / "dist"
    # Daily feed-quality reports (reconciliation/<date>.json) are written here.
    data_dir: Path = BACKEND_DIR / "data"

    # Where the prediction panel's proxy looks. No model is designated production-ready yet (see the
    # per-branch status docs at the repo root); this is left pointed at a sensible local default so
    # the panel shows an honest "not reachable" until a real service is running here.
    prediction_service_url: str = Field("http://127.0.0.1:8100",
                                        validation_alias=AliasChoices("PREDICTION_SERVICE_URL", "prediction_service_url"))


def load_settings() -> Settings:
    return Settings()
