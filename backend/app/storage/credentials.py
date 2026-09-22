"""Per-user Sharekhan credentials, stored in Supabase with secrets encrypted.

Every method takes the owner's Clerk user id, which callers derive from the
verified session -- never from a request parameter. That is what makes this
per-user: the row key is not part of anything a client can send.

The secret key and access token are encrypted by CredentialCipher before they
leave this process, so Supabase stores ciphertext. The API key is stored in
clear: it is not a secret on its own (it appears in the Sharekhan login URL), and
keeping it readable makes support and debugging far easier.

Column names are unchanged from the previous backend, so existing rows work.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ..errors import AppError
from .cipher import CredentialCipher
from .supabase import SupabaseClient

TABLE = "user_broker_credentials"


@dataclass(frozen=True)
class Decrypted:
    api_key: str | None
    secret_key: str | None
    access_token: str | None
    token_issued_at: str | None
    customer_id: str | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blank(row: dict[str, Any], field: str) -> bool:
    value = row.get(field)
    return value is None or not str(value).strip()


class CredentialStore:
    def __init__(self, supabase: SupabaseClient, cipher: CredentialCipher):
        self._supabase = supabase
        self._cipher = cipher

    def storage_status(self) -> dict[str, bool]:
        return {"supabaseConfigured": self._supabase.configured,
                "encryptionConfigured": self._cipher.configured}

    async def _row(self, user_id: str) -> dict[str, Any] | None:
        return await self._supabase.select_one(TABLE, "clerk_user_id", user_id)

    async def summary(self, user_id: str) -> dict[str, Any]:
        """What is on file. Reports whether a secret exists, never the secret:
        an endpoint that handed back decrypted broker credentials would undo the
        point of encrypting them."""
        row = await self._row(user_id)
        if row is None:
            return {"stored": False, "apiKey": None, "customerId": None,
                    "hasSecret": False, "hasAccessToken": False, "tokenIssuedAt": None}
        return {
            "stored": True,
            "apiKey": row.get("sharekhan_api_key"),
            # An account NUMBER, not a credential: it grants nothing on its own,
            # and returning it lets the form prefill without retyping.
            "customerId": row.get("sharekhan_customer_id"),
            "hasSecret": not _blank(row, "sharekhan_secret"),
            "hasAccessToken": not _blank(row, "access_token"),
            "tokenIssuedAt": row.get("token_issued_at"),
        }

    def _require_storage(self) -> None:
        if not self._supabase.configured:
            raise AppError(503, "Cloud storage is not configured, so nothing was saved. "
                                "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set.")

    def _encrypt_secret(self, secret: str, label: str) -> str:
        encrypted = self._cipher.encrypt(secret.strip())
        if encrypted is None:  # pragma: no cover - encrypt() raises when unconfigured
            raise AppError(503, f"The {label} could not be encrypted, so it was not saved.")
        return encrypted

    async def save(self, user_id: str, api_key: str, secret_key: str | None,
                   customer_id: str | None) -> dict[str, Any]:
        self._require_storage()
        row: dict[str, Any] = {"clerk_user_id": user_id, "sharekhan_api_key": api_key.strip()}
        if customer_id and customer_id.strip():
            row["sharekhan_customer_id"] = customer_id.strip()
        # Only overwrite the secret when one was supplied, so the UI can update
        # just the API key without forcing the user to retype a key it cannot see.
        if secret_key and secret_key.strip():
            row["sharekhan_secret"] = self._encrypt_secret(secret_key, "secret key")
        row["updated_at"] = _now()
        await self._supabase.upsert(TABLE, row)
        return await self.summary(user_id)

    async def save_access_token(self, user_id: str, access_token: str) -> None:
        """Persist the daily token so a restart does not force a fresh login."""
        if not access_token or not access_token.strip():
            return
        self._require_storage()
        await self._supabase.upsert(TABLE, {
            "clerk_user_id": user_id,
            "access_token": self._encrypt_secret(access_token, "access token"),
            "token_issued_at": _now(),
            "updated_at": _now(),
        })

    async def save_customer_id(self, user_id: str, customer_id: str) -> dict[str, Any]:
        """Stored on its own: step 1 of the form comes before the API keys exist."""
        self._require_storage()
        await self._supabase.upsert(TABLE, {
            "clerk_user_id": user_id,
            "sharekhan_customer_id": customer_id.strip(),
            "updated_at": _now(),
        })
        return await self.summary(user_id)

    async def save_secondary(self, user_id: str, api_key: str, secret_key: str | None) -> dict[str, Any]:
        """Optional second key set, kept in separate columns of the same row so
        every credential for one account sits behind one lookup."""
        self._require_storage()
        row: dict[str, Any] = {"clerk_user_id": user_id, "sharekhan_api_key_2": api_key.strip()}
        if secret_key and secret_key.strip():
            row["sharekhan_secret_2"] = self._encrypt_secret(secret_key, "second secret key")
        row["updated_at"] = _now()
        await self._supabase.upsert(TABLE, row)
        return await self.summary(user_id)

    async def save_secondary_access_token(self, user_id: str, access_token: str) -> None:
        if not access_token or not access_token.strip():
            return
        self._require_storage()
        await self._supabase.upsert(TABLE, {
            "clerk_user_id": user_id,
            "access_token_2": self._encrypt_secret(access_token, "second access token"),
            "token_2_issued_at": _now(),
            "updated_at": _now(),
        })

    async def delete(self, user_id: str) -> None:
        await self._supabase.delete_one(TABLE, "clerk_user_id", user_id)

    async def load(self, user_id: str) -> Decrypted | None:
        """Decrypted credentials for in-process use (the Sharekhan integration).
        Deliberately not exposed over HTTP."""
        row = await self._row(user_id)
        if row is None:
            return None
        return Decrypted(row.get("sharekhan_api_key"),
                         self._cipher.decrypt(row.get("sharekhan_secret")),
                         self._cipher.decrypt(row.get("access_token")),
                         row.get("token_issued_at"),
                         row.get("sharekhan_customer_id"))

    async def load_secondary(self, user_id: str) -> Decrypted | None:
        row = await self._row(user_id)
        if row is None:
            return None
        return Decrypted(row.get("sharekhan_api_key_2"),
                         self._cipher.decrypt(row.get("sharekhan_secret_2")),
                         self._cipher.decrypt(row.get("access_token_2")),
                         row.get("token_2_issued_at"),
                         row.get("sharekhan_customer_id"))
