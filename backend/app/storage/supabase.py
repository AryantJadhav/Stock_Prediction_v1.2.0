"""Minimal Supabase (PostgREST) client.

Uses the service_role key, which bypasses row-level security. That is
appropriate here precisely because the browser never talks to Supabase: every
request originates in this backend, which has already verified the caller's
Clerk session and scopes the query to that user's id. The anon key is not used
at all, and RLS is left enabled with no policies so a leaked anon key reaches
nothing.
"""
from __future__ import annotations

from typing import Any

import httpx

from ..errors import AppError

TIMEOUT_S = 15


class SupabaseClient:
    def __init__(self, url: str, service_key: str, http: httpx.AsyncClient):
        self._url = (url or "").rstrip("/")
        self._key = (service_key or "").strip()
        self._http = http

    @property
    def configured(self) -> bool:
        return bool(self._url and self._key)

    def _headers(self, **extra: str) -> dict[str, str]:
        return {"apikey": self._key, "Authorization": f"Bearer {self._key}", **extra}

    def _require(self) -> None:
        if not self.configured:
            raise AppError(503, "Supabase is not configured. Set SUPABASE_URL and "
                                "SUPABASE_SERVICE_KEY in the backend environment.")

    async def _send(self, method: str, table: str, *, params: dict[str, str] | None = None,
                    headers: dict[str, str] | None = None, json: Any = None) -> httpx.Response:
        self._require()
        try:
            return await self._http.request(
                method, f"{self._url}/rest/v1/{table}", params=params, json=json,
                headers=self._headers(**(headers or {})), timeout=TIMEOUT_S)
        except httpx.HTTPError as error:
            raise AppError(502, f"Could not reach Supabase: {error}") from error

    @staticmethod
    def _check(response: httpx.Response, action: str) -> None:
        if response.status_code >= 300:
            raise AppError(502, f"Supabase {action} failed ({response.status_code}): {response.text}")

    async def upsert(self, table: str, row: dict[str, Any]) -> None:
        """Insert or update one row, matched on the primary key.

        resolution=merge-duplicates makes saving twice update rather than fail
        on the duplicate key -- and, importantly, columns absent from `row` are
        left untouched, which is what lets callers update just one field.
        """
        response = await self._send(
            "POST", table, json=row,
            headers={"Content-Type": "application/json",
                     "Prefer": "resolution=merge-duplicates,return=minimal"})
        self._check(response, "upsert")

    async def select_one(self, table: str, column: str, value: str) -> dict[str, Any] | None:
        response = await self._send("GET", table, params={column: f"eq.{value}", "limit": "1"})
        self._check(response, "select")
        try:
            rows = response.json()
        except ValueError as error:
            raise AppError(502, f"Unreadable Supabase response: {error}") from error
        return rows[0] if isinstance(rows, list) and rows else None

    async def delete_one(self, table: str, column: str, value: str) -> None:
        response = await self._send("DELETE", table, params={column: f"eq.{value}"},
                                    headers={"Prefer": "return=minimal"})
        self._check(response, "delete")
