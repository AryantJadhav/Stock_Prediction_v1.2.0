"""Mirrors Clerk users into Supabase.

Clerk remains the authority on identity -- passwords, verification and the user
id all live there. This table exists so the application's own data (broker
credentials, later watchlists or predictions) has something local to join
against, and so the operator can see who has used the app without opening the
Clerk dashboard. Only non-sensitive profile fields are copied.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from .supabase import SupabaseClient

log = logging.getLogger(__name__)

TABLE = "app_users"


class UserDirectory:
    def __init__(self, supabase: SupabaseClient):
        self._supabase = supabase

    async def record_sign_in(self, clerk_user_id: str, display_name: str | None, email: str | None) -> None:
        """Never raises: failing to write a bookkeeping row must not stop a login.

        first_seen_at is deliberately omitted from the payload -- the column
        default fills it on insert, and leaving it out of the merge means a later
        sign-in cannot overwrite the original value.
        """
        if not clerk_user_id or not self._supabase.configured:
            return
        try:
            existing = await self._supabase.select_one(TABLE, "clerk_user_id", clerk_user_id)
            count = 1 if existing is None else int(existing.get("sign_in_count") or 0) + 1
            row: dict[str, object] = {
                "clerk_user_id": clerk_user_id,
                "last_seen_at": datetime.now(timezone.utc).isoformat(),
                "sign_in_count": count,
            }
            if display_name and display_name.strip():
                row["display_name"] = display_name.strip()
            if email and email.strip():
                row["email"] = email.strip()
            await self._supabase.upsert(TABLE, row)
        except Exception as error:  # noqa: BLE001 - bookkeeping must never break sign-in
            log.warning("Could not record sign-in for %s: %s", clerk_user_id, error)
