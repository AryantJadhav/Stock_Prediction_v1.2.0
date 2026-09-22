"""Sign-in endpoints.

Clerk owns identity (accounts, passwords, resets, MFA). The browser signs in with
Clerk, then exchanges Clerk's short-lived JWT here for a normal 12-hour app
session, so every other endpoint only needs a cheap session lookup.

The old backend's local username/password endpoints (/register, /login) are not
carried over: no page used them, and Clerk covers sign-in.
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, Field

from ..auth.deps import bearer_token, current_session
from ..auth.sessions import Session
from ..errors import AppError

router = APIRouter(prefix="/api/auth", tags=["auth"])

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
MAX_DISPLAY_NAME = 80


class ClerkExchange(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    token: str = Field(min_length=1)
    display_name: str | None = Field(default=None, alias="displayName")
    email: str | None = None


def _clean_display_name(candidate: str | None, fallback: str) -> str:
    """Display name is client-supplied and rendered by the UI, so strip control
    characters and cap the length. It is cosmetic; the verified id is `sub`."""
    text = _CONTROL_CHARS.sub("", candidate or "").strip()[:MAX_DISPLAY_NAME]
    return text or fallback


@router.post("/clerk")
async def exchange_clerk_token(body: ClerkExchange, request: Request):
    """Exchange a verified Clerk session token for an app session.

    The display name comes from the client because Clerk's default session token
    carries only the opaque user id -- fine for identity (the id is the verified
    part), cosmetic only for display.
    """
    claims = await request.app.state.clerk.verify(body.token)
    subject = str(claims.get("sub") or "")
    if not subject:
        raise AppError(401, "Token has no subject")
    display = _clean_display_name(body.display_name, subject)
    # Mirror the user into Supabase so the app has its own record to join
    # against. Best effort -- record_sign_in never raises.
    await request.app.state.users.record_sign_in(subject, display, body.email)
    return {"token": request.app.state.sessions.issue(subject, display), "username": display}


@router.get("/me")
async def me(session: Session = Depends(current_session)):
    """Who the caller is. 401 when the token is missing, unknown or expired."""
    return {"username": session.display_name, "userId": session.user_id}


@router.post("/logout")
async def logout(request: Request, authorization: str | None = Header(default=None)):
    request.app.state.sessions.revoke(bearer_token(authorization))
    return {"signedOut": True}
