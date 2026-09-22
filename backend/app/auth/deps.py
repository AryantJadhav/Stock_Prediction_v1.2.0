"""FastAPI dependencies for identifying the caller."""
from __future__ import annotations

from fastapi import Header, Request

from ..errors import AppError
from .sessions import Session


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


async def current_session(request: Request, authorization: str | None = Header(default=None)) -> Session:
    session = request.app.state.sessions.get(bearer_token(authorization))
    if session is None:
        raise AppError(401, "Not signed in")
    return session


async def current_user(request: Request, authorization: str | None = Header(default=None)) -> str:
    """Clerk user id of the caller. Always derived from the session token,
    never from a request parameter, so there is no way to name another user."""
    return (await current_session(request, authorization)).user_id
