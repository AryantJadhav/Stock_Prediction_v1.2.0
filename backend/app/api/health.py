"""Readiness and dependency reporting.

/api/health is cheap and unauthenticated: the launcher polls it until the server
answers, so it must never wait on a database or a network call. It reports what
is *configured*, not what is *reachable*.

/api/health/dependencies actually probes MySQL, and needs a session because a
database error message can name hosts and users.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from ..auth.deps import current_user

router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
async def health(request: Request):
    state = request.app.state
    return {
        "status": "ok",
        "clerkIssuer": state.clerk.issuer,
        "supabaseConfigured": state.supabase.configured,
        "encryptionConfigured": state.cipher.configured,
        "activeSessions": len(state.sessions),
    }


@router.get("/dependencies")
async def dependencies(request: Request, _user: str = Depends(current_user)):
    # PyMySQL blocks; keep it off the event loop so a dead database cannot stall
    # every other request for its connect timeout.
    mysql = await asyncio.to_thread(request.app.state.db.ping)
    return {"mysql": mysql,
            "supabase": {"configured": request.app.state.supabase.configured},
            "encryption": {"configured": request.app.state.cipher.configured}}
