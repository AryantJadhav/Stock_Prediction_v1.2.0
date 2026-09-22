"""App sessions, held in memory only.

Clerk tokens live about a minute; the app verifies one, then issues its own
12-hour session so every other endpoint needs only a cheap lookup. Sessions are
deliberately not persisted: a restart signs everyone out, which suits a
single-machine tool and keeps bearer tokens off disk.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Session:
    user_id: str        # Clerk `sub` -- the verified part
    display_name: str   # client-supplied, cosmetic only
    expires_at: float


class SessionStore:
    def __init__(self, ttl_seconds: float, clock=time.time):
        self._ttl = ttl_seconds
        self._clock = clock
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def issue(self, user_id: str, display_name: str) -> str:
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            # Sweep on issue so abandoned sessions cannot accumulate; lookups
            # only evict the token they touch.
            for stale in [t for t, s in self._sessions.items() if s.expires_at <= now]:
                del self._sessions[stale]
            self._sessions[token] = Session(user_id, display_name, now + self._ttl)
        return token

    def get(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None
            if self._clock() >= session.expires_at:
                del self._sessions[token]
                return None
            return session

    def revoke(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
