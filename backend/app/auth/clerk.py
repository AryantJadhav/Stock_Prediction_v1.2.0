"""Clerk session-token verification.

Clerk signs session JWTs with RS256 and publishes its keys at the instance's
JWKS endpoint. Signature checking is delegated to PyJWT with the algorithm
pinned to RS256, which closes the alg-substitution attacks ("none", or HS256
keyed with the public key). Everything around it -- key cache, rotation,
issuer, expiry -- is handled here.

Keys are cached by key id. An unknown key id triggers a JWKS refetch (that is
how Clerk key rotation is picked up), but at most once per REFETCH_MIN_INTERVAL:
without that floor, anyone able to send a token with a random `kid` could make
the server hit Clerk on every request.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import jwt
from jwt.algorithms import RSAAlgorithm

from ..errors import AppError

REFETCH_MIN_INTERVAL_S = 30.0
CLOCK_SKEW_S = 5


class ClerkVerifier:
    def __init__(self, issuer: str, http: httpx.AsyncClient):
        # No trailing slash, so equality on the iss claim works.
        self.issuer = issuer.rstrip("/")
        self._http = http
        self._keys: dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self._last_fetch = float("-inf")

    async def verify(self, token: str) -> dict[str, Any]:
        """Verify signature, expiry and issuer; return the claims."""
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError:
            raise AppError(401, "Malformed session token") from None

        if header.get("alg") != "RS256":
            raise AppError(401, "Unexpected token algorithm")

        key = await self._key_for(str(header.get("kid") or ""))
        try:
            return jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                issuer=self.issuer,
                leeway=CLOCK_SKEW_S,
                # Clerk session tokens carry `azp`, not `aud`.
                options={"require": ["exp", "iss"], "verify_aud": False},
            )
        except jwt.ExpiredSignatureError:
            raise AppError(401, "Session token expired") from None
        except jwt.ImmatureSignatureError:
            raise AppError(401, "Session token not yet valid") from None
        except jwt.InvalidIssuerError:
            raise AppError(401, "Token issued by a different Clerk instance") from None
        except jwt.InvalidSignatureError:
            raise AppError(401, "Invalid token signature") from None
        except jwt.PyJWTError:
            raise AppError(401, "Malformed session token") from None

    async def _key_for(self, kid: str) -> Any:
        key = self._keys.get(kid)
        if key is None:
            await self._refetch()
            key = self._keys.get(kid)
        if key is None:
            raise AppError(401, "Unknown signing key; token may be from a different instance")
        return key

    async def _refetch(self) -> None:
        async with self._lock:
            if time.monotonic() - self._last_fetch < REFETCH_MIN_INTERVAL_S:
                return
            try:
                response = await self._http.get(f"{self.issuer}/.well-known/jwks.json", timeout=10)
            except httpx.HTTPError as error:
                raise AppError(502, f"Could not fetch Clerk signing keys: {error}") from error
            if response.status_code != 200:
                raise AppError(502, f"Clerk JWKS endpoint returned {response.status_code}")
            self._last_fetch = time.monotonic()
            for jwk in response.json().get("keys", []):
                if jwk.get("kty") == "RSA" and jwk.get("kid"):
                    self._keys[jwk["kid"]] = RSAAlgorithm.from_jwk(json.dumps(jwk))
