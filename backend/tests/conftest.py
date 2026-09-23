from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

from app.auth.clerk import ClerkVerifier
from app.broker.client import SharekhanClient
from app.broker.instruments import InstrumentMaster
from app.config import Settings
from app.main import create_app
from app.storage.cipher import CredentialCipher, new_key
from app.storage.credentials import CredentialStore
from app.storage.users import UserDirectory

ISSUER = "https://test-instance.clerk.accounts.dev"
KID = "ins_test_key_1"


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class ClerkKeys:
    """A throwaway RSA key and a matching JWKS document, standing in for Clerk."""

    def __init__(self, kid: str = KID):
        self.kid = kid
        self.private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = json.loads(RSAAlgorithm.to_jwk(self.private.public_key()))
        jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
        self.jwks = {"keys": [jwk]}
        self.jwks_fetches = 0

    def token(self, *, sub: str = "user_abc", iss: str = ISSUER, exp_in: int = 60,
              nbf_in: int | None = None, kid: str | None = None, extra: dict | None = None) -> str:
        now = int(time.time())
        claims: dict[str, Any] = {"sub": sub, "iss": iss, "iat": now, "exp": now + exp_in, **(extra or {})}
        if nbf_in is not None:
            claims["nbf"] = now + nbf_in
        return jwt.encode(claims, self.private, algorithm="RS256", headers={"kid": kid or self.kid})

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/.well-known/jwks.json", request.url
            self.jwks_fetches += 1
            return httpx.Response(200, json=self.jwks)
        return httpx.MockTransport(handler)


class FakeSupabase:
    """In-memory stand-in with the same surface and merge-on-upsert semantics."""

    def __init__(self, configured: bool = True):
        self._configured = configured
        self.tables: dict[str, dict[str, dict[str, Any]]] = {}

    @property
    def configured(self) -> bool:
        return self._configured

    async def upsert(self, table: str, row: dict[str, Any]) -> None:
        assert self._configured
        self.tables.setdefault(table, {}).setdefault(row["clerk_user_id"], {}).update(row)

    async def select_one(self, table: str, column: str, value: str):
        assert column == "clerk_user_id"
        row = self.tables.get(table, {}).get(value)
        return dict(row) if row else None

    async def delete_one(self, table: str, column: str, value: str) -> None:
        self.tables.get(table, {}).pop(value, None)


@pytest.fixture
def keys() -> ClerkKeys:
    return ClerkKeys()


@pytest.fixture
def enc_key() -> str:
    return new_key()


@pytest.fixture
def fake_supabase() -> FakeSupabase:
    return FakeSupabase()


@pytest.fixture
def make_client(keys, enc_key, fake_supabase, monkeypatch):
    """Builds a running app whose Clerk/Supabase/cipher are swapped for test doubles."""
    clients: list[TestClient] = []
    # The clock's holiday loader would try MySQL at startup; on Windows a refused
    # connection takes ~2s to fail, which would add that to every test's teardown.
    import app.main as main_module
    from app.market.clock import MarketClock
    monkeypatch.setattr(main_module, "MarketClock", lambda now, db=None: MarketClock(now, None))

    # The live-bar recorder reloads its saved symbol list from MySQL on start. Against the dead port
    # that is a blocked worker thread per attempt (same cost as the holiday loader above).
    from app.ingest.livebars import LiveBarRecorder

    async def no_saved_symbols(self):
        self._loaded = True
    monkeypatch.setattr(LiveBarRecorder, "_load_saved", no_saved_symbols)

    # A chart subscription also asks the recorder to add the symbol (so its bars survive a
    # restart), which is the same dead-port cost as above. No test here exercises that recording
    # behaviour itself -- it has its own suite in test_livebars_reconcile.py and test_hub.py against
    # fakes -- so it is a no-op here rather than paying ~2s per subscribe.
    async def no_add_symbol(self, symbol):
        return None
    monkeypatch.setattr(LiveBarRecorder, "add_symbol", no_add_symbol)

    def build(*, supabase: FakeSupabase | None = None, encryption_key: str | None = None,
              sharekhan=None) -> TestClient:
        # MySQL points at a dead port: no test may touch the real market database
        # (the clock's holiday loader would otherwise CREATE a table in it).
        settings = Settings(_env_file=None, clerk_issuer=ISSUER, frontend_dir="does-not-exist",
                            mysql_host="127.0.0.1", mysql_port=1)
        client = TestClient(create_app(settings))
        client.__enter__()
        clients.append(client)
        state = client.app.state
        state.clerk = ClerkVerifier(ISSUER, httpx.AsyncClient(transport=keys.transport()))
        state.cipher = CredentialCipher(enc_key if encryption_key is None else encryption_key)
        state.supabase = supabase or fake_supabase
        state.credentials = CredentialStore(state.supabase, state.cipher)
        state.users = UserDirectory(state.supabase)

        # No test may reach the real Sharekhan. Anything not explicitly handled
        # fails loudly instead of quietly going out over the network.
        def unexpected(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"unexpected Sharekhan request: {request.method} {request.url}")

        state.sharekhan = SharekhanClient(httpx.AsyncClient(transport=httpx.MockTransport(sharekhan or unexpected)))
        state.instruments = InstrumentMaster(state.sharekhan)
        # Same for the live stream: point both lanes at a dead local port, so a test
        # that makes a session usable and watches something cannot open a real socket.
        for lane in state.feed.lanes.values():
            lane._url = "ws://127.0.0.1:1"
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


def sign_in(client: TestClient, keys: ClerkKeys, sub: str = "user_abc", name: str = "Asha Rao") -> dict[str, str]:
    response = client.post("/api/auth/clerk", json={"token": keys.token(sub=sub), "displayName": name,
                                                    "email": f"{sub}@example.com"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}
