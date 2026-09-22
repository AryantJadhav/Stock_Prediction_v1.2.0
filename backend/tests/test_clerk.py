import time

import httpx
import jwt
import pytest

from app.auth.clerk import ClerkVerifier
from app.errors import AppError
from tests.conftest import ISSUER, ClerkKeys, b64url


def verifier(keys: ClerkKeys, issuer: str = ISSUER) -> ClerkVerifier:
    return ClerkVerifier(issuer, httpx.AsyncClient(transport=keys.transport()))


async def rejected(v: ClerkVerifier, token: str) -> AppError:
    with pytest.raises(AppError) as error:
        await v.verify(token)
    return error.value


async def test_valid_token_returns_claims(keys):
    claims = await verifier(keys).verify(keys.token(sub="user_1"))
    assert claims["sub"] == "user_1"


async def test_trailing_slash_on_issuer_is_ignored(keys):
    assert (await verifier(keys, ISSUER + "/").verify(keys.token()))["iss"] == ISSUER


async def test_expired_token(keys):
    error = await rejected(verifier(keys), keys.token(exp_in=-60))
    assert (error.status, error.message) == (401, "Session token expired")


async def test_small_clock_skew_is_tolerated(keys):
    await verifier(keys).verify(keys.token(exp_in=-2))


async def test_not_yet_valid(keys):
    error = await rejected(verifier(keys), keys.token(nbf_in=3600))
    assert error.message == "Session token not yet valid"


async def test_wrong_issuer(keys):
    error = await rejected(verifier(keys), keys.token(iss="https://someone-else.clerk.accounts.dev"))
    assert error.message == "Token issued by a different Clerk instance"


async def test_signature_from_a_different_key(keys):
    forged = ClerkKeys(kid=keys.kid).token()  # same kid, different private key
    error = await rejected(verifier(keys), forged)
    assert error.message == "Invalid token signature"


async def test_alg_none_is_refused(keys):
    header = b64url(b'{"alg":"none","typ":"JWT","kid":"%s"}' % keys.kid.encode())
    payload = b64url(b'{"sub":"user_abc","iss":"%s","exp":%d}' % (ISSUER.encode(), int(time.time()) + 60))
    error = await rejected(verifier(keys), f"{header}.{payload}.")
    assert error.message == "Unexpected token algorithm"


async def test_hs256_keyed_with_the_public_key_is_refused(keys):
    # The classic confusion attack signs with HS256 using a value the server also
    # knows (the public key). PyJWT will not sign with a PEM secret, so a plain
    # shared secret stands in: what matters is that the alg is refused outright.
    token = jwt.encode({"sub": "x", "iss": ISSUER, "exp": int(time.time()) + 60},
                       "shared-secret-value-0123456789abcdef", algorithm="HS256",
                       headers={"kid": keys.kid})
    assert (await rejected(verifier(keys), token)).message == "Unexpected token algorithm"


@pytest.mark.parametrize("garbage", ["", "abc", "a.b.c", "....", "x" * 500])
async def test_malformed_tokens(keys, garbage):
    assert (await rejected(verifier(keys), garbage)).message == "Malformed session token"


async def test_token_without_exp_is_rejected(keys):
    token = jwt.encode({"sub": "x", "iss": ISSUER}, keys.private, algorithm="RS256", headers={"kid": keys.kid})
    assert (await rejected(verifier(keys), token)).status == 401


async def test_keys_are_cached_across_verifications(keys):
    v = verifier(keys)
    for _ in range(3):
        await v.verify(keys.token())
    assert keys.jwks_fetches == 1


async def test_unknown_kid_is_rejected_and_refetch_is_rate_limited(keys):
    v = verifier(keys)
    await v.verify(keys.token())                       # warms the cache: 1 fetch
    for _ in range(5):
        error = await rejected(v, keys.token(kid="attacker_kid"))
        assert error.message.startswith("Unknown signing key")
    # Five bogus kids must not have caused five requests to Clerk.
    assert keys.jwks_fetches == 1


async def test_key_rotation_is_picked_up_after_the_floor(keys, monkeypatch):
    v = verifier(keys)
    await v.verify(keys.token())
    rotated = ClerkKeys(kid="ins_rotated")
    keys.jwks = {"keys": keys.jwks["keys"] + rotated.jwks["keys"]}
    v._last_fetch = time.monotonic() - 3600            # pretend the floor has passed
    assert (await v.verify(rotated.token()))["sub"] == "user_abc"


async def test_jwks_outage_is_a_502_not_a_401():
    def boom(request):
        raise httpx.ConnectError("no route")
    v = ClerkVerifier(ISSUER, httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    keys = ClerkKeys()
    error = await rejected(v, keys.token())
    assert error.status == 502 and "Could not fetch Clerk signing keys" in error.message
