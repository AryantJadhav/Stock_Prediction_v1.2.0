"""The login handshake, pinned to the vendor's own SDK.

tests/fixtures/handshake_vectors.json was produced by running the vendor's
`generate_session` and `generate_session_without_versionId` (Sharekhan-API/
shareconnectpython, commit a81c80f) on throwaway keys. If these tests pass, our
output is byte-identical to what Sharekhan's reference client sends.
"""
import base64
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.broker.handshake import (NONCE, build_session_token, decrypt_request_token,
                                  extract_request_token)
from app.errors import AppError

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "handshake_vectors.json").read_text())
SECRET = "0123456789abcdef0123456789abcdef"


def seal(plain: str, secret: str = SECRET) -> str:
    """What Sharekhan's redirect carries: url-safe base64 of AES-GCM with the zero nonce."""
    return base64.urlsafe_b64encode(AESGCM(secret.encode()).encrypt(NONCE, plain.encode(), None)).decode()


@pytest.mark.parametrize("case", VECTORS, ids=lambda c: c["plain"])
def test_matches_the_vendor_sdk_byte_for_byte(case):
    assert build_session_token(case["request_token"], case["secret"], versioned=True) == case["versioned"]
    assert build_session_token(case["request_token"], case["secret"], versioned=False) == case["plain_b64"]


@pytest.mark.parametrize("case", VECTORS, ids=lambda c: c["plain"])
def test_halves_come_back_in_the_order_sharekhan_sent_them(case):
    assert decrypt_request_token(case["request_token"], case["secret"]) == tuple(case["plain"].split("|"))


def test_the_two_flows_use_different_alphabets():
    """Not interchangeable: the versioned flow is url-safe and unpadded."""
    token = seal("REQ|CUST")
    versioned = build_session_token(token, SECRET, versioned=True)
    plain = build_session_token(token, SECRET, versioned=False)
    assert "=" not in versioned and not set("+/") & set(versioned)
    assert base64.b64decode(plain) == base64.urlsafe_b64decode(versioned + "=" * (-len(versioned) % 4))


def test_the_swapped_message_is_what_gets_encrypted():
    token = seal("first|second")
    sealed = base64.b64decode(build_session_token(token, SECRET, versioned=False))
    assert AESGCM(SECRET.encode()).decrypt(NONCE, sealed, None) == b"second|first"


# --- pulling the token out of what the user pastes ---------------------------

def test_bare_token_passes_through_and_plus_survives():
    assert extract_request_token("abc+def/ghi=") == "abc+def/ghi="


def test_redirect_url_is_parsed_and_only_percent_escapes_are_decoded():
    url = "http://127.0.0.1/?RequestToken=abc+def%3D%3D&state=12345"
    assert extract_request_token(url) == "abc+def=="          # '+' is NOT turned into a space


@pytest.mark.parametrize("name", ["RequestToken", "requestToken", "request_token", "Request_Token"])
def test_parameter_name_spellings(name):
    assert extract_request_token(f"https://x.example/cb?{name}=TOK123&state=1") == "TOK123"


def test_token_not_in_the_first_position_and_url_without_token():
    assert extract_request_token("https://x/cb?state=1&RequestToken=TOK") == "TOK"
    assert extract_request_token("https://x/cb?state=1") == ""
    assert extract_request_token("   ") == "" and extract_request_token(None) == ""


def test_a_plus_mangled_into_a_space_is_repaired():
    # Find a real token whose standard-base64 form contains a '+'.
    for n in range(200):
        sealed = AESGCM(SECRET.encode()).encrypt(NONCE, f"REQ{n}|CUST{n}".encode(), None)
        token = base64.b64encode(sealed).decode()
        if "+" in token:
            break
    else:  # pragma: no cover
        pytest.fail("no sample token contained '+'")
    mangled = token.replace("+", " ")
    assert " " in mangled and mangled != token
    assert decrypt_request_token(mangled, SECRET) == (f"REQ{n}", f"CUST{n}")


def test_padded_and_unpadded_and_both_alphabets_are_accepted():
    token = seal("REQ|CUST")
    for variant in (token, token.rstrip("="), token.replace("-", "+").replace("_", "/")):
        assert decrypt_request_token(variant, SECRET) == ("REQ", "CUST")


# --- failures must be explained, and must not leak -------------------------------

@pytest.mark.parametrize("secret", ["", "short", "x" * 31, "x" * 33])
def test_secret_key_length_is_checked_with_a_clear_message(secret):
    with pytest.raises(AppError) as error:
        build_session_token(seal("A|B"), secret, versioned=True)
    assert error.value.status == 400 and "exactly 32" in error.value.message


def test_wrong_secret_is_reported_without_echoing_secret_or_token():
    token = seal("A|B")
    with pytest.raises(AppError) as error:
        decrypt_request_token(token, "9" * 32)
    assert error.value.status == 400 and "secret key" in error.value.message
    assert token not in error.value.message and "9" * 32 not in error.value.message


@pytest.mark.parametrize("garbage", ["", "not base64 !!", "AAAA", "A" * 60])
def test_garbage_tokens_fail_cleanly(garbage):
    with pytest.raises(AppError) as error:
        decrypt_request_token(garbage, SECRET)
    assert error.value.status == 400


def test_tampering_is_detected():
    raw = bytearray(base64.urlsafe_b64decode(seal("A|B")))
    raw[0] ^= 1
    with pytest.raises(AppError):
        decrypt_request_token(base64.urlsafe_b64encode(bytes(raw)).decode(), SECRET)


@pytest.mark.parametrize("plain", ["only-one-part", "a|b|c", ""])
def test_a_token_that_is_not_two_parts_is_rejected(plain):
    with pytest.raises(AppError) as error:
        decrypt_request_token(seal(plain), SECRET)
    assert "two-part" in error.value.message or error.value.status == 400
