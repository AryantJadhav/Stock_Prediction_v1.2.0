"""Sharekhan login handshake: redirect request token -> access-token request token.

Sharekhan's login redirects the browser to a URL carrying an encrypted
`RequestToken`. To turn it into an access token the client must

  1. decrypt it with the account's secret key         -> "<a>|<b>"
  2. swap the halves                                  -> "<b>|<a>"
  3. encrypt that again with the same key
  4. POST the result, with the API key, to the access-token endpoint.

The vendor defines the cipher: AES-256-GCM, the 32-character secret key used
directly as the key, a fixed all-zero 16-byte nonce, and the 16-byte tag
appended to the ciphertext. A fixed nonce would be a serious flaw in a scheme we
designed; here it is the vendor's protocol, so it is followed exactly and
confined to this module. Nothing else in the app should reuse it.

The output alphabet differs between the two flows Sharekhan documents:
URL-safe unpadded when a version id is configured, standard base64 when not.
They are not interchangeable -- feeding one to the other endpoint yields an
opaque failure -- so the caller says which it wants.

Verified byte-for-byte against the vendor's own Python SDK (see
tests/test_handshake.py).
"""
from __future__ import annotations

import base64
import re
from urllib.parse import unquote

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..errors import AppError

KEY_CHARS = 32
NONCE = bytes(16)

# The token is base64 and frequently contains '+'. Only %XX escapes may be
# decoded: treating '+' as a space (form decoding) silently corrupts it and
# surfaces later as a meaningless "session generation failed".
_TOKEN_IN_URL = re.compile(r"[?&][Rr]equest_?[Tt]oken=([^&\s]+)")


def extract_request_token(raw: str | None) -> str:
    """The bare token, from either a bare token or the whole redirect URL pasted
    from the address bar. Empty string when a URL carries no token."""
    value = (raw or "").strip()
    if value[:4].lower() == "http":
        found = _TOKEN_IN_URL.search(value)
        if not found:
            return ""
        value = found.group(1)
    # unquote(), not unquote_plus(): a literal '+' must survive.
    return unquote(value)


def _b64_decode(text: str) -> bytes:
    # Spaces cannot occur in base64, so one here is a '+' that a copy/paste or a
    # form decoder turned into a space. Both alphabets are accepted, padded or not.
    cleaned = text.strip().replace(" ", "+").replace("-", "+").replace("_", "/")
    cleaned += "=" * (-len(cleaned) % 4)
    return base64.b64decode(cleaned, validate=True)


def _aead(secret_key: str) -> AESGCM:
    key = (secret_key or "").encode("utf-8")
    if len(key) != KEY_CHARS:
        raise AppError(400, f"The secret key must be exactly {KEY_CHARS} characters "
                            f"(this one is {len(key)}). Copy it again from the Sharekhan developer portal.")
    return AESGCM(key)


def decrypt_request_token(request_token: str, secret_key: str) -> tuple[str, str]:
    """Decrypt the redirect token to its two '|'-separated halves, in the order
    Sharekhan sent them. The message never includes the token or the key."""
    aead = _aead(secret_key)
    try:
        plain = aead.decrypt(NONCE, _b64_decode(extract_request_token(request_token)), None).decode("utf-8")
    except Exception:  # noqa: BLE001 - bad base64, bad tag, bad utf-8: all mean the same thing to the user
        raise AppError(400, "Could not decrypt the request token with this secret key. Log in again and "
                            "paste the redirect straight away (it is single-use), and check that the "
                            "secret key belongs to this API key.") from None
    parts = plain.split("|")
    if len(parts) != 2:
        raise AppError(400, "The request token decrypted, but not to the expected two-part value. "
                            "Log in again and paste a fresh redirect.")
    return parts[0], parts[1]


def build_session_token(request_token: str, secret_key: str, *, versioned: bool) -> str:
    """The value POSTed to the access-token endpoint as `requestToken`.

    versioned=True  -> URL-safe base64, no padding   (a version id is configured)
    versioned=False -> standard base64               (no version id)
    """
    first, second = decrypt_request_token(request_token, secret_key)
    sealed = _aead(secret_key).encrypt(NONCE, f"{second}|{first}".encode("utf-8"), None)
    if versioned:
        return base64.urlsafe_b64encode(sealed).rstrip(b"=").decode("ascii")
    return base64.b64encode(sealed).decode("ascii")
