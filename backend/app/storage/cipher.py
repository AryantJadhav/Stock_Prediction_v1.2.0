"""Encrypts broker secrets before they are stored off-machine.

Threat this addresses: Supabase holds the rows, so anyone who obtains its
contents -- a leaked service key, a backup, a support incident -- would
otherwise read a Sharekhan secret key capable of placing real trades. Encrypting
here means Supabase only ever sees ciphertext, and the key that opens it never
leaves this machine.

What it does NOT address: someone who can read this process's environment can
also decrypt. That is the deliberate trade for unattended startup.

AES-256-GCM, with a fresh random 96-bit IV per encryption prepended to the
output. The wire format is base64(IV || ciphertext || tag), identical to what
the previous Java backend wrote, so credentials already saved in Supabase keep
decrypting -- as long as APP_ENCRYPTION_KEY is unchanged.
"""
from __future__ import annotations

import base64
import binascii
import logging
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..errors import AppError

log = logging.getLogger(__name__)

IV_BYTES = 12
KEY_BYTES = 32

KEY_HINT = 'python -c "import base64,os;print(base64.b64encode(os.urandom(32)).decode())"'


def new_key() -> str:
    return base64.b64encode(os.urandom(KEY_BYTES)).decode()


class CredentialCipher:
    def __init__(self, configured_key: str):
        self._aead = self._parse(configured_key)

    @property
    def configured(self) -> bool:
        return self._aead is not None

    @staticmethod
    def _parse(configured: str) -> AESGCM | None:
        """A bad key disables credential storage; it must not stop the app.

        Raising here would keep the server from starting, which also stops the
        user reaching the UI that would explain the problem.
        """
        if not configured or not configured.strip():
            return None
        try:
            raw = base64.b64decode(configured.strip(), validate=True)
        except (binascii.Error, ValueError):
            log.warning("APP_ENCRYPTION_KEY is not valid base64, so saving broker credentials is "
                        "disabled. Generate one with: %s", KEY_HINT)
            return None
        if len(raw) != KEY_BYTES:
            log.warning("APP_ENCRYPTION_KEY decodes to %d bytes, expected %d, so saving broker "
                        "credentials is disabled. Generate one with: %s", len(raw), KEY_BYTES, KEY_HINT)
            return None
        return AESGCM(raw)

    def _require(self) -> AESGCM:
        if self._aead is None:
            raise AppError(503, "APP_ENCRYPTION_KEY is not set (or is not a valid base64 32-byte key), "
                                f"so broker credentials cannot be stored. Generate one with: {KEY_HINT}")
        return self._aead

    def encrypt(self, plaintext: str | None) -> str | None:
        if plaintext is None:
            return None
        iv = os.urandom(IV_BYTES)  # never derived or reused: IV reuse breaks GCM
        sealed = self._require().encrypt(iv, plaintext.encode("utf-8"), None)
        return base64.b64encode(iv + sealed).decode()

    def decrypt(self, ciphertext: str | None) -> str | None:
        if not ciphertext or not ciphertext.strip():
            return None
        aead = self._require()
        try:
            combined = base64.b64decode(ciphertext, validate=True)
            if len(combined) <= IV_BYTES:
                raise ValueError("ciphertext too short")
            return aead.decrypt(combined[:IV_BYTES], combined[IV_BYTES:], None).decode("utf-8")
        except Exception:
            # Most often a changed key. The stored data is not corrupt, it just
            # cannot be opened any more -- say so plainly.
            raise AppError(500, "Could not decrypt stored credential. If APP_ENCRYPTION_KEY changed, "
                                "previously saved credentials must be re-entered.") from None
