import base64
import os

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.errors import AppError
from app.storage.cipher import IV_BYTES, CredentialCipher, new_key


def test_round_trip_and_fresh_iv_each_time():
    cipher = CredentialCipher(new_key())
    a, b = cipher.encrypt("s3cret"), cipher.encrypt("s3cret")
    assert a != b, "a fixed IV would make GCM catastrophically weak"
    assert cipher.decrypt(a) == cipher.decrypt(b) == "s3cret"


def test_wire_format_is_base64_iv_then_ciphertext_and_tag():
    """Must match the old Java backend, or already-saved credentials become unreadable."""
    key = os.urandom(32)
    cipher = CredentialCipher(base64.b64encode(key).decode())
    raw = base64.b64decode(cipher.encrypt("hello"))
    iv, sealed = raw[:IV_BYTES], raw[IV_BYTES:]
    assert AESGCM(key).decrypt(iv, sealed, None) == b"hello"
    assert len(sealed) == len(b"hello") + 16  # 128-bit tag appended


def test_decrypts_a_value_produced_by_the_java_layout():
    key = os.urandom(32)
    iv = os.urandom(12)
    java_style = base64.b64encode(iv + AESGCM(key).encrypt(iv, "abc123".encode(), None)).decode()
    assert CredentialCipher(base64.b64encode(key).decode()).decrypt(java_style) == "abc123"


def test_wrong_key_gives_the_actionable_message():
    ciphertext = CredentialCipher(new_key()).encrypt("x")
    with pytest.raises(AppError) as error:
        CredentialCipher(new_key()).decrypt(ciphertext)
    assert error.value.status == 500 and "APP_ENCRYPTION_KEY changed" in error.value.message


def test_tampered_ciphertext_is_rejected():
    cipher = CredentialCipher(new_key())
    raw = bytearray(base64.b64decode(cipher.encrypt("x")))
    raw[-1] ^= 1
    with pytest.raises(AppError):
        cipher.decrypt(base64.b64encode(bytes(raw)).decode())


@pytest.mark.parametrize("bad", ["", "   ", "not base64!!", base64.b64encode(b"short").decode()])
def test_bad_or_missing_key_disables_storage_without_raising(bad):
    cipher = CredentialCipher(bad)
    assert not cipher.configured
    with pytest.raises(AppError) as error:
        cipher.encrypt("x")
    assert error.value.status == 503 and "APP_ENCRYPTION_KEY" in error.value.message


def test_none_and_blank_pass_through():
    cipher = CredentialCipher(new_key())
    assert cipher.encrypt(None) is None
    assert cipher.decrypt(None) is None and cipher.decrypt("  ") is None
