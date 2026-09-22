import base64

import pytest

from tests.conftest import FakeSupabase, sign_in

CREDS = "/api/broker/credentials"


def test_every_credential_endpoint_needs_a_session(client):
    calls = [("get", CREDS), ("post", CREDS), ("delete", CREDS), ("post", "/api/broker/access-token"),
             ("post", "/api/broker/customer-id"), ("post", "/api/broker/secondary")]
    for method, url in calls:
        response = getattr(client, method)(url, **({} if method in ("get", "delete") else {"json": {}}))
        assert response.status_code == 401, (method, url)


def test_storage_status_needs_no_session_and_reports_both_flags(client):
    assert client.get("/api/broker/storage-status").json() == {"supabaseConfigured": True,
                                                              "encryptionConfigured": True}


def test_empty_summary_for_a_new_user(client, keys):
    headers = sign_in(client, keys)
    assert client.get(CREDS, headers=headers).json() == {
        "stored": False, "apiKey": None, "customerId": None,
        "hasSecret": False, "hasAccessToken": False, "tokenIssuedAt": None}


def test_save_encrypts_the_secret_and_never_returns_it(client, keys, fake_supabase):
    headers = sign_in(client, keys, sub="user_a")
    body = client.post(CREDS, headers=headers,
                       json={"apiKey": "KEY123", "secretKey": "TOP-SECRET", "customerId": "555"}).json()
    assert body["stored"] and body["apiKey"] == "KEY123" and body["customerId"] == "555"
    assert body["hasSecret"] is True and "TOP-SECRET" not in str(body)

    stored = fake_supabase.tables["user_broker_credentials"]["user_a"]
    assert stored["sharekhan_secret"] != "TOP-SECRET"
    assert len(base64.b64decode(stored["sharekhan_secret"])) > 12   # IV + ciphertext + tag


def test_the_old_secret_readback_endpoint_is_gone(client, keys):
    headers = sign_in(client, keys)
    client.post(CREDS, headers=headers, json={"apiKey": "K", "secretKey": "S"})
    assert client.get("/api/broker/secret", headers=headers).status_code == 404


def test_blank_secret_keeps_the_stored_one(client, keys, fake_supabase):
    headers = sign_in(client, keys, sub="user_a")
    client.post(CREDS, headers=headers, json={"apiKey": "K1", "secretKey": "S1"})
    before = fake_supabase.tables["user_broker_credentials"]["user_a"]["sharekhan_secret"]
    for blank in (None, "", "   "):
        payload = {"apiKey": "K2"} if blank is None else {"apiKey": "K2", "secretKey": blank}
        assert client.post(CREDS, headers=headers, json=payload).json()["hasSecret"] is True
    row = fake_supabase.tables["user_broker_credentials"]["user_a"]
    assert row["sharekhan_api_key"] == "K2" and row["sharekhan_secret"] == before


def test_api_key_is_required(client, keys):
    headers = sign_in(client, keys)
    for payload in ({}, {"apiKey": ""}, {"apiKey": "   "}):
        response = client.post(CREDS, headers=headers, json=payload)
        assert response.status_code in (400, 422)


def test_users_cannot_see_each_others_rows(client, keys):
    a, b = sign_in(client, keys, sub="user_a"), sign_in(client, keys, sub="user_b")
    client.post(CREDS, headers=a, json={"apiKey": "A-KEY", "secretKey": "A-SECRET"})
    seen_by_b = client.get(CREDS, headers=b).json()
    assert seen_by_b["stored"] is False and "A-KEY" not in str(seen_by_b)
    # The row key is not something a request can name: extra fields are ignored.
    client.post(CREDS, headers=b, json={"apiKey": "B-KEY", "clerk_user_id": "user_a", "clerkUserId": "user_a"})
    assert client.get(CREDS, headers=a).json()["apiKey"] == "A-KEY"


def test_customer_id_can_be_saved_before_any_api_keys(client, keys):
    headers = sign_in(client, keys)
    body = client.post("/api/broker/customer-id", headers=headers, json={"customerId": " 12345 "}).json()
    assert body["customerId"] == "12345" and body["apiKey"] is None
    assert client.post("/api/broker/customer-id", headers=headers, json={"customerId": " "}).status_code == 400


def test_access_token_is_encrypted_and_reported_by_flag_only(client, keys, fake_supabase):
    headers = sign_in(client, keys, sub="user_a")
    body = client.post("/api/broker/access-token", headers=headers, json={"accessToken": "TOKEN-XYZ"}).json()
    assert body["hasAccessToken"] is True and body["tokenIssuedAt"] and "TOKEN-XYZ" not in str(body)
    assert fake_supabase.tables["user_broker_credentials"]["user_a"]["access_token"] != "TOKEN-XYZ"


def test_secondary_credentials_use_their_own_columns(client, keys, fake_supabase):
    headers = sign_in(client, keys, sub="user_a")
    client.post(CREDS, headers=headers, json={"apiKey": "PRIMARY", "secretKey": "P-SECRET"})
    client.post("/api/broker/secondary", headers=headers, json={"apiKey": "SECOND", "secretKey": "S-SECRET"})
    row = fake_supabase.tables["user_broker_credentials"]["user_a"]
    assert row["sharekhan_api_key"] == "PRIMARY" and row["sharekhan_api_key_2"] == "SECOND"
    assert row["sharekhan_secret"] != row["sharekhan_secret_2"]


def test_delete_removes_the_row(client, keys):
    headers = sign_in(client, keys)
    client.post(CREDS, headers=headers, json={"apiKey": "K"})
    assert client.delete(CREDS, headers=headers).json() == {"deleted": True}
    assert client.get(CREDS, headers=headers).json()["stored"] is False


async def test_store_round_trips_decrypted_values_for_in_process_use(client, keys):
    headers = sign_in(client, keys, sub="user_a")
    client.post(CREDS, headers=headers, json={"apiKey": "K", "secretKey": "S", "customerId": "9"})
    client.post("/api/broker/access-token", headers=headers, json={"accessToken": "T"})
    loaded = await client.app.state.credentials.load("user_a")
    assert (loaded.api_key, loaded.secret_key, loaded.access_token, loaded.customer_id) == ("K", "S", "T", "9")
    assert await client.app.state.credentials.load("nobody") is None


# --- failure modes must say what to fix, not "saved" -------------------------

def test_no_supabase_gives_an_actionable_503_and_saves_nothing(make_client, keys):
    client = make_client(supabase=FakeSupabase(configured=False))
    headers = sign_in(client, keys)
    response = client.post(CREDS, headers=headers, json={"apiKey": "K", "secretKey": "S"})
    assert response.status_code == 503 and "SUPABASE_URL" in response.json()["message"]


@pytest.mark.parametrize("bad_key", ["", "not-base64!!", base64.b64encode(b"tooshort").decode()])
def test_no_encryption_key_refuses_to_store_a_secret_instead_of_silently_dropping_it(
        make_client, keys, fake_supabase, bad_key):
    client = make_client(encryption_key=bad_key)
    headers = sign_in(client, keys, sub="user_a")
    response = client.post(CREDS, headers=headers, json={"apiKey": "K", "secretKey": "S"})
    assert response.status_code == 503 and "APP_ENCRYPTION_KEY" in response.json()["message"]
    assert "user_a" not in fake_supabase.tables.get("user_broker_credentials", {})


def test_a_changed_encryption_key_reports_re_entry_is_needed(make_client, keys, fake_supabase):
    first = make_client()
    headers = sign_in(first, keys, sub="user_a")
    first.post(CREDS, headers=headers, json={"apiKey": "K", "secretKey": "S"})
    # A second app instance with a different key reads the same Supabase rows.
    from app.storage.cipher import CredentialCipher, new_key
    from app.storage.credentials import CredentialStore
    other = CredentialStore(fake_supabase, CredentialCipher(new_key()))
    import asyncio
    with pytest.raises(Exception) as error:
        asyncio.run(other.load("user_a"))
    assert "APP_ENCRYPTION_KEY changed" in str(error.value.message)
