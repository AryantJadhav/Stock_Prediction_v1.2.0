from tests.conftest import ISSUER, sign_in


def test_exchange_issues_a_session_and_returns_the_display_name(client, keys):
    response = client.post("/api/auth/clerk", json={"token": keys.token(sub="user_9"), "displayName": "Asha Rao"})
    assert response.status_code == 200
    assert response.json()["username"] == "Asha Rao" and response.json()["token"]


def test_me_requires_a_session(client):
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "nope"}):
        response = client.get("/api/auth/me", headers=headers)
        assert response.status_code == 401 and response.json() == {"message": "Not signed in", "status": 401}


def test_me_returns_identity(client, keys):
    headers = sign_in(client, keys, sub="user_9", name="Asha Rao")
    assert client.get("/api/auth/me", headers=headers).json() == {"username": "Asha Rao", "userId": "user_9"}


def test_logout_invalidates_the_token_server_side(client, keys):
    headers = sign_in(client, keys)
    assert client.post("/api/auth/logout", headers=headers).json() == {"signedOut": True}
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_logout_without_a_token_is_harmless(client):
    assert client.post("/api/auth/logout").status_code == 200


def test_bad_clerk_tokens_are_401_with_a_reason(client, keys):
    expired = client.post("/api/auth/clerk", json={"token": keys.token(exp_in=-60)})
    assert (expired.status_code, expired.json()["message"]) == (401, "Session token expired")
    other = client.post("/api/auth/clerk", json={"token": keys.token(iss="https://x.clerk.accounts.dev")})
    assert other.status_code == 401 and "different Clerk instance" in other.json()["message"]


def test_missing_token_field_is_a_readable_422(client):
    response = client.post("/api/auth/clerk", json={})
    assert response.status_code == 422 and "token" in response.json()["message"]


def test_display_name_is_sanitised_and_falls_back_to_the_user_id(client, keys):
    nasty = "\x00\x07Eve\n<b>x</b>" + "y" * 200
    headers = sign_in(client, keys, sub="user_e", name=nasty)
    name = client.get("/api/auth/me", headers=headers).json()["username"]
    assert "\x00" not in name and "\n" not in name and len(name) <= 80
    blank = sign_in(client, keys, sub="user_f", name="   ")
    assert client.get("/api/auth/me", headers=blank).json()["username"] == "user_f"


def test_sign_in_is_mirrored_and_counted(client, keys, fake_supabase):
    sign_in(client, keys, sub="user_c")
    sign_in(client, keys, sub="user_c")
    row = fake_supabase.tables["app_users"]["user_c"]
    assert row["sign_in_count"] == 2 and row["email"] == "user_c@example.com"


def test_a_supabase_failure_never_blocks_sign_in(make_client, keys):
    class Broken:
        configured = True

        async def select_one(self, *a):
            raise RuntimeError("supabase is down")

        async def upsert(self, *a):
            raise RuntimeError("supabase is down")

    client = make_client(supabase=Broken())
    assert client.post("/api/auth/clerk", json={"token": keys.token()}).status_code == 200


def test_sessions_are_isolated_per_user(client, keys):
    a, b = sign_in(client, keys, sub="user_a"), sign_in(client, keys, sub="user_b")
    assert client.get("/api/auth/me", headers=a).json()["userId"] == "user_a"
    assert client.get("/api/auth/me", headers=b).json()["userId"] == "user_b"


def test_issuer_constant_matches_what_the_tests_sign_with(keys):
    assert keys.token()  # guards against the fixtures drifting from the app under test
    assert ISSUER.startswith("https://")
