from app.auth.deps import bearer_token
from app.auth.sessions import SessionStore


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def test_issue_and_lookup():
    store = SessionStore(60, Clock())
    token = store.issue("user_1", "Asha")
    session = store.get(token)
    assert (session.user_id, session.display_name) == ("user_1", "Asha")


def test_tokens_are_unguessable_and_unique():
    store = SessionStore(60, Clock())
    tokens = {store.issue("u", "n") for _ in range(200)}
    assert len(tokens) == 200 and all(len(t) >= 40 for t in tokens)


def test_expiry_is_enforced_and_evicts():
    clock = Clock()
    store = SessionStore(60, clock)
    token = store.issue("u", "n")
    clock.now += 59
    assert store.get(token) is not None
    clock.now += 2
    assert store.get(token) is None
    assert len(store) == 0


def test_revoke():
    store = SessionStore(60, Clock())
    token = store.issue("u", "n")
    store.revoke(token)
    assert store.get(token) is None
    store.revoke(token)          # idempotent
    store.revoke(None)


def test_abandoned_sessions_are_swept_on_issue():
    clock = Clock()
    store = SessionStore(60, clock)
    for _ in range(50):
        store.issue("u", "n")
    clock.now += 120
    store.issue("u", "n")
    assert len(store) == 1


def test_unknown_and_empty_tokens():
    store = SessionStore(60, Clock())
    assert store.get(None) is None and store.get("") is None and store.get("nope") is None


def test_bearer_parsing():
    assert bearer_token("Bearer abc") == "abc"
    assert bearer_token("bearer   abc  ") == "abc"
    for bad in (None, "", "abc", "Basic abc", "Bearer", "Bearer   "):
        assert bearer_token(bad) is None
