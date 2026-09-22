"""The server must boot with nothing configured and say what is missing.

The old backend once died at startup on an unreachable database, and every page
then showed ERR_CONNECTION_REFUSED. These tests pin the opposite behaviour.
"""
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import ISSUER, sign_in


def bare_app() -> TestClient:
    # Deliberately unreachable MySQL, no Supabase, no encryption key, no frontend.
    settings = Settings(_env_file=None, clerk_issuer=ISSUER, mysql_host="127.0.0.1", mysql_port=1,
                        supabase_url="", supabase_service_key="", app_encryption_key="",
                        frontend_dir="does-not-exist")
    return TestClient(create_app(settings))


def test_boots_and_reports_what_is_unconfigured():
    with bare_app() as client:
        body = client.get("/api/health").json()
        assert body["status"] == "ok"
        assert body["supabaseConfigured"] is False and body["encryptionConfigured"] is False
        assert client.get("/api/broker/storage-status").json() == {"supabaseConfigured": False,
                                                                  "encryptionConfigured": False}


def test_health_is_cheap_and_unauthenticated():
    with bare_app() as client:
        assert client.get("/api/health").status_code == 200


def test_dependency_probe_needs_a_session(client):
    assert client.get("/api/health/dependencies").status_code == 401


def test_dependency_probe_reports_an_unreachable_database_instead_of_failing(make_client, keys):
    client = make_client()
    client.app.state.db._settings = Settings(_env_file=None, mysql_host="127.0.0.1", mysql_port=1)
    headers = sign_in(client, keys)
    body = client.get("/api/health/dependencies", headers=headers).json()
    assert body["mysql"]["reachable"] is False and "unreachable" in body["mysql"]["error"]
    assert body["supabase"] == {"configured": True}


def test_errors_use_one_shape_including_unknown_routes_and_bad_methods(client):
    missing = client.get("/api/nope")
    assert missing.status_code == 404 and set(missing.json()) == {"message", "status"}
    wrong = client.put("/api/health")
    assert wrong.status_code == 405 and set(wrong.json()) == {"message", "status"}


def test_pages_are_served_uncached_from_the_frontend_folder(tmp_path):
    (tmp_path / "login.html").write_text("<h1>hi</h1>", encoding="utf-8")
    settings = Settings(_env_file=None, clerk_issuer=ISSUER, frontend_dir=str(tmp_path))
    with TestClient(create_app(settings)) as client:
        page = client.get("/login.html")
        assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
        assert "cache-control" not in client.get("/api/health").headers
        assert client.get("/api/health").status_code == 200   # the API still wins over the static mount


def test_settings_read_the_names_the_python_branches_already_use(monkeypatch):
    monkeypatch.setenv("BRANCH_A_MYSQL_HOST", "db.example")
    monkeypatch.setenv("BRANCH_A_MYSQL_PORT", "3307")
    monkeypatch.setenv("BRANCH_A_MYSQL_USER", "quant")
    monkeypatch.setenv("BRANCH_A_MYSQL_PASSWORD", "pw")
    monkeypatch.setenv("MARKET_DB", "market")
    monkeypatch.setenv("SUPABASE_URL", "https://x.supabase.co")
    s = Settings(_env_file=None)
    assert (s.mysql_host, s.mysql_port, s.mysql_user, s.mysql_password, s.mysql_database) == (
        "db.example", 3307, "quant", "pw", "market")
    assert s.supabase_url == "https://x.supabase.co"
    assert (s.host, s.port) == ("127.0.0.1", 8081)


def test_app_routes_get_the_app_shell_but_files_and_api_paths_stay_honest_404s(tmp_path):
    """The UI uses real paths (/login, /holdings, Clerk's /login/factor-one): a reload must reach index.html."""
    (tmp_path / "index.html").write_text("<div id=root>shell</div>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    settings = Settings(_env_file=None, clerk_issuer=ISSUER, frontend_dir=str(tmp_path))
    with TestClient(create_app(settings)) as client:
        for route in ("/", "/login", "/login/factor-one", "/holdings", "/watchlist/anything/deep"):
            page = client.get(route)
            assert page.status_code == 200 and "shell" in page.text and page.headers["cache-control"] == "no-store", route
        assert client.get("/assets/app.js").text == "console.log(1)"
        # A missing FILE must not "succeed" with HTML: a broken script URL would be undiagnosable.
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/favicon.svg").status_code == 404
        # API and socket paths are never the app shell.
        missing = client.get("/api/nope")
        assert missing.status_code == 404 and "shell" not in missing.text
        assert client.get("/ws/other").status_code == 404
        assert client.get("/api/health").json()["status"] == "ok"
