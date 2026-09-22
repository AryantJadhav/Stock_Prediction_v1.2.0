"""Database layer behaviour without a database: connect failures, the circuit breaker,
missing tables, and pool hygiene. PyMySQL's connect is replaced with a fake."""
import time

import pymysql
import pytest

import app.db as db_module
from app.config import Settings
from app.db import Database, DatabaseUnavailable, TableMissing


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.conn.executed.append((sql, params))
        if self.conn.raise_on_execute:
            raise self.conn.raise_on_execute
        return 1

    def fetchall(self):
        return self.conn.rows


class FakeConn:
    def __init__(self):
        self.executed, self.rows, self.raise_on_execute = [], [{"ok": 1}], None
        self.closed = False
        self.ping_fails = False

    def cursor(self):
        return FakeCursor(self)

    def ping(self, reconnect=True):
        if self.ping_fails:
            raise pymysql.err.OperationalError(2006, "gone away")

    def close(self):
        self.closed = True


@pytest.fixture
def database(monkeypatch):
    connects: list[FakeConn] = []
    state = {"fail": False, "attempts": 0}

    def fake_connect(**kwargs):
        state["attempts"] += 1
        if state["fail"]:
            raise pymysql.err.OperationalError(2003, "Can't connect to MySQL server")
        conn = FakeConn()
        connects.append(conn)
        return conn

    monkeypatch.setattr(db_module.pymysql, "connect", fake_connect)
    db = Database(Settings(_env_file=None))
    db.state, db.connects = state, connects
    return db


def test_a_query_returns_rows_and_the_connection_is_reused(database):
    assert database.query("SELECT 1") == [{"ok": 1}]
    database.query("SELECT 2")
    assert len(database.connects) == 1, "the pool must reuse the connection"


def test_nothing_connects_until_the_first_query(database):
    assert database.state["attempts"] == 0


def test_an_unreachable_database_is_reported_with_the_reason(database):
    database.state["fail"] = True
    with pytest.raises(DatabaseUnavailable) as error:
        database.query("SELECT 1")
    assert "unreachable" in str(error.value) and "Can't connect" in str(error.value)
    assert database.ping() == {"reachable": False, "database": "Stock_market_new_data", "error": database.last_error and
                               "Market database unreachable (retrying shortly): " + database.last_error}


def test_after_a_failure_callers_fail_fast_instead_of_each_waiting_out_a_connect_timeout(database):
    database.state["fail"] = True
    with pytest.raises(DatabaseUnavailable):
        database.query("SELECT 1")
    assert database.state["attempts"] == 1
    started = time.monotonic()
    for _ in range(50):
        with pytest.raises(DatabaseUnavailable) as error:
            database.query("SELECT 1")
        assert "retrying shortly" in str(error.value)
    assert database.state["attempts"] == 1, "no further connection attempts while the breaker is open"
    assert time.monotonic() - started < 0.5


def test_the_breaker_closes_and_a_recovered_database_is_used_again(database):
    database.breaker_seconds = 0.05
    database.state["fail"] = True
    with pytest.raises(DatabaseUnavailable):
        database.query("SELECT 1")
    database.state["fail"] = False
    time.sleep(0.08)
    assert database.query("SELECT 1") == [{"ok": 1}] and database.last_error is None
    assert database.ping()["reachable"] is True


def test_a_missing_table_is_not_an_outage_and_does_not_trip_the_breaker(database):
    database.query("SELECT 1")
    database.connects[0].raise_on_execute = pymysql.err.ProgrammingError(1146, "Table 'x.newlisting' doesn't exist")
    with pytest.raises(TableMissing):
        database.query("SELECT * FROM newlisting")
    database.connects[0].raise_on_execute = None
    assert database.query("SELECT 1") == [{"ok": 1}]
    assert database.state["attempts"] == 1, "the healthy connection was kept, and no breaker opened"
    assert isinstance(TableMissing("x"), DatabaseUnavailable), "existing handlers still catch it"


def test_a_bad_statement_is_an_error_but_not_an_outage(database):
    database.query("SELECT 1")
    database.connects[0].raise_on_execute = pymysql.err.ProgrammingError(1064, "You have an error in your SQL syntax")
    with pytest.raises(DatabaseUnavailable) as error:
        database.query("SELEC 1")
    assert not isinstance(error.value, TableMissing) and "syntax" in str(error.value)
    assert database.connects[0].closed, "a connection that raised is not returned to the pool"
    assert database.query("SELECT 1") == [{"ok": 1}] and database.state["attempts"] == 2      # a fresh one, no breaker


def test_a_stale_pooled_connection_is_replaced_transparently(database):
    database.query("SELECT 1")
    database.connects[0].ping_fails = True                    # the server closed it while idle
    assert database.query("SELECT 1") == [{"ok": 1}]
    assert len(database.connects) == 2


def test_a_dropped_connection_mid_query_reports_and_trips_the_breaker(database):
    database.query("SELECT 1")
    database.connects[0].raise_on_execute = pymysql.err.OperationalError(2013, "Lost connection")
    with pytest.raises(DatabaseUnavailable) as error:
        database.query("SELECT 1")
    assert "Lost connection" in str(error.value)
    with pytest.raises(DatabaseUnavailable) as fast:
        database.query("SELECT 1")
    assert "retrying shortly" in str(fast.value)


def test_close_releases_pooled_connections(database):
    database.query("SELECT 1")
    database.close()
    assert database.connects[0].closed


def test_parameters_are_passed_separately_from_the_sql(database):
    database.query("SELECT * FROM t WHERE a = %s", ("x'; DROP TABLE t; --",))
    sql, params = database.connects[0].executed[0]
    assert sql == "SELECT * FROM t WHERE a = %s" and params == ("x'; DROP TABLE t; --",)
