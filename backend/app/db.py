"""MySQL access for the market database.

Lazy and failure-tolerant by design. Nothing here connects at import or at
startup: the first query opens a connection, and a database that is down at boot
and up an hour later needs no restart. All calls are blocking (PyMySQL), so async
code must run them through `asyncio.to_thread` / a threadpool.

Plain SQL rather than an ORM: the price tables are created outside the app, one
per symbol with names built at runtime, so entity mapping buys nothing.
"""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import pymysql
import pymysql.cursors

from .config import Settings

POOL_SIZE = 4          # ingestion is one background thread, not a request-per-user load
CONNECT_TIMEOUT_S = 5  # the old backend sat out Hikari's 30s on an unreachable DB


class DatabaseUnavailable(Exception):
    """The market database cannot be reached or queried right now."""


class TableMissing(DatabaseUnavailable):
    """The database is fine but the table does not exist (e.g. a symbol that has
    never been ingested). Callers treat it as "no data", not as an outage."""


ER_NO_SUCH_TABLE = 1146

# After a connection failure, fail fast for this long instead of letting every
# caller wait out its own connect timeout. On Windows a refused connection takes
# ~2s to report; with the database down, a screen doing 50 BSE lookups would
# otherwise stall for minutes.
BREAKER_S = 5.0


class Database:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._idle: "queue.LifoQueue[pymysql.connections.Connection]" = queue.LifoQueue(POOL_SIZE)
        self._slots = threading.BoundedSemaphore(POOL_SIZE)
        self.last_error: str | None = None
        self.breaker_seconds = BREAKER_S
        self._down_until = 0.0

    def _open(self) -> "pymysql.connections.Connection":
        s = self._settings
        return pymysql.connect(
            host=s.mysql_host,
            port=s.mysql_port,
            user=s.mysql_user,
            password=s.mysql_password,
            database=s.mysql_database,
            charset="utf8mb4",
            connect_timeout=CONNECT_TIMEOUT_S,
            read_timeout=60,
            write_timeout=60,
            autocommit=True,
            cursorclass=pymysql.cursors.DictCursor,
            # Bars are stamped in exchange time; keep the session on IST so
            # NOW()/CURDATE() agree with the data (the old JDBC URL did the same).
            init_command="SET time_zone = '+05:30'",
        )

    @contextmanager
    def connection(self) -> Iterator["pymysql.connections.Connection"]:
        if time.monotonic() < self._down_until:
            raise DatabaseUnavailable(f"Market database unreachable (retrying shortly): {self.last_error}")
        if not self._slots.acquire(timeout=CONNECT_TIMEOUT_S):
            raise DatabaseUnavailable("All database connections are busy.")
        conn = None
        try:
            try:
                conn = self._idle.get_nowait()
                conn.ping(reconnect=True)
            except queue.Empty:
                conn = self._open()
            except pymysql.err.Error:
                conn = _discard(conn) or self._open()
            self.last_error, self._down_until = None, 0.0
            yield conn
        except pymysql.err.OperationalError as error:
            self.last_error = str(error)
            self._down_until = time.monotonic() + self.breaker_seconds
            conn = _discard(conn)
            raise DatabaseUnavailable(f"Market database unreachable: {error}") from error
        except pymysql.err.ProgrammingError as error:
            if error.args and error.args[0] == ER_NO_SUCH_TABLE:
                # The connection is healthy; only the statement named a missing table.
                raise TableMissing(f"Table does not exist: {error}") from error
            conn = _discard(conn)
            raise DatabaseUnavailable(f"Market database error: {error}") from error
        except pymysql.err.Error as error:
            # A bad statement is not an outage, but the connection's state after
            # an error is uncertain, so it is not returned to the pool.
            conn = _discard(conn)
            raise DatabaseUnavailable(f"Market database error: {error}") from error
        finally:
            if conn is not None:
                try:
                    self._idle.put_nowait(conn)
                except queue.Full:
                    _discard(conn)
            self._slots.release()

    def query(self, sql: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn, conn.cursor() as cursor:
            cursor.execute(sql, params or ())
            return list(cursor.fetchall())

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> int:
        with self.connection() as conn, conn.cursor() as cursor:
            return cursor.execute(sql, params or ())

    def ping(self) -> dict[str, Any]:
        """Reachability probe for /api/health/dependencies. Never raises."""
        try:
            self.query("SELECT 1 AS ok")
            return {"reachable": True, "database": self._settings.mysql_database}
        except DatabaseUnavailable as error:
            return {"reachable": False, "database": self._settings.mysql_database, "error": str(error)}

    def close(self) -> None:
        while True:
            try:
                _discard(self._idle.get_nowait())
            except queue.Empty:
                return


def _discard(conn: "pymysql.connections.Connection | None") -> None:
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    return None
