"""Create the least-privilege MySQL account used by Branch A inside WSL2."""

from __future__ import annotations

import argparse
import os
import re

import mysql.connector


def required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} before running this setup.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", default="stock_data")
    parser.add_argument("--admin-user", default="root")
    parser.add_argument("--reader-user", default="branch_a_reader")
    parser.add_argument("--reader-host", default="172.%")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.database):
        raise SystemExit("database may contain only letters, numbers, and underscores")

    connection = mysql.connector.connect(
        host="127.0.0.1",
        port=3306,
        user=args.admin_user,
        password=required_environment("BRANCH_A_MYSQL_ADMIN_PASSWORD"),
    )
    try:
        cursor = connection.cursor()
        reader_password = required_environment("BRANCH_A_MYSQL_READER_PASSWORD")
        cursor.execute("CREATE USER IF NOT EXISTS %s@%s IDENTIFIED BY %s", (args.reader_user, args.reader_host, reader_password))
        cursor.execute("ALTER USER %s@%s IDENTIFIED BY %s", (args.reader_user, args.reader_host, reader_password))
        cursor.execute(f"GRANT SELECT ON `{args.database}`.* TO %s@%s", (args.reader_user, args.reader_host))
        connection.commit()
        print(f"PASS: created read-only {args.reader_user}@{args.reader_host} for {args.database}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
