"""Inspect what's actually in this local MySQL stock_data database."""

import pymysql

HOST = "127.0.0.1"
PORT = 3306
USER = "root"
PASSWORD = "Madhura@2105"
DATABASE = "stock_data"


def main():
    conn = pymysql.connect(host=HOST, port=PORT, user=USER, password=PASSWORD, database=DATABASE)
    try:
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [row[0] for row in cur.fetchall()]
            print(f"Total tables: {len(tables)}\n")
            print("First 40 table names:")
            for t in tables[:40]:
                print(" ", t)
            if len(tables) > 40:
                print(f"  ... and {len(tables) - 40} more")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
