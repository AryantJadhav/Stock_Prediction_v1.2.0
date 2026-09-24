"""Read-only: export stock_data's index memberships (company_index + index_master).

    python extract_sector_indices.py   ->  artifacts/relations/index_membership.csv

Exports every original membership (index_id < 122). Which indices count as
sectoral -- and which are size lists that must not be used historically -- is
decided in branch_d/data/relations.py, not here.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pymysql

OUT = Path(__file__).resolve().parent / "artifacts" / "relations" / "index_membership.csv"


def main() -> None:
    conn = pymysql.connect(host=os.environ["BRANCH_A_MYSQL_HOST"],
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ["BRANCH_A_MYSQL_USER"],
                           password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
                           database="stock_data", connect_timeout=10)
    with conn.cursor() as cur:
        cur.execute("SELECT c.symbol, m.index_id, m.index_name, ci.from_date, ci.to_date "
                    "FROM company_index ci JOIN company c ON c.company_id = ci.company_id "
                    "JOIN index_master m ON m.index_id = ci.index_id WHERE m.index_id < 122")
        df = pd.DataFrame(cur.fetchall(), columns=["symbol", "index_id", "index_name", "from_date", "to_date"])
    conn.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} memberships, {df.index_name.nunique()} indices, {df.symbol.nunique()} companies -> {OUT}")


if __name__ == "__main__":
    main()
