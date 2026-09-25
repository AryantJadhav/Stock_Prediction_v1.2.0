"""Read-only: export share counts from stock_data.fundamentals to a CSV.

    python extract_shares.py    ->  artifacts/relations/shares_outstanding.csv
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pymysql

OUT = Path(__file__).resolve().parent / "artifacts" / "relations" / "shares_outstanding.csv"


def main() -> None:
    conn = pymysql.connect(host=os.environ["BRANCH_A_MYSQL_HOST"],
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ["BRANCH_A_MYSQL_USER"],
                           password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
                           database="stock_data", connect_timeout=10)
    # fundamentals.company_id is the text key used by the price corpus ('reliance'),
    # not the numeric id of the `company` table.
    with conn.cursor() as cur:
        cur.execute("SELECT company_id, fiscal_period_end, available_from, value "
                    "FROM fundamentals WHERE metric = 'Ordinary Shares Number' AND value > 0")
        df = pd.DataFrame(cur.fetchall(), columns=["company_id", "fiscal_period_end",
                                                   "available_from", "shares"])
    conn.close()
    df["shares"] = df["shares"].astype(float)
    print(f"rows {len(df)}, companies {df.company_id.nunique()}, "
          f"available_from {df.available_from.min()} .. {df.available_from.max()}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df[df.company_id.isin(["ongc", "reliance", "tcs"])].sort_values(["company_id", "available_from"]).to_string(index=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
