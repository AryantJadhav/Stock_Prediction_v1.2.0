"""Record Branch D's curated macro links in stock_data's index tables.

Adds CRUDE OIL / GOLD / USDINR LINKED as three rows in `index_master` and links
each curated company to them in `company_index`, the same way a company is
linked to NIFTY OIL & GAS. Additive only: no existing row is changed.

    python link_macro_to_index_tables.py            # dry run: backup + print the plan
    python link_macro_to_index_tables.py --apply    # insert, in one transaction
    python link_macro_to_index_tables.py --undo     # delete exactly what --apply added

Reasons for every link live in branch_d/data/macro_links.py (company_index has
no reason column).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
from pathlib import Path

import pymysql

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.data.macro_links import CRUDE, GOLD, HARD_LINKS, USDINR  # noqa: E402

DATABASE = "stock_data"
RECORDED_ON = "2026-09-23"
NEW_INDICES = {
    CRUDE: (122, "CRUDE OIL LINKED",
            "Companies whose business is tied to crude oil prices (Branch D curated links)"),
    GOLD: (123, "GOLD LINKED",
           "Companies whose business is tied to gold prices (Branch D curated links)"),
    USDINR: (124, "USDINR LINKED",
             "Companies whose earnings are tied to the USD/INR rate (Branch D curated links)"),
}


def connect():
    return pymysql.connect(host=os.environ["BRANCH_A_MYSQL_HOST"],
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ["BRANCH_A_MYSQL_USER"],
                           password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
                           database=DATABASE, connect_timeout=10, autocommit=False)


def backup(cur, out_dir: Path) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    for table in ("index_master", "company_index"):
        cur.execute(f"SELECT * FROM `{table}`")
        cols = [d[0] for d in cur.description]
        path = out_dir / f"backup_{DATABASE}_{table}_{stamp}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(cur.fetchall())
        print(f"backup: {path}")


def plan(cur) -> tuple[list[tuple], list[tuple], list[str]]:
    cur.execute("SELECT symbol, company_id, industry FROM company")
    rows = cur.fetchall()
    by_symbol = {s: cid for s, cid, _ in rows}
    by_industry: dict[str, list[int]] = {}
    for _, cid, ind in rows:
        by_industry.setdefault(ind, []).append(cid)

    masters, links, missing = [], [], []
    for macro, (index_id, name, desc) in NEW_INDICES.items():
        masters.append((index_id, name, "NSE", "Commodity", desc, None, 1))
        ids: set[int] = set()
        for target, _reason in HARD_LINKS[macro]:
            if target.startswith("industry:"):
                members = by_industry.get(target.split(":", 1)[1], [])
                if not members:
                    missing.append(f"{name}: {target}")
                ids.update(members)
            elif target in by_symbol:
                ids.add(by_symbol[target])
            else:
                missing.append(f"{name}: {target}")
        links += [(cid, index_id, RECORDED_ON, None, 1) for cid in sorted(ids)]
    return masters, links, missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--undo", action="store_true")
    args = ap.parse_args()
    ids = tuple(v[0] for v in NEW_INDICES.values())

    conn = connect()
    try:
        with conn.cursor() as cur:
            backup(cur, ROOT / "artifacts" / "relations")
            if args.undo:
                cur.execute("DELETE FROM company_index WHERE index_id IN %s", (ids,))
                n_links = cur.rowcount
                cur.execute("DELETE FROM index_master WHERE index_id IN %s", (ids,))
                conn.commit()
                print(f"undone: removed {cur.rowcount} index_master rows and {n_links} company_index rows")
                return

            cur.execute("SELECT index_id, index_name FROM index_master WHERE index_id IN %s "
                        "OR index_name IN %s", (ids, tuple(v[1] for v in NEW_INDICES.values())))
            clash = cur.fetchall()
            if clash:
                print(f"already present, nothing done: {clash}")
                return
            masters, links, missing = plan(cur)
            print(f"plan: {len(masters)} index_master rows, {len(links)} company_index rows")
            for m in masters:
                print(f"  index_master {m[0]} {m[1]!r} [{m[3]}] -> {sum(1 for l in links if l[1] == m[0])} companies")
            if missing:
                print("  not found in company table:", missing)
            if not args.apply:
                print("dry run only; rerun with --apply to insert")
                return
            cur.executemany("INSERT INTO index_master (index_id, index_name, exchange, category, description, "
                            "launched_on, is_active) VALUES (%s, %s, %s, %s, %s, %s, %s)", masters)
            cur.executemany("INSERT INTO company_index (company_id, index_id, from_date, to_date, is_active) "
                            "VALUES (%s, %s, %s, %s, %s)", links)
            cur.execute("SELECT index_id, COUNT(*) FROM company_index WHERE index_id IN %s GROUP BY index_id", (ids,))
            got = dict(cur.fetchall())
            expected = {m[0]: sum(1 for l in links if l[1] == m[0]) for m in masters}
            if got != expected:
                raise RuntimeError(f"verification failed: {got} != {expected}")
        conn.commit()
        print(f"applied and verified: {expected}")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
