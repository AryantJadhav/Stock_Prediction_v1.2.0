"""Record the knowledge-based commodity / currency links in stock_data's index tables.

    python link_knowledge_to_index_tables.py            # dry run: backup + plan
    python link_knowledge_to_index_tables.py --apply    # insert, one transaction
    python link_knowledge_to_index_tables.py --undo     # delete exactly ids 125-138 and their links

Same pattern as link_macro_to_index_tables.py (ids 122-124). Direction and reason for
every link are in branch_d/data/knowledge_links.py; company_index has no column for them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.data.knowledge_links import KNOWLEDGE_LINKS  # noqa: E402
from link_macro_to_index_tables import RECORDED_ON, backup, connect  # noqa: E402

DESCRIPTION = "Knowledge-based links, not measured (Branch D). Direction + reason: branch_d/data/knowledge_links.py"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--undo", action="store_true")
    args = ap.parse_args()
    ids = tuple(v[0] for v in KNOWLEDGE_LINKS.values())
    names = tuple(v[1] for v in KNOWLEDGE_LINKS.values())

    conn = connect()
    try:
        with conn.cursor() as cur:
            backup(cur, ROOT / "artifacts" / "relations")
            if args.undo:
                cur.execute("DELETE FROM company_index WHERE index_id IN %s", (ids,))
                n = cur.rowcount
                cur.execute("DELETE FROM index_master WHERE index_id IN %s", (ids,))
                conn.commit()
                print(f"undone: removed {cur.rowcount} index_master rows and {n} company_index rows")
                return
            cur.execute("SELECT index_id, index_name FROM index_master WHERE index_id IN %s OR index_name IN %s",
                        (ids, names))
            clash = cur.fetchall()
            if clash:
                print(f"already present, nothing done: {clash}")
                return
            cur.execute("SELECT symbol, company_id FROM company")
            by_symbol = dict(cur.fetchall())
            masters, links, missing = [], [], []
            for _driver, (index_id, name, targets) in KNOWLEDGE_LINKS.items():
                masters.append((index_id, name, "NSE", "Commodity", DESCRIPTION, None, 1))
                found = sorted({by_symbol[s] for s, _, _ in targets if s in by_symbol})
                missing += [f"{name}: {s}" for s, _, _ in targets if s not in by_symbol]
                links += [(cid, index_id, RECORDED_ON, None, 1) for cid in found]
                print(f"  {index_id} {name:<28} -> {len(found)} companies")
            print(f"plan: {len(masters)} index_master rows, {len(links)} company_index rows")
            if missing:
                print("  not in company table (skipped):", missing)
            if not args.apply:
                print("dry run only; rerun with --apply to insert")
                return
            cur.executemany("INSERT INTO index_master (index_id, index_name, exchange, category, description, "
                            "launched_on, is_active) VALUES (%s, %s, %s, %s, %s, %s, %s)", masters)
            cur.executemany("INSERT INTO company_index (company_id, index_id, from_date, to_date, is_active) "
                            "VALUES (%s, %s, %s, %s, %s)", links)
            cur.execute("SELECT COUNT(*) FROM company_index WHERE index_id IN %s", (ids,))
            if cur.fetchone()[0] != len(links):
                raise RuntimeError("verification failed: inserted link count differs from plan")
        conn.commit()
        print(f"applied and verified: {len(masters)} indices, {len(links)} links")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
