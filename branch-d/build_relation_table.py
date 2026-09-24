"""Build the stock relation table: who is related to whom, and how strongly.

    python build_relation_table.py                 # writes artifacts/relations/stock_relation.csv
    python build_relation_table.py --write-db DB   # also creates/refreshes table `stock_relation` in DB

One row per relation. Stock-stock rows are stored in both directions, so
`WHERE source_symbol = 'ONGC'` finds everything about ONGC. Macro rows go
macro -> company and macro -> industry. Correlations use the repaired calendar
(2021-01-01 onward, see branch_d/data/quality.py); macro values are the ones
known before each Indian session, so a macro correlation here is a NEXT-DAY
relation -- the kind usable for prediction.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.config import load_config  # noqa: E402
from branch_d.data.loader import load_data  # noqa: E402
from branch_d.data.macro_links import HARD_LINKS  # noqa: E402
from branch_d.graph import _UNLABELLED  # noqa: E402

VERSION = "branch_d_trnet_macro_v2"
TABLE_DDL = """CREATE TABLE IF NOT EXISTS stock_relation (
  relation_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  source_symbol VARCHAR(64) NOT NULL,
  source_type ENUM('company','macro') NOT NULL,
  target_symbol VARCHAR(128) NOT NULL,
  target_type ENUM('company','industry') NOT NULL,
  relation_type VARCHAR(32) NOT NULL,
  group_name VARCHAR(128) NULL,
  strength DOUBLE NULL,
  in_branch_d_graph TINYINT(1) NOT NULL,
  detail VARCHAR(255) NULL,
  evidence_from DATE NULL,
  evidence_to DATE NULL,
  source_version VARCHAR(64) NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_relation (source_symbol, target_symbol, relation_type),
  KEY idx_target (target_symbol),
  KEY idx_type (relation_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"""
COLUMNS = ["source_symbol", "source_type", "target_symbol", "target_type", "relation_type",
           "group_name", "strength", "in_branch_d_graph", "detail", "evidence_from", "evidence_to"]


def build(cfg) -> pd.DataFrame:
    data = load_data(cfg.data)
    uni = data.universe.set_index("company_id")
    sym = uni["symbol"].to_dict()
    macro_sym = {m: m.split(":", 1)[1] for m in data.macro_ids}
    lo, hi = str(data.calendar[0].date()), str(data.calendar[-1].date())
    rows: list[dict] = []

    # 1. Shared sector / industry / sub-industry (both directions)
    meta = data.frame[~data.frame.company_id.isin(data.macro_ids)].drop_duplicates("company_id")
    for col in ("sector", "industry", "sub_industry"):
        for name, grp in meta.groupby(col):
            if str(name).strip().lower() in _UNLABELLED:
                continue
            ids = sorted(grp.company_id)
            for a in ids:
                for b in ids:
                    if a != b:
                        rows.append({"source_symbol": sym[a], "source_type": "company",
                                     "target_symbol": sym[b], "target_type": "company",
                                     "relation_type": f"same_{col}", "group_name": name,
                                     "strength": None, "in_branch_d_graph": 1,
                                     "detail": f"{len(ids)} companies in this {col.replace('_', '-')}"})

    wide = data.frame.pivot(index="date", columns="company_id", values="close").reindex(data.calendar)
    rets = wide.pct_change(fill_method=None)
    stocks = [c for c in rets.columns if c not in data.macro_ids]
    g = cfg.graph

    # 2. Stock-stock return correlation (both directions), as the graph uses it
    corr = rets[stocks].corr(min_periods=g.min_overlap)
    common = rets[stocks].notna().astype(int)
    overlap = common.T @ common
    iu = np.argwhere(np.triu(np.abs(corr.to_numpy()) >= g.correlation_threshold, k=1))
    for i, j in iu:
        a, b, r = stocks[i], stocks[j], float(corr.iat[i, j])
        for s, t in ((a, b), (b, a)):
            rows.append({"source_symbol": sym[s], "source_type": "company", "target_symbol": sym[t],
                         "target_type": "company", "relation_type": "return_correlation",
                         "group_name": None, "strength": round(r, 4), "in_branch_d_graph": 1,
                         "detail": f"daily returns move together; {int(overlap.iat[i, j])} common days"})

    # 3. Macro -> every company: next-day correlation, curated links marked
    curated = {m: {t: reason for t, reason in links} for m, links in HARD_LINKS.items()}
    by_industry_members = meta.groupby("industry").company_id.apply(set).to_dict()
    for m in data.macro_ids:
        cur = curated.get(m, {})
        cur_ids = {c for c in stocks if sym[c] in cur}
        for t, reason in cur.items():
            if t.startswith("industry:"):
                for c in by_industry_members.get(t.split(":", 1)[1], ()):
                    cur_ids.add(c)
        for c in stocks:
            r = rets[c].corr(rets[m], min_periods=g.min_overlap)
            if pd.isna(r):
                continue
            strong = abs(r) >= g.macro_correlation_threshold
            rows.append({"source_symbol": macro_sym[m], "source_type": "macro", "target_symbol": sym[c],
                         "target_type": "company", "relation_type": "macro_correlation",
                         "group_name": uni.at[c, "industry"], "strength": round(float(r), 4),
                         "in_branch_d_graph": int(strong),
                         "detail": "next-day: previous US close vs today's Indian move"
                                   + ("; strong enough to be a graph edge" if strong else "")})
            if c in cur_ids:
                why = cur.get(sym[c]) or next(rs for t, rs in cur.items() if t == f"industry:{uni.at[c, 'industry']}")
                rows.append({"source_symbol": macro_sym[m], "source_type": "macro", "target_symbol": sym[c],
                             "target_type": "company", "relation_type": "macro_curated",
                             "group_name": uni.at[c, "industry"], "strength": round(float(r), 4),
                             "in_branch_d_graph": 1,
                             "detail": f"{why}; data {'supports' if strong else 'does not support'} it"})

    # 4. Macro -> industry: average next-day correlation of its companies
    mc = pd.DataFrame([r for r in rows if r["relation_type"] == "macro_correlation"])
    for (src, ind), grp in mc.groupby(["source_symbol", "group_name"]):
        if str(ind).strip().lower() in _UNLABELLED or len(grp) < 3:
            continue
        rows.append({"source_symbol": src, "source_type": "macro", "target_symbol": ind,
                     "target_type": "industry", "relation_type": "macro_industry_correlation",
                     "group_name": ind, "strength": round(float(grp.strength.mean()), 4),
                     "in_branch_d_graph": 0,
                     "detail": f"mean over {len(grp)} companies; strongest "
                               f"{grp.loc[grp.strength.abs().idxmax(), 'target_symbol']}"})

    out = pd.DataFrame(rows)
    out["evidence_from"] = np.where(out.relation_type.str.startswith("same_"), None, lo)
    out["evidence_to"] = np.where(out.relation_type.str.startswith("same_"), None, hi)
    return out[COLUMNS]


def write_db(df: pd.DataFrame, database: str) -> None:
    import pymysql
    conn = pymysql.connect(host=os.environ["BRANCH_A_MYSQL_HOST"],
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ["BRANCH_A_MYSQL_USER"],
                           password=os.environ["BRANCH_A_MYSQL_PASSWORD"], database=database,
                           connect_timeout=10, autocommit=False)
    try:
        with conn.cursor() as cur:
            cur.execute(TABLE_DDL)
            # Only this generator's rows are replaced; anything else in the table is left alone.
            cur.execute("DELETE FROM stock_relation WHERE source_version = %s", (VERSION,))
            sql = (f"INSERT INTO stock_relation ({', '.join(COLUMNS)}, source_version) "
                   f"VALUES ({', '.join(['%s'] * (len(COLUMNS) + 1))})")
            records = [tuple(None if (isinstance(v, float) and np.isnan(v)) else v for v in row) + (VERSION,)
                       for row in df.itertuples(index=False)]
            for i in range(0, len(records), 5000):
                cur.executemany(sql, records[i:i + 5000])
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-db", metavar="DATABASE")
    args = ap.parse_args()
    df = build(load_config(ROOT / "configs" / "default.yaml"))
    out = ROOT / "artifacts" / "relations"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "stock_relation.csv", index=False)
    print(df.relation_type.value_counts().to_string())
    print(f"{len(df)} rows -> {out / 'stock_relation.csv'}")
    if args.write_db:
        write_db(df, args.write_db)
        print(f"written to {args.write_db}.stock_relation")


if __name__ == "__main__":
    main()
