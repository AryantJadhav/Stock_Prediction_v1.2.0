"""Verify Branch C's derived 1d bars reproduce Branch B's daily corpus.

Branch B's corpus is the reference: it was built from the same MySQL source but
with duplicate sessions already resolved, and it is the dataset every Branch B
result was validated on. If Branch C's independently-resampled 1d bars agree
with it bar-for-bar, both pipelines saw the same underlying data.

Compares CLOSE and VOLUME values, not bar counts. The duplicate-session defect
produced matching counts with doubled volume, so a count check passes while the
data is wrong -- that is exactly how the defect stayed hidden.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REF = Path("../branch-b/data/full_daily_corpus.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--close-rtol", type=float, default=1e-4)
    ap.add_argument("--show", type=int, default=15)
    args = ap.parse_args()

    ref = pd.read_parquet(args.ref, columns=["company_id", "date", "close", "volume"])
    ref["date"] = pd.to_datetime(ref["date"]).dt.normalize()
    by_company = {cid: g for cid, g in ref.groupby("company_id", sort=False)}

    files = sorted((args.data_dir / "1d").glob("*.parquet"))
    print(f"comparing {len(files)} Branch C stocks against Branch B corpus "
          f"({ref.company_id.nunique()} companies, {len(ref):,} rows)\n", flush=True)

    rows, missing = [], []
    for path in files:
        cid = path.stem
        b = by_company.get(cid)
        if b is None:
            missing.append(cid)
            continue

        c = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
        c["date"] = pd.to_datetime(c["timestamp"]).dt.normalize()

        m = c.merge(b, on="date", suffixes=("_c", "_b"))
        if m.empty:
            rows.append((cid, 0, 0, 0, np.nan))
            continue

        close_bad = ~np.isclose(m.close_c, m.close_b, rtol=args.close_rtol, equal_nan=True)
        vol_bad = ~np.isclose(m.volume_c.astype(float), m.volume_b.astype(float),
                              rtol=1e-6, equal_nan=True)
        # Doubled volume is the duplicate-session signature; report it separately
        # so a residual failure is diagnosable rather than just "mismatch".
        ratio = (m.volume_c.astype(float) / m.volume_b.astype(float).replace(0, np.nan))
        doubled = int((np.isclose(ratio, 2.0, rtol=0.01)).sum())
        rows.append((cid, len(m), int(close_bad.sum()), int(vol_bad.sum()), doubled))

    res = pd.DataFrame(rows, columns=["company_id", "dates", "close_bad", "vol_bad", "doubled"])
    clean = res[(res.close_bad == 0) & (res.vol_bad == 0) & (res.dates > 0)]
    bad = res[(res.close_bad > 0) | (res.vol_bad > 0)].sort_values("vol_bad", ascending=False)
    empty = res[res.dates == 0]

    print(f"stocks matching exactly : {len(clean)} / {len(res)}")
    print(f"stocks with mismatches  : {len(bad)}")
    print(f"stocks with no overlap  : {len(empty)}")
    if missing:
        print(f"absent from Branch B    : {len(missing)}  {missing[:5]}")
    print(f"dates compared          : {int(res.dates.sum()):,}")
    print(f"rows with doubled volume: {int(res.doubled.sum()):,}")

    if len(bad):
        print(f"\nworst {min(args.show, len(bad))}:")
        print(bad.head(args.show).to_string(index=False))

    res.to_csv("cross_check_results.csv", index=False)
    print("\nper-stock results -> cross_check_results.csv")
    ok = len(bad) == 0 and len(empty) == 0
    print("\nGATE: " + ("PASS - Branch C data reproduces Branch B bar-for-bar"
                        if ok else "FAIL - do not train on this data"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
