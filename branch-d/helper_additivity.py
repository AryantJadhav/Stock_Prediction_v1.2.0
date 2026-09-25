"""Does Branch D make Branch B's ranking better? The gate in BRANCH_D_HELPER_PREREGISTERED_GATE.md.

Joins Branch B's walk-forward out-of-sample predictions with Branch D v2's 1d test scores
(export_test_scores.py) on (company_id, date), then compares, per date, the Spearman IC of
an equal-weight rank blend against Branch B alone. Branch B files are read, never modified.

    python helper_additivity.py
Writes artifacts/helper/additivity.json and per_date.csv.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from branch_d.config import BRANCH_ROOT

B_PRIMARY = BRANCH_ROOT.parent / "branch-b" / "artifacts_walkforward"
B_ROBUST = BRANCH_ROOT.parent / "branch-b" / "artifacts_walkforward_fixed"
D_SCORES = BRANCH_ROOT / "artifacts" / "v2" / "branch_d_v2_relational" / "1d" / "test_scores.parquet"
OUT = BRANCH_ROOT / "artifacts" / "helper"

HORIZONS = (1, 5, 10)
PRIMARY_H = 1
MIN_STOCKS = 20
MIN_GAIN = 0.002
MIN_T = 2.0
MIN_BLOCK_DATES = 10
D_VARIANTS = ("full", "no_graph", "reversal")   # `full` gates; the others are reported


def load_b(folder: Path) -> pd.DataFrame:
    parts = []
    for k in range(1, 5):
        f = pd.read_parquet(folder / f"fold_{k}_scored.parquet")
        f["block"] = k
        parts.append(f)
    b = pd.concat(parts, ignore_index=True)
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    b["company_id"] = b["company_id"].astype(str)
    return b


def load_d(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["day", "company_id", *D_VARIANTS])
    d = d.rename(columns={"day": "date"})
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["company_id"] = d["company_id"].astype(str)
    return d


def ic_per_date(frame: pd.DataFrame, score: str, actual: str) -> pd.Series:
    """Spearman IC per date = Pearson correlation of within-date ranks."""
    r = frame[["date"]].copy()
    r["s"] = frame.groupby("date")[score].rank()
    r["a"] = frame.groupby("date")[actual].rank()
    out = {}
    for day, g in r.groupby("date"):
        if len(g) < MIN_STOCKS or g["s"].std() <= 0 or g["a"].std() <= 0:
            continue
        out[day] = float(np.corrcoef(g["s"], g["a"])[0, 1])
    return pd.Series(out, dtype="float64")


def t_stat(x: pd.Series) -> float | None:
    x = x.dropna()
    if len(x) < 3 or x.std(ddof=1) <= 0:
        return None
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def compare(b: pd.DataFrame, d: pd.DataFrame, h: int, liquid_only: bool = False) -> dict:
    cols = ["date", "company_id", "block", f"p{h}", f"a{h}", "liq_pct"]
    m = b[cols].merge(d, on=["company_id", "date"], how="inner")
    m = m[m[f"a{h}"] != 0.0]                      # B writes 0.0 where a price was missing
    m = m.dropna(subset=[f"p{h}", f"a{h}", *D_VARIANTS])
    if liquid_only:
        m = m[m["liq_pct"] >= 0.75]
    m = m[m.groupby("date")["company_id"].transform("size") >= MIN_STOCKS]
    rk = lambda c: m.groupby("date")[c].rank(pct=True)
    m["b_rank"] = rk(f"p{h}")
    ic_b = ic_per_date(m, "b_rank", f"a{h}")
    res = {"horizon": h, "rows": int(len(m)), "dates": int(m["date"].nunique()),
           "window": [str(m["date"].min().date()), str(m["date"].max().date())] if len(m) else None,
           "ic_b": float(ic_b.mean()), "variants": {}}
    block_of = m.drop_duplicates("date").set_index("date")["block"]
    per_date = {"ic_b": ic_b}
    for v in D_VARIANTS:
        m[f"{v}_rank"] = rk(v)
        m[f"blend_{v}"] = (m["b_rank"] + m[f"{v}_rank"]) / 2
        ic_d = ic_per_date(m, f"{v}_rank", f"a{h}")
        ic_bl = ic_per_date(m, f"blend_{v}", f"a{h}")
        diff = (ic_bl - ic_b).dropna()
        blocks = {}
        for k, idx in diff.groupby(block_of.reindex(diff.index)).groups.items():
            blocks[int(k)] = {"dates": int(len(idx)), "blend_minus_b": float(diff.loc[idx].mean())}
        agree = m.groupby("date").apply(lambda g: np.corrcoef(g["b_rank"], g[f"{v}_rank"])[0, 1],
                                        include_groups=False)
        res["variants"][v] = {"ic_d": float(ic_d.mean()), "ic_blend": float(ic_bl.mean()),
                              "blend_minus_b": float(diff.mean()), "t": t_stat(diff),
                              "t_overlap_adjusted": None if t_stat(diff) is None else t_stat(diff) / math.sqrt(h),
                              "pct_dates_blend_better": float((diff > 0).mean() * 100),
                              "blocks": blocks, "rank_agreement": float(agree.mean())}
        per_date[f"ic_{v}"], per_date[f"ic_blend_{v}"] = ic_d, ic_bl
    res["_per_date"] = pd.DataFrame(per_date)
    return res


def gate(primary: dict, robust: dict) -> dict:
    v = primary["variants"]["full"]
    h1 = v["blend_minus_b"] >= MIN_GAIN and (v["t"] or 0) >= MIN_T
    counted = {k: x for k, x in v["blocks"].items() if x["dates"] >= MIN_BLOCK_DATES}
    won = sum(x["blend_minus_b"] >= 0 for x in counted.values())
    h2 = won >= 3 if len(counted) >= 4 else (len(counted) > 0 and won == len(counted))
    h3 = robust["variants"]["full"]["blend_minus_b"] > 0
    return {"H1_blend_beats_b": {"gain": v["blend_minus_b"], "t": v["t"], "pass": bool(h1)},
            "H2_consistent": {"blocks_counted": len(counted), "blocks_won": int(won), "pass": bool(h2)},
            "H3_fixed_window_b": {"gain": robust["variants"]["full"]["blend_minus_b"], "pass": bool(h3)},
            "verdict": "PASS" if (h1 and h2 and h3) else "FAIL"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load_d(D_SCORES)
    b, bf = load_b(B_PRIMARY), load_b(B_ROBUST)
    print(f"Branch D 1d: {len(d):,} rows, {d.date.nunique()} dates; "
          f"Branch B: {len(b):,} rows, {b.date.nunique()} dates", flush=True)

    report, tables = {"primary_horizon": PRIMARY_H, "by_horizon": {}, "liquid_top_quartile": {},
                      "fixed_window_b": {}}, []
    for h in HORIZONS:
        r = compare(b, d, h)
        tables.append(r.pop("_per_date").add_suffix(f"_h{h}"))
        report["by_horizon"][f"h{h}"] = r
        rl = compare(b, d, h, liquid_only=True)
        rl.pop("_per_date")
        report["liquid_top_quartile"][f"h{h}"] = rl
        rf = compare(bf, d, h)
        rf.pop("_per_date")
        report["fixed_window_b"][f"h{h}"] = rf
    report["gate"] = gate(report["by_horizon"][f"h{PRIMARY_H}"], report["fixed_window_b"][f"h{PRIMARY_H}"])

    (args.out / "additivity.json").write_text(json.dumps(report, indent=2, default=str), newline="\n")
    pd.concat(tables, axis=1).to_csv(args.out / "per_date.csv")

    for name, block in (("expanding B", report["by_horizon"]), ("fixed B", report["fixed_window_b"]),
                        ("liquid top 25%", report["liquid_top_quartile"])):
        print(f"\n== {name}")
        for key, r in block.items():
            line = " | ".join(f"{v}: D {x['ic_d']:+.4f} blend-B {x['blend_minus_b']:+.4f} (t {x['t'] or float('nan'):+.2f})"
                              for v, x in r["variants"].items())
            print(f"{key}: B {r['ic_b']:+.4f}, {r['dates']} dates, {r['rows']:,} rows || {line}")
    print("\nGATE:", json.dumps(report["gate"], indent=1))


if __name__ == "__main__":
    main()
