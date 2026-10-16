"""Score Branch D's deployable 1d model on NSE's official daily prices (bhavcopy).

Nothing is refitted: relations, node list and feature scales are the ones saved with
models/v2/current/1d. Daily bars come from stock_data.nse_bhavcopy_daily (actual NSE
closes and volumes); market caps from the saved share counts; macro nodes from the MCX /
NSE futures in the live database where they exist (they had no measurable effect in
testing, and missing values enter as zero, as in training).

    python score_live_daily.py --start 2026-03-01
Writes artifacts/live_daily/scores_1d.parquet (day, company_id, symbol, p, percentile).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from branch_d.config import load_config  # noqa: E402
from branch_d.data.bars import Bars, abnormal_returns, bar_returns  # noqa: E402
from branch_d.data.live import macro_daily  # noqa: E402
from branch_d.data.loader import load_data  # noqa: E402
from branch_d.data.weights import group_weights, share_panel  # noqa: E402
from branch_d.pipeline_v2 import settings_from_yaml  # noqa: E402
from branch_d.training.bar_dataset import build_bar_tensors  # noqa: E402
from branch_d.training.bar_trainer import predict_bars  # noqa: E402
from branch_d.training.trainer import resolve_device  # noqa: E402
from test_new_data import load_models  # noqa: E402

MODEL = ROOT / "models" / "v2" / "current" / "1d"
OUT = ROOT / "artifacts" / "live_daily"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2026-03-01", help="first day loaded (warm-up included)")
    a = ap.parse_args()
    cfg_path = ROOT / "configs" / "v2.yaml"
    cfg, s = load_config(cfg_path), settings_from_yaml(cfg_path)
    device = resolve_device(cfg.training.device)
    data = load_data(cfg.data)
    uni = data.universe.set_index("company_id")
    nodes = tuple(json.loads((MODEL / "nodes.json").read_text()))
    is_macro = np.array([n.startswith("macro:") for n in nodes])
    stocks = [n for n in nodes if not n.startswith("macro:")]
    sym_of = uni["symbol"].reindex(stocks).astype(str).to_dict()

    from assembler.decision.market import connect
    conn = connect()
    raw = pd.read_sql(f"SELECT trade_date, symbol, series, close, volume FROM nse_bhavcopy_daily "
                      f"WHERE trade_date >= '{a.start}' AND series IN ('EQ','BE','BZ')", conn)
    conn.close()
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])
    raw = (raw.assign(_r=raw["series"].map({"EQ": 0, "BE": 1, "BZ": 2})).sort_values(["trade_date", "symbol", "_r"])
           .drop_duplicates(["trade_date", "symbol"]))
    cid_of = {v: k for k, v in sym_of.items()}
    raw["company_id"] = raw["symbol"].map(cid_of)
    raw = raw.dropna(subset=["company_id"])
    close = raw.pivot(index="trade_date", columns="company_id", values="close").astype(float).sort_index()
    volume = raw.pivot(index="trade_date", columns="company_id", values="volume").astype(float).reindex_like(close)
    calendar = pd.DatetimeIndex(close.index)
    bars = Bars("1d", close.astype(np.float32), volume.astype(np.float32), calendar)

    shares = share_panel(calendar, list(close.columns), s.shares_csv)
    mcap = close[shares.columns] * shares
    w_ind = group_weights(mcap, uni.reindex(mcap.columns)["industry"].fillna("Unknown"))
    macro = macro_daily(calendar)
    ab, _ = abnormal_returns(bar_returns(bars), bars.day, mcap)
    scales = dict(np.load(MODEL / "scales.npz"))
    t = build_bar_tensors(ab, bars.volume, bars.day, nodes, is_macro, macro, w_ind, calendar,
                          np.array([], dtype=np.int64), lag=cfg.model.lag, clip=cfg.model.return_clip,
                          presence=s.presence, rel_volume_window=s.rel_volume_window, device=device, scales=scales)
    models = load_models(MODEL, t.n_features, cfg.model.hidden, device)
    pos = np.arange(cfg.model.lag - 1, len(calendar))
    with torch.no_grad():
        preds = [predict_bars(m, t, pos) for m in models]
    p = np.mean([x[0] for x in preds], axis=0)
    # Score every stock that has today's bar and enough history -- the label (tomorrow) need not exist yet.
    present = t.present[torch.as_tensor(pos, device=t.present.device)].cpu().numpy()
    cols = np.flatnonzero(~is_macro)
    rows, cc = np.nonzero(present[:, cols])
    c = cols[cc]
    df = pd.DataFrame({"day": calendar[pos][rows], "company_id": np.asarray(nodes)[c], "p": p[rows, c]})
    df["symbol"] = df["company_id"].map(sym_of)
    df["percentile"] = df.groupby("day")["p"].rank(pct=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "scores_1d.parquet", index=False)
    print(f"scored {len(df):,} stock-days, {df['day'].nunique()} days {df['day'].min().date()} -> {df['day'].max().date()}, "
          f"{df['company_id'].nunique()} stocks")


if __name__ == "__main__":
    main()
