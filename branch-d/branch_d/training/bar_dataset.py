"""Tensors for one (timeframe, fold): windows are gathered per batch, never materialised.

Per bar t and node:
  features = last `lag` standardised abnormal returns, last `lag` standardised log relative
             volumes (volume / mean of the previous 20 bars), and the stock's previous-day
             industry weight. Macro nodes carry their daily return window (values known
             before the session) in the return slot, zeros elsewhere.
  label    = 1 if the NEXT bar's abnormal return > 0, 0 if < 0. For intraday bars the next
             bar must be in the same session: the first bar of a day has no return, so the
             last bar of each session is unlabelled automatically.
  scored   = stock node, own bar present, >= `presence` of its window present, labelled.
Scales are fitted on training bars only. Storage is float16 on the device to fit 3m data.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from branch_d.data.bars import previous_day_rows


@dataclass
class BarTensors:
    ret: torch.Tensor          # [T, N] float16, standardised abnormal return, 0 if missing
    vol: torch.Tensor          # [T, N] float16, standardised log relative volume
    present: torch.Tensor      # [T, N] bool, abnormal return exists
    y: torch.Tensor            # [T, N] int8: 1 / 0, -1 = unlabelled
    weight: torch.Tensor       # [D, N] float32, previous-day industry weight per trading day
    macro_win: torch.Tensor    # [D, M, lag] float32
    day_idx: torch.Tensor      # [T] long
    stock_mask: torch.Tensor   # [N] bool
    macro_cols: torch.Tensor   # [M] long
    lag: int
    presence: float
    raw_ab: np.ndarray         # [T, N] float32 on CPU: unscaled abnormal return (baselines, spread)
    scales: dict               # training-period scales, saved with deployable models

    @property
    def n_features(self) -> int:
        return 2 * self.lag + 1


def _train_scale(x: np.ndarray, train_pos: np.ndarray, min_obs: int = 60) -> np.ndarray:
    t = x[train_pos]
    counts = np.isfinite(t).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanstd(t, axis=0, ddof=1)
    ok = (counts >= min_obs) & np.isfinite(s) & (s > 0)
    fallback = np.median(s[ok]) if ok.any() else 1.0
    return np.where(ok, s, fallback)


def relative_volume(volume: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    prior = volume.shift(1).rolling(window, min_periods=window // 2).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(volume / prior)


def build_bar_tensors(abnormal: pd.DataFrame, volume: pd.DataFrame, day: pd.DatetimeIndex,
                      nodes: tuple[str, ...], is_macro: np.ndarray, macro_daily: pd.DataFrame,
                      industry_weights: pd.DataFrame, calendar: pd.DatetimeIndex,
                      train_pos: np.ndarray, lag: int = 15, clip: float = 5.0,
                      presence: float = 0.8, rel_volume_window: int = 20,
                      device: torch.device | str = "cpu", scales: dict | None = None) -> BarTensors:
    """`scales`: use these training-period scales (from a saved model's scales.npz) instead
    of fitting them on `train_pos` -- for scoring new data with a trained model."""
    stocks = [n for n, m in zip(nodes, is_macro) if not m]
    macros = [n for n, m in zip(nodes, is_macro) if m]
    ab = abnormal.reindex(columns=list(nodes)).to_numpy(np.float32)
    ab[:, is_macro] = np.nan
    rv = relative_volume(volume.reindex(columns=list(nodes)), rel_volume_window).to_numpy(np.float32)
    rv[:, is_macro] = np.nan

    label = np.full(ab.shape, -1, dtype=np.int8)
    nxt = np.vstack([ab[1:], np.full((1, ab.shape[1]), np.nan, np.float32)])
    label[nxt > 0] = 1
    label[nxt < 0] = 0

    fitted = scales is None
    scales = ({"ret": _train_scale(ab, train_pos), "vol": _train_scale(rv, train_pos)} if fitted
              else {k: np.asarray(v, dtype=np.float64) for k, v in scales.items()})

    def scaled(x, s):
        z = np.clip(x / s, -clip, clip)
        return np.where(np.isfinite(z), z, 0).astype(np.float16)

    day_pos = calendar.get_indexer(day)
    if (day_pos < 0).any():
        raise ValueError("bars on dates outside the calendar")
    w = previous_day_rows(industry_weights.reindex(columns=stocks), calendar).reindex(columns=list(nodes))
    weight = np.nan_to_num(w.to_numpy(np.float32))

    missing = [c for c in macros if c not in macro_daily.columns]
    if missing:
        raise ValueError(f"no daily series for macro nodes {missing}")
    m_ret = np.log(macro_daily[macros]).diff().reindex(calendar)
    m = m_ret.to_numpy(np.float32)
    if fitted:
        scales["macro"] = _train_scale(m, np.unique(day_pos[train_pos]), min_obs=20)
    m_scaled = np.clip(m / scales["macro"], -clip, clip)
    m_scaled = np.where(np.isfinite(m_scaled), m_scaled, 0).astype(np.float32)
    padded = np.vstack([np.zeros((lag - 1, m_scaled.shape[1]), np.float32), m_scaled])
    macro_win = np.stack([padded[d:d + lag].T for d in range(len(calendar))]) if macros else \
        np.zeros((len(calendar), 0, lag), np.float32)

    dev = torch.device(device)
    return BarTensors(
        ret=torch.from_numpy(scaled(ab, scales["ret"])).to(dev),
        vol=torch.from_numpy(scaled(rv, scales["vol"])).to(dev),
        present=torch.from_numpy(np.isfinite(ab)).to(dev), y=torch.from_numpy(label).to(dev),
        weight=torch.from_numpy(weight).to(dev), macro_win=torch.from_numpy(macro_win).to(dev),
        day_idx=torch.from_numpy(day_pos.astype(np.int64)).to(dev),
        stock_mask=torch.from_numpy(~is_macro).to(dev),
        macro_cols=torch.as_tensor(np.flatnonzero(is_macro), dtype=torch.long, device=dev),
        lag=lag, presence=presence, raw_ab=ab, scales=scales)


def make_batch(t: BarTensors, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """positions: [B] bar indices >= lag-1 -> (x [B, N, 2*lag+1], y [B, N], scored [B, N])."""
    offs = torch.arange(t.lag - 1, -1, -1, device=positions.device)
    idx = positions[:, None] - offs[None, :]
    ret = t.ret[idx].float().permute(0, 2, 1)
    vol = t.vol[idx].float().permute(0, 2, 1)
    if len(t.macro_cols):
        ret[:, t.macro_cols, :] = t.macro_win[t.day_idx[positions]]
    days = t.day_idx[positions]
    x = torch.cat([ret, vol, t.weight[days][..., None]], dim=-1)
    frac = t.present[idx].float().mean(dim=1)
    y = t.y[positions]
    scored = t.present[positions] & (frac >= t.presence) & (y >= 0) & t.stock_mask[None, :]
    return x, y.float().clamp(min=0), scored
