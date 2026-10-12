"""Metrics, rewards, PPO and an end-to-end smoke run on synthetic data."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from branch_e import pipeline
from branch_e.metrics import average_precision, recall_and_far, threshold_at_false_alarm_rate, to_events
from branch_e.ppo import rewards
from branch_e.settings import Settings


def test_events_take_the_highest_score_and_count_once():
    s, y = to_events(np.array([0.1, 0.9, 0.3]), np.array([1, 1, 0]), ["a", "a", "b"])
    assert list(s) == [0.9, 0.3] and list(y) == [1, 0]


def test_average_precision_bounds():
    y = np.array([1, 0, 0, 1, 0])
    assert average_precision(np.array([0.9, 0.1, 0.2, 0.8, 0.3]), y) == pytest.approx(1.0)
    assert average_precision(np.array([0.1, 0.9, 0.8, 0.2, 0.7]), y) < 0.5


def test_threshold_flags_the_requested_share_of_normal_events():
    rng = np.random.default_rng(0)
    score = rng.random(10_000)
    y = (rng.random(10_000) < 0.02).astype(int)
    groups = np.arange(10_000)
    thr = threshold_at_false_alarm_rate(score, y, groups, 0.10)
    assert recall_and_far(score, y, groups, thr)["false_alarm_rate"] == pytest.approx(0.10, abs=0.005)


def test_reward_signs():
    s = Settings()
    r = rewards(np.array([1, 0, 1, 0]), np.array([1, 1, 0, 0]), s)
    assert list(r) == [s.reward_tp, s.reward_fn, s.reward_fp, s.reward_tn]
    assert s.reward_fn < s.reward_fp < 0 < s.reward_tp, "missing a crash must cost more than a false alarm"


def _synthetic(monkeypatch, n_sym=1100, n_days=1000, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-01", periods=n_days)
    syms = [f"S{i}" for i in range(n_sym)]
    ret = rng.normal(0, 0.01, (n_days, n_sym))
    crash_cells = rng.random((n_days, n_sym)) < 0.004
    ret[crash_cells] = -0.08
    close = 100 * np.exp(np.cumsum(ret, 0))
    prev = np.vstack([np.full((1, n_sym), 100.0), close[:-1]])
    raw = pd.DataFrame({"trade_date": np.repeat(days, n_sym), "symbol": np.tile(syms, n_days), "series": "EQ",
                        "close": close.ravel(), "prev_close": prev.ravel(), "turnover": 5e7})
    # One after-close announcement per crash cell (published the evening before) + noise.
    rows = []
    d_idx, s_idx = np.nonzero(crash_cells[1:])
    for d, j in zip(d_idx, s_idx):
        rows.append((days[d] + pd.Timedelta(hours=18), syms[j], "Resignation", "auditor resigns, losses"))
    for _ in range(len(rows) * 20):
        d, j = rng.integers(0, n_days - 1), rng.integers(0, n_sym)
        rows.append((days[d] + pd.Timedelta(hours=18), syms[j], "Press Release", "order win"))
    ann = pd.DataFrame(rows, columns=["published", "symbol", "category", "headline"])
    ann["news_id"] = [str(i) for i in range(len(ann))]
    monkeypatch.setattr(pipeline, "read_bhavcopy", lambda s: raw)
    monkeypatch.setattr(pipeline, "load_announcements", lambda: ann)

    def fake_features(texts, s, log=print):
        bad = texts.str.contains("auditor").to_numpy()
        noise = rng.normal(0, 1, (len(texts), 768)).astype(np.float16)
        noise[:, 0] += np.where(bad, 1.5, 0.0).astype(np.float16)
        p = np.tile([0.3, 0.3, 0.4], (len(texts), 1)).astype(np.float32)
        return p, noise
    monkeypatch.setattr(pipeline, "features_for", fake_features)


def test_pipeline_smoke(monkeypatch, tmp_path):
    _synthetic(monkeypatch)
    s = dataclasses.replace(Settings(), epochs=3, ppo_iterations=2, ppo_epochs=1, seeds=(1,), bootstrap=20)
    res = pipeline.run(s, artifacts=tmp_path / "a", models=tmp_path / "m")
    assert set(res["test"]) == {"finbert_zero_shot", "plain", "combo", "ppo"}
    assert res["test"]["combo"]["ap"] > 2 * res["base_rate_test"], "a planted signal should be found"
    assert res["gate"]["verdict"] in ("PASS", "FAIL")
    assert (tmp_path / "m" / "CHECKSUMS.sha256").exists() and (tmp_path / "a" / "results.json").exists()
