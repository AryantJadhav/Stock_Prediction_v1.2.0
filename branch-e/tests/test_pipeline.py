"""Tests for pipeline.py's pure functions (articles_to_frame, aggregate_daily)
-- no network call and no FinBERT model load required, so these run fast.
Scores are supplied as plain dicts here rather than via a real score_texts()
call, matching what score_texts() actually returns.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from branch_e.marketaux_client import Article
from branch_e.pipeline import aggregate_daily, articles_to_frame


def _article(uuid: str, published_at: datetime | None, sentiment: float | None = None) -> Article:
    return Article(
        uuid=uuid, symbol="RELIANCE", title=f"Headline {uuid}", description="", snippet="",
        url="", published_at=published_at, source="example.com", marketaux_sentiment_score=sentiment,
    )


def test_articles_to_frame_pairs_articles_with_scores_positionally() -> None:
    articles = [_article("a1", datetime(2026, 7, 30, 9, 0)), _article("a2", datetime(2026, 7, 30, 14, 0))]
    scores = [
        {"positive": 0.7, "negative": 0.1, "neutral": 0.2, "compound": 0.6},
        {"positive": 0.1, "negative": 0.8, "neutral": 0.1, "compound": -0.7},
    ]
    frame = articles_to_frame(articles, scores)

    assert list(frame["uuid"]) == ["a1", "a2"]
    assert frame.loc[frame.uuid == "a1", "finbert_compound"].iloc[0] == 0.6
    assert frame.loc[frame.uuid == "a2", "finbert_compound"].iloc[0] == -0.7


def test_aggregate_daily_groups_by_symbol_and_date() -> None:
    articles = [
        _article("a1", datetime(2026, 7, 30, 9, 0), sentiment=0.5),
        _article("a2", datetime(2026, 7, 30, 15, 0), sentiment=-0.1),
        _article("a3", datetime(2026, 7, 31, 9, 0), sentiment=0.2),
    ]
    scores = [
        {"positive": 0.8, "negative": 0.1, "neutral": 0.1, "compound": 0.7},
        {"positive": 0.1, "negative": 0.2, "neutral": 0.7, "compound": -0.1},
        {"positive": 0.4, "negative": 0.1, "neutral": 0.5, "compound": 0.3},
    ]
    per_article = articles_to_frame(articles, scores)
    daily = aggregate_daily(per_article)

    assert len(daily) == 2, "Two distinct dates should collapse to two rows"
    jul30 = daily[daily["date"] == "2026-07-30"].iloc[0]
    assert jul30["news_count"] == 2
    assert jul30["finbert_compound_mean"] == (0.7 + -0.1) / 2
    assert jul30["marketaux_sentiment_mean"] == (0.5 + -0.1) / 2

    jul31 = daily[daily["date"] == "2026-07-31"].iloc[0]
    assert jul31["news_count"] == 1


def test_aggregate_daily_empty_input_returns_empty_with_correct_columns() -> None:
    empty = pd.DataFrame(columns=[
        "symbol", "uuid", "published_at", "title", "url", "source",
        "marketaux_sentiment_score", "finbert_positive", "finbert_negative",
        "finbert_neutral", "finbert_compound",
    ])
    daily = aggregate_daily(empty)

    assert daily.empty
    assert list(daily.columns) == [
        "date", "symbol", "finbert_compound_mean", "finbert_positive_mean",
        "finbert_negative_mean", "marketaux_sentiment_mean", "news_count",
    ]
