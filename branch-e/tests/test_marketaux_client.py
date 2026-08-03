"""Tests for the pure parsing logic in marketaux_client.py -- no network call,
no API key required. fetch_news() itself (the part that actually calls
requests.get) is intentionally not covered here since exercising it for real
would spend real API quota; _parse_articles() is factored out specifically so
the parsing logic can be verified without that.
"""
from __future__ import annotations

from branch_e.marketaux_client import _parse_articles, _parse_published_at


# A payload shaped like marketaux's documented /v1/news/all response --
# see marketaux_client.py's module docstring for the source docs.
_SAMPLE_PAYLOAD = {
    "meta": {"found": 2, "returned": 2, "limit": 100, "page": 1},
    "data": [
        {
            "uuid": "abc-123",
            "title": "Reliance posts record quarterly profit",
            "description": "Reliance Industries beat analyst estimates.",
            "snippet": "Reliance Industries Ltd reported a record profit...",
            "url": "https://example.com/reliance-profit",
            "published_at": "2026-07-30T10:15:00.000000Z",
            "source": "example.com",
            "entities": [
                {"symbol": "RELIANCE", "sentiment_score": 0.42, "name": "Reliance Industries"},
                {"symbol": "OTHERCO", "sentiment_score": -0.10, "name": "Some Other Company"},
            ],
        },
        {
            "uuid": "def-456",
            "title": "Market roundup",
            "description": "",
            "snippet": "",
            "url": "https://example.com/roundup",
            "published_at": None,
            "source": "example.com",
            "entities": [],
        },
    ],
}


def test_parse_articles_extracts_requested_symbol_sentiment() -> None:
    """When an article mentions multiple entities, only the sentiment_score
    for the *requested* symbol should be attached -- not some other company's."""
    articles = _parse_articles(_SAMPLE_PAYLOAD, requested_symbol="RELIANCE")

    assert len(articles) == 2
    first = articles[0]
    assert first.uuid == "abc-123"
    assert first.symbol == "RELIANCE"
    assert first.marketaux_sentiment_score == 0.42, "Must pick RELIANCE's score, not OTHERCO's -0.10"
    assert first.title == "Reliance posts record quarterly profit"


def test_parse_articles_handles_missing_entity_match() -> None:
    """An article with no matching entity (or no entities at all) must get
    marketaux_sentiment_score=None, not raise or default to 0."""
    articles = _parse_articles(_SAMPLE_PAYLOAD, requested_symbol="RELIANCE")

    second = articles[1]
    assert second.marketaux_sentiment_score is None
    assert second.published_at is None, "Unparsable/missing published_at must become None, not raise"


def test_parse_articles_text_for_sentiment_concatenates_available_fields() -> None:
    from branch_e.marketaux_client import Article

    article = Article(
        uuid="x", symbol="RELIANCE", title="Title here", description="Desc here",
        snippet="Snippet here", url="", published_at=None, source="", marketaux_sentiment_score=None,
    )
    text = article.text_for_sentiment
    assert "Title here" in text and "Desc here" in text and "Snippet here" in text


def test_parse_articles_text_for_sentiment_skips_blank_fields() -> None:
    """An article with only a title (description/snippet blank) must not end
    up with extra whitespace/None-as-string junk in the model input text."""
    from branch_e.marketaux_client import Article

    article = Article(
        uuid="x", symbol="RELIANCE", title="Only a title", description="",
        snippet="", url="", published_at=None, source="", marketaux_sentiment_score=None,
    )
    assert article.text_for_sentiment == "Only a title"


def test_parse_published_at_handles_z_suffix_and_garbage() -> None:
    parsed = _parse_published_at("2026-07-30T10:15:00.000000Z")
    assert parsed is not None
    assert parsed.year == 2026 and parsed.month == 7 and parsed.day == 30

    assert _parse_published_at(None) is None
    assert _parse_published_at("not-a-date") is None, "Garbage input must degrade to None, not raise"
