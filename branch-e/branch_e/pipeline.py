"""Fetch marketaux news for one or more symbols, score each article with
FinBERT, and write both a per-article table and a per-symbol daily-aggregated
sentiment table.

The daily table is deliberately the same shape branch_b's covariates.py
already expects from a GDELT-style daily csv (one row per symbol per date,
plus a news_count column) -- see branch-b/branch_b/covariates.py's
EVENT_COLUMNS handling. That's not a coincidence: the intent is for this
output to be wired into branch-b as a covariate the same way GDELT already
is, and to double as an input feature for branch-e's own future PPO agent.
That wiring itself is not done in this file -- this only produces the data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from .config import load_news_config
from .finbert_sentiment import score_texts
from .marketaux_client import Article, MarketauxError, MarketauxQuotaExceededError, MarketauxRateLimitError, fetch_news


def articles_to_frame(articles: list[Article], scores: list[dict[str, float]]) -> pd.DataFrame:
    """Pure, no I/O -- one row per article, article fields + both sentiment
    sources (marketaux's own entity sentiment, and FinBERT's)."""
    rows = []
    for article, score in zip(articles, scores):
        rows.append({
            "symbol": article.symbol,
            "uuid": article.uuid,
            "published_at": article.published_at,
            "title": article.title,
            "url": article.url,
            "source": article.source,
            "marketaux_sentiment_score": article.marketaux_sentiment_score,
            "finbert_positive": score["positive"],
            "finbert_negative": score["negative"],
            "finbert_neutral": score["neutral"],
            "finbert_compound": score["compound"],
        })
    return pd.DataFrame(rows, columns=[
        "symbol", "uuid", "published_at", "title", "url", "source",
        "marketaux_sentiment_score", "finbert_positive", "finbert_negative",
        "finbert_neutral", "finbert_compound",
    ])


def aggregate_daily(per_article: pd.DataFrame) -> pd.DataFrame:
    """Pure, no I/O -- collapses a per-article frame (as produced by
    articles_to_frame) into one row per (symbol, date). Empty input returns
    an empty frame with the right columns rather than raising, so a symbol
    with 0 articles in range still gets a well-formed (if empty) output.
    """
    columns = ["date", "symbol", "finbert_compound_mean", "finbert_positive_mean",
               "finbert_negative_mean", "marketaux_sentiment_mean", "news_count"]
    if per_article.empty:
        return pd.DataFrame(columns=columns)

    frame = per_article.copy()
    frame["date"] = pd.to_datetime(frame["published_at"]).dt.strftime("%Y-%m-%d")
    daily = frame.groupby(["symbol", "date"], as_index=False).agg(
        finbert_compound_mean=("finbert_compound", "mean"),
        finbert_positive_mean=("finbert_positive", "mean"),
        finbert_negative_mean=("finbert_negative", "mean"),
        marketaux_sentiment_mean=("marketaux_sentiment_score", "mean"),
        news_count=("uuid", "count"),
    )
    return daily[columns].sort_values(["symbol", "date"]).reset_index(drop=True)


def run(symbols: list[str], published_after: str, published_before: str, output_dir: Path) -> None:
    config = load_news_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    for symbol in tqdm(symbols, desc="Symbols", unit="symbol"):
        try:
            articles = fetch_news(config, symbol, published_after, published_before)
        except (MarketauxQuotaExceededError, MarketauxRateLimitError) as exc:
            # Quota/rate-limit issues affect every remaining symbol too -- stop the batch.
            print(f"  {symbol}: stopped early -- {exc}", flush=True)
            break
        except MarketauxError as exc:
            # A one-off HTTP error for a single symbol (bad ticker, transient 5xx after
            # retries) shouldn't lose progress on the other 500+ symbols in a big batch.
            print(f"  {symbol}: skipped -- {exc}", flush=True)
            continue
        if not articles:
            print(f"  {symbol}: 0 articles in range", flush=True)
            continue

        texts = [article.text_for_sentiment for article in articles]
        scores = score_texts(texts)
        per_article = articles_to_frame(articles, scores)
        per_article.to_csv(output_dir / f"{symbol}_finbert_articles.csv", index=False)

        daily = aggregate_daily(per_article)
        daily.to_csv(output_dir / f"{symbol}_finbert_sentiment_daily.csv", index=False)
        print(f"  {symbol}: {len(per_article)} articles -> {len(daily)} days", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", required=True, help="Comma-separated tickers, e.g. RELIANCE,TCS")
    parser.add_argument("--published-after", required=True, help="YYYY-MM-DD")
    parser.add_argument("--published-before", required=True, help="YYYY-MM-DD")
    parser.add_argument("--output-dir", default="../data/finbert_sentiment",
                         help="Defaults next to the existing data/sentiment and data/events "
                              "folders so branch-b and future branch-e code can both find it.")
    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    run(symbols, args.published_after, args.published_before, Path(args.output_dir))


if __name__ == "__main__":
    main()
