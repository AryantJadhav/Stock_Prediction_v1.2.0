# Branch E: news + sentiment (first piece — fetch + FinBERT scoring)

This is the start of Branch E: real-time news, scored with FinBERT. The PPO
trading-decision agent described alongside it is **not built yet** — this
directory currently does exactly one thing: pull news for a symbol from
marketaux, score each article with FinBERT, and write a per-symbol daily
sentiment table.

That output is intentionally shaped to be shared by two consumers:

- **branch-b**, as a covariate — the same way `data/events/*_gdelt_events_daily.csv`
  is already joined in via `branch_b/covariates.py`. That wiring is not done
  yet; this only produces the data in a compatible shape.
- **Branch E's own future PPO agent**, as one of the signals in its state.

## Known limitations (read before trusting this)

- **marketaux does not return full article body text**, even on paid tiers,
  based on its documented API — only `title`, `description` (meta
  description), and `snippet` (a short excerpt). FinBERT here only ever sees
  those three fields concatenated, not the whole article. This is a real,
  structural limitation of the data source, not a bug — expect a weaker
  signal than full-article sentiment scoring would give.
- **GDELT coverage in `data/events/` is currently 2 symbols** (RELIANCE, TCS)
  — unrelated to this pipeline, but if you're comparing news signals across
  the project, don't assume GDELT already covers what this will.
- marketaux also returns its **own** per-entity `sentiment_score` for free,
  independent of FinBERT. Both are kept in the output (`marketaux_sentiment_score`
  and the `finbert_*` columns) so you can compare them rather than trusting
  either blindly.
- No numeric free-tier request quota is stated in marketaux's public docs —
  check your actual plan limits on your account dashboard before scheduling
  this against all ~530 symbols; `fetch_news()` caps itself at 5 pages
  (500 articles) per symbol per call as a safety net, not a quota guarantee.

## Setup

```bash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1      # or: source .venv/bin/activate on WSL/Linux
pip install -r requirements.txt
```

Your marketaux key is already in `.env` (gitignored — never commit it). If
you ever need to reconfigure it, edit `.env` directly or copy `.env.example`.

## Run

```bash
python -m branch_e.pipeline \
  --symbols RELIANCE,TCS \
  --published-after 2026-07-01 \
  --published-before 2026-08-01 \
  --output-dir ../data/finbert_sentiment
```

First run downloads FinBERT's weights (~440MB, cached by HuggingFace after
that). Writes two files per symbol into `--output-dir`:

- `{SYMBOL}_finbert_articles.csv` — one row per article.
- `{SYMBOL}_finbert_sentiment_daily.csv` — one row per (symbol, date):
  `finbert_compound_mean`, `finbert_positive_mean`, `finbert_negative_mean`,
  `marketaux_sentiment_mean`, `news_count`.

## Tests

```bash
pytest tests/ -v
```

Covers the pure parsing/aggregation logic (`marketaux_client._parse_articles`,
`pipeline.articles_to_frame`, `pipeline.aggregate_daily`) without needing a
live API key or a loaded FinBERT model — `tests/conftest.py` stubs
torch/transformers for this so the suite stays fast. Actually calling
marketaux or running FinBERT for real is not covered by automated tests —
that needs your real API key and a real model download, verify those by
running the pipeline itself against one symbol first.
