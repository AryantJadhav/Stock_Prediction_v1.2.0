"""FinBERT sentiment scoring for article text.

Uses ProsusAI/finbert (HuggingFace) -- a BERT model fine-tuned specifically on
financial text, which is why it's a better fit here than a general-purpose
sentiment model. The model is loaded once per process (lru_cache) since
loading it is the expensive part (~440MB download on first run, cached by
HuggingFace afterwards); scoring itself is fast, especially on a GPU.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "ProsusAI/finbert"
# Label order per ProsusAI/finbert's own config.json id2label mapping.
LABELS = ("positive", "negative", "neutral")

NEUTRAL_DEFAULT = {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "compound": 0.0}


@lru_cache(maxsize=1)
def _load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


def score_texts(texts: list[str], batch_size: int = 16) -> list[dict[str, float]]:
    """Returns one {"positive", "negative", "neutral", "compound"} dict per
    input text, in the same order as `texts`. "compound" = positive - negative,
    a single signed score in [-1, 1] convenient for use as a model feature.

    Empty/whitespace-only strings (e.g. an article with no snippet at all)
    are never sent through the model -- they get NEUTRAL_DEFAULT instead, so
    a bad/missing article can't silently produce a meaningless score.
    """
    if not texts:
        return []
    tokenizer, model, device = _load_model()
    results: list[dict[str, float] | None] = [None] * len(texts)
    scoreable_indices = [i for i, t in enumerate(texts) if t and t.strip()]

    for start in range(0, len(scoreable_indices), batch_size):
        batch_indices = scoreable_indices[start:start + batch_size]
        batch_texts = [texts[i] for i in batch_indices]
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        for idx, prob in zip(batch_indices, probs):
            scores = dict(zip(LABELS, prob))
            scores["compound"] = scores["positive"] - scores["negative"]
            results[idx] = scores

    return [r if r is not None else dict(NEUTRAL_DEFAULT) for r in results]
