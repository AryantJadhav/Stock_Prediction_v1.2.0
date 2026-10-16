"""FinBERT (Araci 2019; ProsusAI/finbert) features for announcement texts.

For each text: FinBERT's own sentiment probabilities (positive, negative, neutral) and the
768-number summary of the text ([CLS] vector of the last layer). FinBERT itself is not
trained here; the heads in heads.py / ppo.py learn on top of these features.

Many announcements share the same text (boilerplate), so each distinct text is run once;
results are cached on disk keyed by the text's hash.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from branch_e.settings import ARTIFACTS, HF_CACHE, SETTINGS, Settings

LABELS = ("positive", "negative", "neutral")      # ProsusAI/finbert's label order
CACHE = ARTIFACTS / "finbert"


def text_hash(texts: pd.Series) -> pd.Series:
    return texts.map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16])


def _load_model(s: Settings, device):
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(s.finbert)
    model = AutoModelForSequenceClassification.from_pretrained(s.finbert).to(device).eval()
    labels = tuple(model.config.id2label[i].lower() for i in range(model.config.num_labels))
    if labels != LABELS:
        raise ValueError(f"unexpected FinBERT label order {labels}")
    return tok, model


def embed(texts: list[str], s: Settings = SETTINGS, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(probabilities [n, 3], cls vectors [n, 768] float16) for a list of texts."""
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok, model = _load_model(s, dev)
    order = np.argsort([len(t) for t in texts])          # similar lengths per batch = less padding
    probs = np.zeros((len(texts), 3), np.float32)
    cls = np.zeros((len(texts), model.config.hidden_size), np.float16)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(texts), s.batch_size):
            idx = order[i:i + s.batch_size]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=s.max_tokens, return_tensors="pt").to(dev)
            out = model(**enc, output_hidden_states=True)
            probs[idx] = out.logits.float().softmax(-1).cpu().numpy()
            cls[idx] = out.hidden_states[-1][:, 0, :].float().cpu().numpy().astype(np.float16)
    return probs, cls


def features_for(texts: pd.Series, s: Settings = SETTINGS, cache: Path = CACHE,
                 log=print) -> tuple[np.ndarray, np.ndarray]:
    """Features aligned to `texts`, computing only texts not already cached."""
    cache.mkdir(parents=True, exist_ok=True)
    keys = text_hash(texts)
    store = cache / "features.npz"
    known: dict[str, int] = {}
    if store.exists():
        # Read everything and close the file: on Windows an open .npz cannot be replaced below.
        with np.load(store, allow_pickle=False) as z:
            old_keys, old_p, old_c = z["keys"].copy(), z["probs"].copy(), z["cls"].copy()
        known = {k: i for i, k in enumerate(old_keys)}
    else:
        old_keys, old_p, old_c = np.array([], dtype="<U16"), np.zeros((0, 3), np.float32), np.zeros((0, 768), np.float16)
    new = pd.Series(texts.values, index=keys.values)
    new = new[~new.index.duplicated()]
    new = new[~new.index.isin(list(known))]
    if len(new):
        log(f"FinBERT: {len(new):,} new distinct texts ({len(known):,} cached)")
        p, c = embed(list(new.values), s)
        old_keys = np.concatenate([old_keys, new.index.to_numpy(dtype="<U16")])
        old_p, old_c = np.vstack([old_p, p]), np.vstack([old_c, c])
        tmp = cache / "features.tmp.npz"
        np.savez(tmp, keys=old_keys, probs=old_p, cls=old_c)
        os.replace(tmp, store)
        known = {k: i for i, k in enumerate(old_keys)}
    rows = keys.map(known).to_numpy()
    return old_p[rows], old_c[rows]
