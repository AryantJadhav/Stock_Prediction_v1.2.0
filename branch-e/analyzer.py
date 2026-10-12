"""Gemini client: batched triage over everything, deep analysis on the survivors.

Provider notes
--------------
This used to run on Anthropic. Two things changed in the port:

  * No assistant prefill. Anthropic lets you seed the reply with "[" to suppress
    preamble; Gemini has no equivalent. Instead we ask for
    response_mime_type="application/json", which is a hard guarantee rather than
    a nudge, so the fence-stripping in _parse_json is now just a safety net.
  * Different error taxonomy. Gemini raises ClientError with an HTTP code rather
    than typed AuthenticationError/PermissionDeniedError classes, so the
    fail-fast logic inspects the code instead of the exception type.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types
from tenacity import (
    RetryError,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

import config
import prompts
from bse_scraper import Announcement, fetch_pdf_text

_client: genai.Client | None = None
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


class AuthFailure(RuntimeError):
    """Raised once, to abort the whole run instead of failing item by item."""


def client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _unwrap(exc: Exception) -> Exception:
    """Dig the real error out of tenacity's RetryError wrapper.

    Without this, every exhausted retry reports as a bare
    `RetryError[<Future ... raised ClientError>]`, which says nothing about
    whether it was a quota problem, a bad model name, or a safety block.
    """
    if isinstance(exc, RetryError) and exc.last_attempt.failed:
        return exc.last_attempt.exception() or exc
    return exc


def _describe(exc: Exception) -> str:
    """Human-readable one-liner, including the HTTP status when there is one."""
    inner = _unwrap(exc)
    code = getattr(inner, "code", None) or getattr(inner, "status_code", None)
    text = str(inner).strip() or type(inner).__name__
    hint = ""
    if code == 429:
        hint = "  <- rate limit or quota exhausted for this model"
    elif code in (401, 403):
        hint = "  <- key rejected or no access to this model"
    elif code == 404:
        hint = "  <- model name not found for your API version"
    return f"[{code or type(inner).__name__}] {text[:300]}{hint}"


def _is_fatal(exc: Exception) -> bool:
    """Errors that will never succeed on a retry: bad key, no access, bad request.

    Retrying these just multiplies the wait before the real problem surfaces.
    Gemini reports them as ClientError with an HTTP status, so match on the code
    and fall back to matching the message for SDK versions that differ.
    """
    inner = _unwrap(exc)
    code = getattr(inner, "code", None) or getattr(inner, "status_code", None)
    if code in (400, 401, 403, 404):
        return True
    text = str(inner).lower()
    return any(marker in text for marker in (
        "api key not valid", "api_key_invalid", "permission denied",
        "unauthenticated", "invalid_argument", "not found for api version",
    ))


def _dump_failure(text: str, tag: str) -> str:
    """Persist an unparseable payload so it can actually be inspected."""
    out_dir = config.STATE_DIR / "failed_json"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{tag}_{int(time.time() * 1000)}.json"
    try:
        path.write_text(text, encoding="utf-8")
        return path.name
    except OSError:
        return "(could not write)"


def _parse_json(text: str, tag: str = "unknown", reason: str = ""):
    """response_mime_type should make this trivial, but recover anyway."""
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue

    # Show the TAIL, not the head. A payload cut off by the token limit looks
    # perfectly healthy at the start and stops mid-token at the end - printing the
    # first 400 characters hides exactly the evidence that identifies the cause.
    saved = _dump_failure(text, tag)
    raise ValueError(
        f"unparseable JSON: {len(text)} chars, finish_reason={reason or '?'}, "
        f"saved to .state/failed_json/{saved}\n"
        f"      tail: ...{text[-220:]!r}"
    )


@retry(
    stop=stop_after_attempt(4),
    # Free-tier quotas reset per minute, so the old 30s ceiling gave up just before
    # the window rolled over. Waiting past 60s converts many 429s into successes.
    wait=wait_exponential(multiplier=3, min=5, max=70),
    retry=retry_if_exception(lambda exc: not _is_fatal(exc)),
)
def _call(model: str, system: str, user: str, max_tokens: int) -> tuple[str, str]:
    """Returns (text, finish_reason). The reason is needed to explain parse failures."""
    resp = client().models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            # Gemini 3 models spend output tokens on internal reasoning before the
            # visible answer, so this ceiling has to be well above the JSON size.
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        ),
    )
    candidates = getattr(resp, "candidates", None) or []
    reason = str(getattr(candidates[0], "finish_reason", "") or "") if candidates else ""

    text = (resp.text or "").strip()
    if not text:
        # Usually a safety block, or the whole budget spent thinking.
        raise RuntimeError(f"empty response from {model} (finish_reason={reason or '?'})")

    # A truncated reply is still valid text, so it reaches _parse_json and fails
    # there with a confusing "could not parse JSON". Catch it here where the cause
    # is knowable: the model ran out of output budget mid-object.
    if "MAX_TOKENS" in reason.upper():
        raise RuntimeError(
            f"{model} hit max_output_tokens={max_tokens} and was cut off mid-JSON. "
            f"Raise the limit for this stage."
        )
    return text, reason


def _null_triage(ann: Announcement) -> dict:
    """No score, explicitly. impact_score is None - NOT 0.

    A 0 means "the model read this and judged it irrelevant". An unscored item was
    never read. Conflating the two hides failures, so downstream code must treat
    None as unknown.
    """
    return {
        "impact_score": None,
        "confidence": 0.0,
        "materiality": "unknown",
        "event_type": "unscored",
        "one_line": ann.headline[:140],
        "needs_detail": True,
        "_unscored": True,
    }


def _triage_batch(batch: list[Announcement], label: str) -> dict[str, dict]:
    """One triage call. Matches results by echoed id ONLY - never by position.

    Positional matching used to be the fallback here, but if the model drops or
    reorders a single item then every subsequent announcement in the batch is
    assigned another company's score. A silent wrong answer is worse than a gap,
    so unmatched items come back unscored.
    """
    user = prompts.build_triage_user([(a.news_id, a.text_for_llm) for a in batch])
    try:
        raw, reason = _call(config.TRIAGE_MODEL, prompts.TRIAGE_SYSTEM, user,
                            max_tokens=8000)
        parsed = _parse_json(raw, tag=f"triage_{label.replace('/', '-').replace(' ', '')}",
                             reason=reason)
    except Exception as exc:
        if _is_fatal(exc):
            raise AuthFailure(_describe(exc)) from exc
        print(f"  ! triage {label} failed: {_describe(exc)}")
        parsed = []

    if not isinstance(parsed, list):
        parsed = [parsed] if isinstance(parsed, dict) else []

    by_id = {
        str(item.get("id")): item
        for item in parsed
        if isinstance(item, dict) and item.get("id") not in (None, "")
    }

    out: dict[str, dict] = {}
    for ann in batch:
        item = by_id.get(ann.news_id)
        if isinstance(item, dict) and item.get("impact_score") is not None:
            out[ann.news_id] = item
        else:
            out[ann.news_id] = _null_triage(ann)
    return out


def triage(anns: list[Announcement], verbose: bool = True) -> dict[str, dict]:
    """Score every announcement cheaply. Returns {news_id: triage_dict}."""
    results: dict[str, dict] = {}
    batch_size = max(1, config.TRIAGE_BATCH_SIZE)
    n_batches = (len(anns) + batch_size - 1) // batch_size

    for start in range(0, len(anns), batch_size):
        batch = anns[start:start + batch_size]
        results.update(_triage_batch(batch, f"batch {start // batch_size + 1}/{n_batches}"))
        if verbose:
            print(f"  triaged {min(start + batch_size, len(anns))}/{len(anns)}")

    # Retry stragglers one at a time. Triage is the cheap model, so a singleton
    # retry costs almost nothing and recovers most id-mangling and truncation.
    retry_items = [a for a in anns if results[a.news_id].get("_unscored")]
    # If almost everything came back unmatched the API itself is down, and singleton
    # retries would just burn several minutes failing one at a time. Bail instead.
    if retry_items and len(retry_items) > max(20, len(anns) // 2):
        print(f"  ! {len(retry_items)}/{len(anns)} unmatched - triage looks broken, "
              f"skipping retries.")
    elif retry_items:
        if verbose:
            print(f"  {len(retry_items)} unmatched; retrying individually...")
        for ann in retry_items:
            results.update(_triage_batch([ann], f"retry {ann.scrip_code}"))

    still_unscored = [a for a in anns if results[a.news_id].get("_unscored")]
    if still_unscored:
        print(f"  ! {len(still_unscored)} announcement(s) could not be triaged; "
              f"left unscored rather than guessed:")
        for ann in still_unscored[:10]:
            print(f"      [{ann.scrip_code}] {ann.company[:40]}")

    return results


def deep_analyse(ann: Announcement, verbose: bool = True) -> dict:
    """Full analysis of one announcement, with the PDF pulled in if available."""
    pdf_text = ""
    if config.FETCH_PDF and ann.attachment_url:
        pdf_text = fetch_pdf_text(ann.attachment_url, config.CACHE_DIR, config.PDF_MAX_CHARS)

    user = prompts.build_deep_user(ann, pdf_text)
    try:
        # Generous: Gemini 3 spends output tokens thinking before the visible JSON,
        # and a dense results PDF produces a long key_numbers list.
        raw, reason = _call(config.DEEP_MODEL, prompts.DEEP_SYSTEM, user,
                            max_tokens=16000)
        out = _parse_json(raw, tag=f"deep_{ann.scrip_code}", reason=reason)
    except Exception as exc:
        if _is_fatal(exc):
            raise AuthFailure(_describe(exc)) from exc
        if verbose:
            print(f"  ! deep analysis failed for {ann.scrip_code}: {_describe(exc)}")
        return {}

    if not isinstance(out, dict):
        return {}
    out["_pdf_chars"] = len(pdf_text)
    return out


def analyse_all(anns: list[Announcement], verbose: bool = True) -> dict[str, dict]:
    """Triage everything, escalate the ones that clear the bar. Returns merged records."""
    if not anns:
        return {}

    if verbose:
        print(f"\nTriaging {len(anns)} announcements with {config.TRIAGE_MODEL}...")
    triaged = triage(anns, verbose)

    def _score(ann: Announcement):
        raw = (triaged.get(ann.news_id) or {}).get("impact_score")
        if raw is None:
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    # Unscored items (score None) are deliberately NOT escalated: a triage outage
    # would otherwise dump the whole day onto the expensive model. They are printed
    # by triage() so the gap is visible rather than silent.
    escalate = [a for a in anns
                if _score(a) is not None and abs(_score(a)) >= config.DEEP_MIN_SCORE]

    # Collapse per company BEFORE spending on deep analysis. BSE files one event
    # several times - results, board-meeting outcome, the PDF re-filed under another
    # category - and analysing each separately produced five near-identical Styrenix
    # notes in one run. Keep the highest-scoring filing per scrip; the rest keep
    # their triage score and still reach the sheet.
    if config.ONE_ALERT_PER_COMPANY and escalate:
        strongest: dict[str, Announcement] = {}
        for ann in sorted(escalate, key=lambda a: -abs(_score(a) or 0)):
            strongest.setdefault(ann.scrip_code, ann)
        if len(strongest) < len(escalate):
            if verbose:
                print(f"  {len(escalate)} candidates -> {len(strongest)} after collapsing "
                      f"repeat filings by the same company.")
            escalate = [a for a in anns if a is strongest.get(a.scrip_code)]

    merged: dict[str, dict] = {
        ann.news_id: {"triage": triaged.get(ann.news_id, {}), "deep": {}} for ann in anns
    }
    if not escalate:
        if verbose:
            print(f"Nothing cleared the triage bar (|score| >= {config.DEEP_MIN_SCORE}).")
        return merged

    workers = max(1, min(config.DEEP_CONCURRENCY, len(escalate)))
    if verbose:
        print(f"{len(escalate)} cleared the triage bar (|score| >= {config.DEEP_MIN_SCORE}); "
              f"running {config.DEEP_MODEL} on those, {workers} at a time.")

    # Each deep call is an independent network round-trip plus a PDF download, so
    # this is embarrassingly parallel. Serial execution was the dominant cost of a
    # run. The client is thread-safe; results are collected in the main thread and
    # keyed by id, so completion order does not matter.
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(deep_analyse, ann, verbose): ann for ann in escalate}
        for fut in as_completed(futures):
            ann = futures[fut]
            try:
                merged[ann.news_id]["deep"] = fut.result() or {}
            except AuthFailure:
                for pending in futures:
                    pending.cancel()
                raise
            except Exception as exc:
                print(f"  ! deep analysis crashed for {ann.scrip_code}: {exc}")
                merged[ann.news_id]["deep"] = {}
            done += 1
            if verbose:
                print(f"  [{done}/{len(escalate)}] {ann.company[:40]}")

    return merged


def is_unscored(record: dict) -> bool:
    """True when nothing actually read this announcement."""
    if record.get("deep"):
        return False
    return bool((record.get("triage") or {}).get("_unscored"))


def final_score(record: dict) -> int:
    """Deep score wins when present, otherwise fall back to triage."""
    deep = record.get("deep") or {}
    if deep.get("impact_score") is not None:
        try:
            return int(deep["impact_score"])
        except (TypeError, ValueError):
            pass
    try:
        return int((record.get("triage") or {}).get("impact_score") or 0)
    except (TypeError, ValueError):
        return 0
