"""Telegram sender. HTML formatting, 4096-char chunking, never crashes the pipeline."""
from __future__ import annotations

import html
import time

import requests

import config

API = "https://api.telegram.org/bot{token}/sendMessage"
LIMIT = 4000  # Telegram's hard cap is 4096; leave headroom.

DIRECTION_MARK = {
    "bullish": "▲",   # ▲
    "bearish": "▼",   # ▼
    "mixed":   "◆",   # ◆
    "neutral": "○",   # ○
}


def esc(text) -> str:
    return html.escape(str(text or ""), quote=False)


def _direction(record: dict, score: int) -> str:
    deep = record.get("deep") or {}
    direction = deep.get("direction")
    if direction in DIRECTION_MARK:
        return direction
    if score > 0:
        return "bullish"
    if score < 0:
        return "bearish"
    return "neutral"


def format_item(ann, record: dict, score: int) -> str:
    deep = record.get("deep") or {}
    triage = record.get("triage") or {}
    direction = _direction(record, score)
    mark = DIRECTION_MARK[direction]

    lines = [
        f"{mark} <b>{esc(ann.company)}</b> <code>{esc(ann.scrip_code)}</code>",
        f"<b>{score:+d}</b> · {esc(direction)} · "
        f"{esc(deep.get('event_type') or triage.get('event_type') or ann.subcategory)}",
        "",
        esc(deep.get("summary") or triage.get("one_line") or ann.headline)[:400],
    ]

    if deep.get("why_it_matters"):
        lines += ["", f"<i>{esc(deep['why_it_matters'])[:400]}</i>"]

    nums = deep.get("key_numbers") or []
    if nums:
        lines += ["", "<b>Numbers</b>"] + [f"· {esc(n)}" for n in nums[:5]]

    meta = []
    if deep.get("expected_move"):
        meta.append(f"move {esc(deep['expected_move'])}")
    if deep.get("horizon"):
        meta.append(esc(deep["horizon"]))
    conf = deep.get("confidence", triage.get("confidence"))
    if conf not in (None, ""):
        try:
            meta.append(f"conf {float(conf):.0%}")
        except (TypeError, ValueError):
            pass
    if meta:
        lines += ["", " · ".join(meta)]

    if deep.get("counter_case"):
        lines += [f"<i>But: {esc(deep['counter_case'])[:220]}</i>"]

    read = deep.get("read_across") or []
    if read:
        lines.append(f"Read-across: {esc(', '.join(str(r) for r in read[:4]))}")

    if ann.attachment_url:
        lines.append(f'<a href="{esc(ann.attachment_url)}">Filing PDF</a>')

    return "\n".join(lines)


def build_messages(items: list[tuple], header: str) -> list[str]:
    """items: list of (ann, record, score), pre-sorted. Packs into <=4000 char messages."""
    blocks = [format_item(a, r, s) for a, r, s in items]
    messages, current = [], header

    for block in blocks:
        # A single oversized block would blow past Telegram's cap on its own.
        if len(block) > LIMIT:
            block = block[:LIMIT - 20].rsplit("\n", 1)[0] + "\n…"
        candidate = current + "\n\n" + ("—" * 12) + "\n" + block
        if len(candidate) > LIMIT:
            if current.strip():
                messages.append(current)
            current = block
        else:
            current = candidate
    if current.strip():
        messages.append(current)
    return messages


def send(text: str) -> bool:
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        print("  ! Telegram not configured; printing instead:\n")
        print(text[:1500])
        return False
    try:
        resp = requests.post(
            API.format(token=config.TELEGRAM_BOT_TOKEN),
            json={
                "chat_id": config.TELEGRAM_CHAT_ID,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=30,
        )
        if resp.status_code != 200:
            print(f"  ! Telegram error {resp.status_code}: {resp.text[:300]}")
            return False
        return True
    except requests.RequestException as exc:
        print(f"  ! Telegram send failed: {exc}")
        return False


def send_all(messages: list[str]) -> int:
    sent = 0
    for i, msg in enumerate(messages):
        if send(msg):
            sent += 1
        if i < len(messages) - 1:
            time.sleep(1.2)  # stay under Telegram's rate limit
    return sent
