"""Turning Sharekhan stream frames into keyed ticks.

Every frame is an envelope, not a bare tick:

    {"data": <tick or [ticks]>, "message": "feed", "status": 100}

`message` is also "connect" / "subscribe" for handshake acknowledgements whose
`data` is a plain string. Reading fields off the OUTER object finds nothing, so
ticks arrive, are counted, and are silently discarded -- which presents as
"connected, waiting for ticks" while the market is open and data is flowing.
The first frame after subscribing carries a snapshot of every instrument at
once (a list); later frames are single ticks.

Field meanings confirmed against real captured ticks:
  * `close` is the PREVIOUS day's close, not the current price. Proof from a
    sample: ltp 1033.2, close 1082, perChange -4.51 and (1033.2-1082)/1082 = -4.51%.
    Treating it as the price would make every day's change read as zero.
  * `qty` is cumulative day volume.
  * identity is exchangeCode + scripCode ("NC" + 1594 -> "NC1594"), which is
    exactly the key form used to subscribe.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def unwrap(message: Any) -> list[dict[str, Any]]:
    """The ticks inside a frame; empty for handshake acks and anything else."""
    if isinstance(message, list):
        return [item for item in message if isinstance(item, dict)]
    if not isinstance(message, dict):
        return []
    data = message.get("data")
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        return [data]
    return []


def _text(node: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = node.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _number(node: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = node.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def normalise(tick: dict[str, Any], received_at: datetime | None = None) -> tuple[str, dict[str, Any]] | None:
    """(feed key, row) for a tick, or None when it cannot be keyed.

    The whole raw payload is kept and the well-known values are added alongside,
    so one look at a real tick is enough to correct a mapping.
    """
    exchange = _text(tick, "exchangeCode", "exchange")
    scrip = tick.get("scripCode")
    if exchange is None or scrip is None or str(scrip).strip() == "":
        return None
    key = f"{exchange}{str(scrip).strip()}".upper()

    row = dict(tick)
    ltp = _number(tick, "ltp", "lastTradedPrice", "lastPrice")
    if ltp is not None:
        row["ltp"] = ltp
    previous = _number(tick, "close")
    if previous is not None:
        row["previousClose"] = previous
    volume = _number(tick, "qty")
    if volume is not None:
        row["volume"] = volume
    row["receivedAt"] = (received_at or datetime.now(timezone.utc)).isoformat()
    return key, row
