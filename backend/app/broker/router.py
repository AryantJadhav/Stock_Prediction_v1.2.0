"""Decides which Sharekhan session carries which instruments.

The constraint that shapes everything: Sharekhan imposes no token or call limit,
but each API key allows only ~1000 live subscriptions. The scarce resource is
SUBSCRIPTION SLOTS, not requests -- so this splits by instrument count.

Intended split:  key 1 -> NSE equities, indices, VIX, MCX, currency;  key 2 -> BSE.

Every part of that is a PREFERENCE, not a rule. When one session is down or full
the other takes its work: a split that cannot degrade turns one broken key into a
half-broken application.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

SLOTS_PER_KEY = 1000
# Headroom kept free on each key. Filling to exactly 1000 leaves nothing for the
# instruments that arrive when a new screen opens, and a rejected subscription
# is silent -- the price simply never updates.
SAFE_FILL = 0.95
CAP = int(SLOTS_PER_KEY * SAFE_FILL)


class Lane(str, Enum):
    PRIMARY = "primary"
    SECONDARY = "secondary"


def preferred_lane(feed_key: str) -> Lane:
    """Feed keys are exchange code + scrip code: "NC2885", "BC500325"."""
    return Lane.SECONDARY if feed_key.upper().startswith("BC") else Lane.PRIMARY


@dataclass(frozen=True)
class Assignment:
    primary: list[str] = field(default_factory=list)
    secondary: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    note: str | None = None

    def summary(self) -> dict:
        out: dict = {"primary": len(self.primary), "secondary": len(self.secondary),
                     "dropped": len(self.dropped), "capacityPerKey": SLOTS_PER_KEY}
        if self.note:
            out["note"] = self.note
        return out


def assign(feed_keys: list[str], primary_usable: bool, secondary_usable: bool) -> Assignment:
    keys = [k.strip().upper() for k in feed_keys if k and k.strip()]
    if not primary_usable and not secondary_usable:
        return Assignment(dropped=keys, note="No session is connected." if keys else None)

    lanes: dict[Lane, list[str]] = {Lane.PRIMARY: [], Lane.SECONDARY: []}
    usable = {Lane.PRIMARY: primary_usable, Lane.SECONDARY: secondary_usable}
    dropped: list[str] = []
    for key in keys:
        wanted = preferred_lane(key)
        # Preferred lane first, then the other, then drop. Trying the preferred one
        # first keeps the intended split whenever possible and departs from it
        # only under pressure.
        for lane in (wanted, Lane.SECONDARY if wanted is Lane.PRIMARY else Lane.PRIMARY):
            if usable[lane] and len(lanes[lane]) < CAP:
                lanes[lane].append(key)
                break
        else:
            dropped.append(key)

    note = None
    if dropped:
        note = (f"{len(dropped)} instruments could not be subscribed: the connected session(s) are at "
                f"their subscription limit ({SLOTS_PER_KEY} per key). Watch fewer instruments, or add a key.")
    elif not secondary_usable and any(preferred_lane(k) is Lane.SECONDARY for k in keys):
        note = "Second session unavailable; BSE instruments moved to the first key."
    elif not primary_usable and lanes[Lane.SECONDARY]:
        note = "First session unavailable; its instruments moved to the second key."
    return Assignment(lanes[Lane.PRIMARY], lanes[Lane.SECONDARY], dropped, note)
