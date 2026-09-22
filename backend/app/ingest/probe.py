"""Works out which interval string Sharekhan accepts for minute bars, and remembers it.

Sharekhan documents exactly one interval value ("daily") and nothing about
intraday. Rather than hard-code a guess that silently returns nothing, the
candidates are tried against one liquid instrument and the first that returns
bars with a real time of day is stored in `app_settings`, so the daily download
is one button press and re-probing only happens when asked.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from typing import Any, Callable

from ..broker.client import Credentials, SharekhanClient
from ..errors import AppError
from .bars import Sample, sample
from .store import MarketStore

# The endpoint rejects unknown values with HTTP 400 "Invalid Chart Period", which
# makes probing cheap and unambiguous. Spellings used across Indian broker APIs
# plus the plain-word forms Sharekhan's own "daily" example suggests.
CANDIDATES = ("1minute", "minute", "1min", "1m", "one_minute", "oneminute", "intraday", "1", "60",
              "1MIN", "1MINUTE", "MINUTE", "I1", "5minute", "5min")

# Known-good value from the vendor SDK's example. Probed first as a CONTROL: if even
# this fails, the problem is the session or entitlement, not the interval spelling,
# and reporting "no valid interval" would send the user hunting in the wrong place.
CONTROL = "daily"
PROBE_SCRIP = "2885"        # RELIANCE on NSE cash: always liquid


@dataclass(frozen=True)
class Attempt:
    interval: str
    bars: int
    intraday: bool
    first: str | None
    last: str | None
    error: str | None

    @staticmethod
    def of(interval: str, found: Sample, error: str | None = None) -> "Attempt":
        return Attempt(interval, found.bars, found.intraday, found.first, found.last, error)


@dataclass(frozen=True)
class ProbeResult:
    chosen: str | None
    attempts: list[Attempt]
    warning: str | None

    def as_dict(self) -> dict[str, Any]:
        return {"chosen": self.chosen, "attempts": [asdict(a) for a in self.attempts], "warning": self.warning}


class IntervalProbe:
    def __init__(self, client: SharekhanClient, store: MarketStore, credentials: Callable[[], Credentials]):
        self._client, self._store, self._credentials = client, store, credentials

    async def stored(self) -> str | None:
        try:
            return await asyncio.to_thread(self._store.stored_interval)
        except Exception:  # noqa: BLE001 - an unreadable setting means "not established yet"
            return None

    async def _fetch(self, interval: str) -> Sample:
        return sample(await self._client.historical("NC", PROBE_SCRIP, interval, self._credentials()))

    async def probe(self) -> ProbeResult:
        attempts: list[Attempt] = []
        try:
            control = await self._fetch(CONTROL)
            attempts.append(Attempt.of(CONTROL, control))
        except AppError as error:
            if error.code == "broker_token_rejected" or error.status == 428:
                raise                                   # a session problem, not an interval problem
            control = Sample(0, False, None, None)
            attempts.append(Attempt(CONTROL, 0, False, None, None, error.message))
        if control.bars == 0:
            return ProbeResult(None, attempts,
                               "Even 'daily' returned nothing, so this is not about the interval value. Check that "
                               "the Sharekhan session is live and that the account has historical data access.")

        for candidate in CANDIDATES:
            try:
                found = await self._fetch(candidate)
                attempts.append(Attempt.of(candidate, found))
            except AppError as error:
                if error.code == "broker_token_rejected":
                    raise
                attempts.append(Attempt(candidate, 0, False, None, None, error.message))
                continue
            if found.bars > 0 and found.intraday:
                try:
                    await asyncio.to_thread(self._store.remember_interval, candidate)
                except Exception as error:  # noqa: BLE001
                    return ProbeResult(candidate, attempts, f"Found '{candidate}' but could not save it: {error}")
                return ProbeResult(candidate, attempts, None)
        return ProbeResult(None, attempts,
                           f"'daily' works ({control.bars} bars) but no candidate returned bars with a time of day, "
                           "so nothing here is truly intraday. Either this account has no intraday entitlement, or "
                           "Sharekhan uses a spelling not in the candidate list. The attempt list shows exactly "
                           "what each returned.")
