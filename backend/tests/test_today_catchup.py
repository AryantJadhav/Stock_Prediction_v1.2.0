"""TodayCatchup: filling the gap between market open and whenever this process started watching a
symbol, from Sharekhan's own trailing intraday window -- not from local live ticks, which cannot
possibly cover time before the process existed. Covers both a symbol never tracked at all today and
one this process has been partially building from live ticks for hours already (the common real
case: the backend started well after 09:15)."""
from datetime import datetime, timedelta, timezone

import pytest

from app.broker.session import BrokerSession
from app.market.candles import Candle, CandleBuilder
from app.market.catchup import TodayCatchup
from tests.ingest_fakes import Broker, FakeStore, bar_rows

NOW = datetime(2026, 9, 22, 14, 35, 0)


def usable_session() -> BrokerSession:
    session = BrokerSession("primary", clock=lambda: NOW)
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token="TOKEN", issued_at=NOW)
    return session


def build(responses=None, default=None, store=None, session=None, builder=None, clock=lambda: NOW):
    broker = Broker(responses=responses, default=default)
    client, http = broker.client()
    catchup = TodayCatchup(client=client, session=session or usable_session(), store=store or FakeStore(),
                           builder=builder or CandleBuilder(clock), now=clock)
    return catchup, broker, http


async def test_fills_today_from_the_historical_window_when_nothing_is_tracked_yet():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(
        default=lambda ex, s, i: {"data": bar_rows("22/9/2026", ["9:15:0", "9:16:0", "9:17:0"])},
        store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    candles = builder.minute_candles("NC2885")
    assert [c.time.strftime("%H:%M") for c in candles] == ["09:15", "09:16", "09:17"]
    assert broker.calls == [("NC", "2885", "1minute")]
    await http.aclose()


async def test_extends_a_partially_tracked_key_with_only_the_missing_morning():
    # The realistic case: this process started at 13:32, so live ticks already cover 13:32 onward.
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    builder.preload("NC2885", [Candle(datetime(2026, 9, 22, 13, 32), 50, 50, 50, 50, 9, 9)])
    catchup, broker, http = build(
        default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0", "9:16:0", "13:32:0"], base=10)},
        store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    candles = builder.minute_candles("NC2885")
    assert [c.time.strftime("%H:%M") for c in candles] == ["09:15", "09:16", "13:32"]
    # the live-tracked 13:32 bar (close 50) is untouched by the fetched one for the same minute (close 10.2)
    assert candles[-1].close == 50 and candles[-1].ticks == 9
    await http.aclose()


async def test_only_bars_before_the_earliest_tracked_candle_are_merged_not_before_the_latest():
    # With several live candles already tracked, a fetched bar that falls BETWEEN them (e.g. one the
    # live feed already covered) must be dropped, not merged just because it predates the newest one.
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    builder.preload("NC2885", [
        Candle(datetime(2026, 9, 22, 13, 32), 50, 50, 50, 50, 9, 9),
        Candle(datetime(2026, 9, 22, 13, 33), 51, 51, 51, 51, 9, 9),
        Candle(datetime(2026, 9, 22, 13, 34), 52, 52, 52, 52, 9, 9),
    ])
    catchup, broker, http = build(
        default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0", "13:33:0"], base=10)},  # 13:33 already live
        store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    candles = builder.minute_candles("NC2885")
    assert [c.time.strftime("%H:%M") for c in candles] == ["09:15", "13:32", "13:33", "13:34"]
    assert candles[2].close == 51                 # the live 13:33 bar, untouched by the fetched one
    await http.aclose()


async def test_skips_the_network_call_when_the_earliest_tracked_candle_already_covers_the_open():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    builder.preload("NC2885", [Candle(datetime(2026, 9, 22, 9, 15), 1, 1, 1, 1, 1, 1)])
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    assert broker.calls == []      # nothing missing before the open: no reason to ask
    await http.aclose()


async def test_only_todays_bars_from_the_trailing_window_are_kept_older_days_are_mysqls_job():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(
        default=lambda *a: {"data": bar_rows("21/9/2026", ["15:0:0"]) + bar_rows("22/9/2026", ["9:15:0", "9:16:0"])},
        store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    candles = builder.minute_candles("NC2885")
    assert [c.time.date().isoformat() for c in candles] == ["2026-09-22", "2026-09-22"]
    await http.aclose()


async def test_does_nothing_without_a_live_broker_session():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    session = BrokerSession("primary")   # never configured: no api key, no token
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=store, session=session, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    assert builder.minute_candles("NC2885") == [] and broker.calls == []
    await http.aclose()


async def test_a_missing_session_is_retried_later_rather_than_cached_as_a_permanent_no(monkeypatch):
    # Someone browsing before connecting their broker should not be locked out of catch-up for the
    # rest of the day the moment they connect: only an actual attempted fetch is cached per day.
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    session = BrokerSession("primary", clock=lambda: NOW)   # not connected yet
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=store, session=session, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    assert broker.calls == []
    session.configure("KEY", "S" * 32)                                   # connects broker mid-session
    session.restore(api_key=None, secret_key=None, access_token="TOKEN", issued_at=NOW)
    await catchup.ensure("NC2885", "NC", "2885")
    assert len(broker.calls) == 1 and builder.minute_candles("NC2885")
    await http.aclose()


async def test_a_missing_session_is_checked_before_the_store_is_even_asked_for_the_interval():
    # The session check is a plain attribute read; the interval needs a thread-pool DB round trip.
    # Checking the cheap one first means a signed-out screen never pays for the second.
    class PoisonedStore(FakeStore):
        def stored_interval(self):
            raise AssertionError("the interval should never be looked up without a live session")

    session = BrokerSession("primary")   # never configured
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=PoisonedStore(), session=session, builder=CandleBuilder(lambda: NOW))
    await catchup.ensure("NC2885", "NC", "2885")   # must not raise
    await http.aclose()


async def test_a_stale_token_is_checked_before_any_request_is_sent():
    class PoisonedStore(FakeStore):
        def stored_interval(self):
            raise AssertionError("the interval should never be looked up without a usable token")

    session = BrokerSession("primary", clock=lambda: NOW.replace(tzinfo=timezone.utc))
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token="OLD",
                    issued_at=(NOW - timedelta(days=2)).replace(tzinfo=timezone.utc))
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=PoisonedStore(), session=session, builder=CandleBuilder(lambda: NOW))
    await catchup.ensure("NC2885", "NC", "2885")   # must not raise
    await http.aclose()


async def test_does_nothing_when_no_interval_has_been_discovered_yet():
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])}, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    assert builder.minute_candles("NC2885") == [] and broker.calls == []
    await http.aclose()


async def test_a_failed_fetch_never_raises_and_leaves_the_builder_empty():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: 302, store=store, builder=builder)   # token rejected
    await catchup.ensure("NC2885", "NC", "2885")   # must not raise
    assert builder.minute_candles("NC2885") == []
    await http.aclose()


async def test_an_empty_or_unusable_response_leaves_the_builder_empty():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: None, store=store, builder=builder)   # empty body
    await catchup.ensure("NC2885", "NC", "2885")
    assert builder.minute_candles("NC2885") == []
    await http.aclose()


async def test_is_attempted_at_most_once_per_key_per_day_even_if_it_found_nothing():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: None, store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    await catchup.ensure("NC2885", "NC", "2885")
    assert len(broker.calls) == 1
    await http.aclose()


async def test_a_fresh_day_is_tried_again_even_if_yesterday_found_nothing():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: None, store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    catchup._tried["NC2885"] = NOW.date().replace(day=NOW.day - 1)   # simulate "that was yesterday's attempt"
    await catchup.ensure("NC2885", "NC", "2885")
    assert len(broker.calls) == 2
    await http.aclose()


async def test_a_day_where_the_open_was_already_covered_is_not_retried_either():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    builder.preload("NC2885", [Candle(datetime(2026, 9, 22, 9, 15), 1, 1, 1, 1, 1, 1)])
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    await catchup.ensure("NC2885", "NC", "2885")
    assert broker.calls == [] and catchup._tried["NC2885"] == NOW.date()
    await http.aclose()


async def test_different_keys_are_independent():
    store = FakeStore()
    store.settings["interval"] = "1minute"
    builder = CandleBuilder(lambda: NOW)
    catchup, broker, http = build(default=lambda *a: {"data": bar_rows("22/9/2026", ["9:15:0"])},
                                  store=store, builder=builder)
    await catchup.ensure("NC2885", "NC", "2885")
    await catchup.ensure("NC11536", "NC", "11536")
    assert builder.minute_candles("NC2885") and builder.minute_candles("NC11536")
    assert broker.calls == [("NC", "2885", "1minute"), ("NC", "11536", "1minute")]
    await http.aclose()
