"""Live-bar persistence and the end-of-day reconciliation."""
import asyncio
import json
from datetime import date, datetime, time, timedelta

import pytest

from app.ingest.historical import HistoricalIngest
from app.ingest.livebars import LiveBarRecorder
from app.ingest.probe import IntervalProbe
from app.ingest.reconcile import Reconciler
from app.market.candles import Candle, CandleBuilder
from app.market.clock import MarketClock
from tests.ingest_fakes import Broker, FakeStore, bar_rows, creds

DAY = date(2026, 9, 21)                      # a Monday


class Clock:
    """A settable IST wall clock."""
    def __init__(self, at=datetime(2026, 9, 21, 10, 0, 0)):
        self.at = at

    def __call__(self):
        return self.at


class FakeFeed:
    def __init__(self):
        self.leases: dict[str, list[str]] = {}

    def watch(self, owner, keys):
        self.leases[owner] = list(keys)


class FakeResolver:
    def __init__(self, known):
        self.known = known

    async def key_for(self, symbol, exchange):
        return f"{exchange}{self.known[symbol]}" if symbol in self.known else None


class FakeDb:
    """Just enough of Database for the watch-list table."""
    def __init__(self):
        self.watchlist: list[str] = []
        self.down = False

    def execute(self, sql, params=None):
        if self.down:
            from app.db import DatabaseUnavailable
            raise DatabaseUnavailable("down")
        if sql.startswith("DELETE FROM live_watchlist"):
            self.watchlist = []
        elif sql.startswith("INSERT INTO live_watchlist"):
            self.watchlist.append(params[0])
        return 0

    def query(self, sql, params=None):
        if self.down:
            from app.db import DatabaseUnavailable
            raise DatabaseUnavailable("down")
        assert "live_watchlist" in sql
        return [{"symbol": s} for s in sorted(self.watchlist)]


def tick(price, qty, ltt, ts_key="ltt"):
    return {"ltp": price, "qty": qty, ts_key: ltt}


def make(clock=None, known=None, store=None, db=None):
    clock = clock or Clock()
    store = store or FakeStore()
    db = db or FakeDb()
    builder = CandleBuilder(clock)
    feed = FakeFeed()
    recorder = LiveBarRecorder(feed=feed, builder=builder, resolver=FakeResolver(known or {"RELIANCE": "2885", "TCS": "11536"}),
                               store=store, db=db, now=clock, flush_seconds=0.01)
    return recorder, builder, feed, store, db, clock


def feed_minutes(builder, key, start, count, clock, price=100.0):
    """Ticks that build `count` one-minute candles starting at `start`."""
    qty = 1000
    for i in range(count):
        when = start + timedelta(minutes=i)
        clock.at = when + timedelta(seconds=30)
        stamp = when.strftime("%d/%m/%Y %H:%M:%S")
        builder.on_tick(key, tick(price + i, qty, stamp), source="lane:1")
        qty += 50
        builder.on_tick(key, tick(price + i + 0.5, qty, stamp), source="lane:1")
        qty += 50


# =========================================================== builder preload

def test_preload_seeds_a_key_that_has_no_candles_and_never_overrides_live_data():
    clock = Clock()
    builder = CandleBuilder(clock)
    saved = [Candle(datetime(2026, 9, 21, 9, 16), 1, 2, 0.5, 1.5, 10, 3), Candle(datetime(2026, 9, 21, 9, 15), 1, 1, 1, 1, 5, 1)]
    assert builder.preload("NC1", saved)
    assert [c.time.minute for c in builder.minute_candles("NC1")] == [15, 16]          # sorted
    assert not builder.preload("NC1", [Candle(datetime(2026, 9, 21, 9, 17), 9, 9, 9, 9, 9, 9)])
    assert len(builder.minute_candles("NC1")) == 2
    assert not builder.preload("NC2", [])


def test_a_tick_after_a_preload_extends_the_restored_day_without_inventing_volume():
    clock = Clock(datetime(2026, 9, 21, 9, 17, 30))
    builder = CandleBuilder(clock)
    builder.preload("NC1", [Candle(datetime(2026, 9, 21, 9, 16), 100, 101, 99, 100.5, 700, 10)])
    builder.on_tick("NC1", tick(101.0, 99999, "21/09/2026 09:17:10"), source="lane:9")
    candles = builder.minute_candles("NC1")
    assert [c.time.minute for c in candles] == [16, 17]
    assert candles[0].volume == 700                       # untouched
    assert candles[1].volume == 0                         # the first tick only baselines: the day's total is not dumped in


# ================================================================= recorder

async def test_closed_and_forming_bars_are_persisted_and_only_for_recorded_symbols():
    recorder, builder, feed, store, db, clock = make()
    result = await recorder.set_symbols(["reliance", "NOPE", "RELIANCE"])
    assert result == {"recording": ["RELIANCE"], "unresolved": ["NOPE"]} and feed.leases["recorder"] == ["NC2885"]
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 9, 15), 3, clock)
    feed_minutes(builder, "NC11536", datetime(2026, 9, 21, 9, 15), 2, clock)      # not recorded
    written = await recorder.flush(include_forming=True)
    assert written == 3 and store.live_symbols(DAY) == ["RELIANCE"]
    rows = store.live_bars("RELIANCE", DAY)
    assert [r["bar_time"].minute for r in rows] == [15, 16, 17] and rows[0]["tick_count"] == 2
    assert db.watchlist == ["RELIANCE"]                    # the choice survives a restart


async def test_a_flush_with_nothing_new_writes_nothing():
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 9, 15), 2, clock)
    assert await recorder.flush(include_forming=True) == 2
    writes = store.live_writes
    assert await recorder.flush(include_forming=True) == 0 and store.live_writes == writes


async def test_the_last_bar_of_a_finished_day_is_not_rewritten_for_ever():
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 15, 28), 2, clock)
    clock.at = datetime(2026, 9, 21, 19, 0)
    await recorder.flush(include_forming=True)
    writes = store.live_writes
    for _ in range(5):
        await recorder.flush(include_forming=True)
    assert store.live_writes == writes


async def test_a_bar_that_changes_is_replaced_not_added_to():
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 9, 15), 1, clock)
    await recorder.flush(include_forming=True)
    first = store.live_bars("RELIANCE", DAY)[0]
    builder.on_tick("NC2885", tick(120, 5000, "21/09/2026 09:15:50"), source="lane:1")
    await recorder.flush(include_forming=True)
    rows = store.live_bars("RELIANCE", DAY)
    assert len(rows) == 1 and rows[0]["high"] == 120 and rows[0]["tick_count"] == first["tick_count"] + 1


async def test_a_database_outage_keeps_the_bars_and_the_next_flush_delivers_them():
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 9, 15), 2, clock)
    store.down = True
    assert await recorder.flush(include_forming=True) == 0
    assert recorder.status()["pendingBars"] == 2 and "unreachable" in recorder.status()["lastError"]
    store.down = False
    assert await recorder.flush(include_forming=True) == 2
    assert recorder.status()["pendingBars"] == 0 and recorder.status()["lastError"] is None


async def test_the_pending_queue_is_bounded():
    import app.ingest.livebars as lb
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    original = lb.MAX_PENDING
    lb.MAX_PENDING = 3
    try:
        store.down = True
        for i in range(6):
            recorder._queue("RELIANCE", Candle(datetime(2026, 9, 21, 9, 15 + i), 1, 1, 1, 1, 1, 1))
    finally:
        lb.MAX_PENDING = original
    assert recorder.status()["pendingBars"] == 3 and recorder.status()["barsDropped"] == 3


async def test_a_restart_restores_the_morning_and_the_recorded_symbols():
    recorder, builder, feed, store, db, clock = make()
    await recorder.set_symbols(["RELIANCE"])
    feed_minutes(builder, "NC2885", datetime(2026, 9, 21, 9, 15), 4, clock)
    await recorder.flush(include_forming=True)

    # a new process: empty builder, same database
    clock2 = Clock(datetime(2026, 9, 21, 9, 40))
    recorder2, builder2, feed2, _, _, _ = make(clock=clock2, store=store, db=db)
    recorder2.start()
    for _ in range(200):
        if builder2.minute_candles("NC2885"):
            break
        await asyncio.sleep(0.01)
    await recorder2.stop()
    assert recorder2.symbols() == ["RELIANCE"] and feed2.leases["recorder"] == ["NC2885"]
    assert [c.time.minute for c in builder2.minute_candles("NC2885")] == [15, 16, 17, 18]


async def test_bars_from_an_earlier_day_are_not_loaded_into_today():
    recorder, builder, feed, store, db, clock = make()
    store.live[("RELIANCE", datetime(2026, 9, 18, 9, 15))] = ("RELIANCE", datetime(2026, 9, 18, 9, 15), 1, 1, 1, 1, 1, 1)
    await recorder.set_symbols(["RELIANCE"])
    assert builder.minute_candles("NC2885") == []


async def test_the_recorder_survives_a_database_that_is_down_at_boot():
    store, db = FakeStore(), FakeDb()
    db.watchlist = ["RELIANCE"]
    db.down = True
    recorder, builder, feed, _, _, _ = make(store=store, db=db)
    recorder.start()
    await asyncio.sleep(0.05)
    assert recorder.symbols() == [] and "could not load" in recorder.status()["lastError"]
    db.down = False
    for _ in range(200):
        if recorder.symbols():
            break
        await asyncio.sleep(0.01)
    await recorder.stop()
    assert recorder.symbols() == ["RELIANCE"]


async def test_too_many_symbols_is_refused_before_anything_is_subscribed():
    from app.ingest.livebars import MAX_SYMBOLS
    recorder, _, feed, _, _, _ = make()
    with pytest.raises(ValueError, match=f"At most {MAX_SYMBOLS}"):
        await recorder.set_symbols([f"S{i}" for i in range(MAX_SYMBOLS + 1)])
    assert feed.leases == {}


async def test_recording_nothing_releases_the_lease():
    recorder, _, feed, _, db, _ = make()
    await recorder.set_symbols(["RELIANCE"])
    await recorder.set_symbols([])
    assert feed.leases["recorder"] == [] and db.watchlist == []


# ============================================================ add_symbol

async def test_add_symbol_extends_the_set_without_disturbing_what_is_already_recorded():
    recorder, _, feed, _, db, _ = make()
    await recorder.set_symbols(["RELIANCE"])
    await recorder.add_symbol("tcs")                     # lower-case, as a chart subscription would pass it
    assert recorder.symbols() == ["RELIANCE", "TCS"]
    assert set(feed.leases["recorder"]) == {"NC2885", "NC11536"}
    assert sorted(db.watchlist) == ["RELIANCE", "TCS"]


async def test_add_symbol_is_a_no_op_once_the_symbol_is_already_recorded():
    recorder, _, feed, _, db, _ = make()
    await recorder.set_symbols(["RELIANCE"])
    db.watchlist = ["poisoned: a second write would show up here"]   # set_symbols already wrote the real list
    await recorder.add_symbol("RELIANCE")
    assert recorder.symbols() == ["RELIANCE"] and db.watchlist == ["poisoned: a second write would show up here"]


async def test_add_symbol_ignores_a_symbol_the_master_does_not_resolve():
    recorder, _, feed, _, db, _ = make()
    await recorder.add_symbol("NOPE")
    assert recorder.symbols() == [] and db.watchlist == []


async def test_add_symbol_is_capped_at_the_same_limit_as_set_symbols(monkeypatch):
    import app.ingest.livebars as lb
    recorder, _, feed, _, db, _ = make(known={f"S{i}": str(i) for i in range(3)})
    monkeypatch.setattr(lb, "MAX_SYMBOLS", 2)
    await recorder.set_symbols(["S0", "S1"])
    await recorder.add_symbol("S2")
    assert recorder.symbols() == ["S0", "S1"]


async def test_add_symbol_survives_a_database_that_is_down_and_still_records_in_memory():
    db = FakeDb()
    db.down = True
    recorder, builder, feed, *_ = make(db=db)
    await recorder.add_symbol("TCS")                      # must not raise
    assert recorder.symbols() == ["TCS"] and "could not save" in recorder.last_error
    assert feed.leases["recorder"]                         # the live subscription still went ahead


async def test_add_symbol_restores_todays_bars_already_saved_for_it():
    store, db = FakeStore(), FakeDb()
    row = ("TCS", datetime(2026, 9, 21, 9, 15), 100, 101, 99, 100.5, 500, 4)
    store.live[("TCS", row[1])] = row
    recorder, builder, feed, _, _, clock = make(store=store, db=db, clock=Clock(datetime(2026, 9, 21, 9, 30)))
    await recorder.add_symbol("TCS")
    assert [c.time.strftime("%H:%M") for c in builder.minute_candles("NC11536")] == ["09:15"]


# ============================================================= reconciler

MINUTES = ["9:15:0", "9:16:0", "9:17:0"]


def live_row(symbol, minute, close, ticks=5):
    when = datetime(2026, 9, 21, 9, minute)
    return (symbol, when, close, close, close, close, 10, ticks)


def build_reconciler(broker, store=None, clock=None, usable=True, report_dir=None, scrips=None, *, interval="1minute"):
    store = store or FakeStore()
    clock = clock or Clock(datetime(2026, 9, 21, 18, 5))
    if interval:
        store.settings["interval"] = interval
    client, http = broker.client()
    probe = IntervalProbe(client, store, creds)
    ingest = HistoricalIngest(client=client, store=store, probe=probe, credentials=creds, masters=None,
                              query=lambda s: [], now=lambda: clock.at, equity_delay=0, macro_delay=0)
    scrips = scrips if scrips is not None else {"RELIANCE": "2885", "TCS": "11536", "INFY": "1594"}

    async def scrip_of(symbol):
        return scrips.get(symbol)

    market = MarketClock(clock)
    rec = Reconciler(store=store, ingest=ingest, probe=probe, clock=market, now=clock,
                     broker_usable=lambda: usable, scrip_of=scrip_of, company_id_of=lambda s: {"RELIANCE": 8}.get(s),
                     report_dir=report_dir or __import__("pathlib").Path("."), poll_seconds=0.01)
    return rec, store, http, clock


def official(closes):
    return {"data": [{"tradeDate": "21/9/2026", "tradeTime": t, "open": c, "high": c, "low": c, "close": c, "qty": 100}
                     for t, c in zip(MINUTES, closes)]}


async def test_official_bars_are_stored_compared_and_only_then_the_buffer_is_cleared():
    broker = Broker(default=lambda ex, s, i: official([100, 101, 102]))
    rec, store, http, _ = build_reconciler(broker)
    for m, c in ((15, 100), (16, 101.02), (17, 105)):            # 101.02 is inside 5bps, 105 is 300bps out
        row = live_row("RELIANCE", m, c)
        store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["status"] == "ok" and report["symbolsFetched"] == 1 and report["barsCompared"] == 3
    assert report["barsMismatched"] == 1 and report["agreementRate"] == 66.67 and report["feedCompleteness"] == 100
    bad = [p for p in report["problems"] if p["issue"] == "close_mismatch"]
    assert len(bad) == 1 and bad[0]["live"] == 105 and bad[0]["official"] == 102 and bad[0]["driftBps"] == 294
    # the OFFICIAL bars really landed in the permanent table (the old code returned a count and stored nothing)
    assert len(store.tables["reliance"]) == 3 and report["barsStored"] == 3
    assert store.owners["reliance"] == {("company_id", 8)}
    assert store.count_live_bars() == 0 and report["bufferCleared"] is True
    await http.aclose()


async def test_the_live_buffer_is_never_promoted_into_the_permanent_table():
    broker = Broker(default=lambda ex, s, i: official([100, 101, 102]))
    rec, store, http, _ = build_reconciler(broker)
    row = live_row("RELIANCE", 30, 555)                          # a minute the exchange record does not have
    store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert datetime(2026, 9, 21, 9, 30) not in store.tables["reliance"]
    assert report["extraLiveBars"] == 1 and report["barsCompared"] == 0 and report["agreementRate"] is None
    await http.aclose()


async def test_feed_completeness_says_how_many_official_minutes_the_feed_saw():
    broker = Broker(default=lambda ex, s, i: official([100, 101, 102]))
    rec, store, http, _ = build_reconciler(broker)
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row                           # the feed saw 1 of the 3 minutes
    report = await rec.run(DAY)
    assert report["feedCompleteness"] == 33.33 and report["officialBars"] == 3
    await http.aclose()


async def test_only_symbols_whose_official_data_landed_are_cleared():
    def responses(ex, scrip, interval):
        return {"2885": official([100, 101, 102]), "11536": None, "1594": {"data": []}}[scrip]
    rec, store, http, _ = build_reconciler(Broker(default=responses))
    for symbol in ("RELIANCE", "TCS", "INFY"):
        row = live_row(symbol, 15, 100)
        store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["status"] == "kept_buffer_incomplete_official_data" and report["bufferCleared"] is False
    assert store.live_symbols(DAY) == ["INFY", "TCS"]            # the failed ones keep their only copy
    assert report["symbolsCleared"] == 1 and sorted(report["symbolsKept"]) == ["INFY", "TCS"]
    assert report["symbolsMissingOfficialData"] == 1
    assert any(p["issue"] == "fetch_failed" and p["symbol"] == "TCS" for p in report["problems"])
    await http.aclose()


async def test_no_session_keeps_the_buffer_because_it_is_the_only_copy():
    broker = Broker(default=lambda *a: official([1, 2, 3]))
    rec, store, http, _ = build_reconciler(broker, usable=False)
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["status"] == "no_broker_session" and report["bufferCleared"] is False
    assert store.count_live_bars() == 1 and broker.calls == []
    await http.aclose()


async def test_no_known_interval_keeps_the_buffer():
    rec, store, http, _ = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), interval=None)
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["status"] == "no_interval_known" and store.count_live_bars() == 1
    await http.aclose()


async def test_a_dead_token_stops_the_run_and_keeps_everything():
    broker = Broker(default=lambda *a: 302)
    rec, store, http, _ = build_reconciler(broker)
    for symbol in ("RELIANCE", "TCS", "INFY"):
        row = live_row(symbol, 15, 100)
        store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["status"] == "stopped" and "Reconnect" in report["detail"] and len(broker.calls) == 1
    assert store.count_live_bars() == 3
    await http.aclose()


async def test_an_earlier_days_buffer_is_left_alone_by_todays_run():
    rec, store, http, _ = build_reconciler(Broker(default=lambda *a: official([100, 101, 102])))
    old = ("RELIANCE", datetime(2026, 9, 18, 9, 15), 1, 1, 1, 1, 1, 1)
    store.live[("RELIANCE", old[1])] = old
    report = await rec.run(DAY)
    assert report["status"] == "nothing_buffered" and store.count_live_bars() == 1        # not deleted
    await http.aclose()


async def test_a_symbol_missing_from_the_master_is_kept_and_reported():
    rec, store, http, _ = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), scrips={})
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row
    report = await rec.run(DAY)
    assert report["symbolsKept"] == ["RELIANCE"] and "not in the instrument master" in report["problems"][0]["detail"]
    await http.aclose()


# ------------------------------------------------------------- scheduling

async def test_nothing_runs_before_1800_or_on_a_weekend(tmp_path):
    rec, store, http, clock = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), report_dir=tmp_path)
    clock.at = datetime(2026, 9, 21, 17, 59)
    assert await rec.tick() is None
    clock.at = datetime(2026, 9, 19, 18, 30)                     # Saturday
    assert await rec.tick() is None
    await http.aclose()


async def test_the_run_happens_once_and_writes_a_report(tmp_path):
    broker = Broker(default=lambda *a: official([100, 101, 102]))
    rec, store, http, clock = build_reconciler(broker, report_dir=tmp_path)
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row
    report = await rec.tick()
    assert report["status"] == "ok"
    written = json.loads((tmp_path / "reconciliation" / "2026-09-21.json").read_text())
    assert written["status"] == "ok" and written["barsCompared"] == 1
    calls = len(broker.calls)
    assert await rec.tick() is None and len(broker.calls) == calls          # done for the day
    assert rec.status()["doneToday"] is True
    await http.aclose()


async def test_no_session_at_1800_retries_later_and_gives_up_before_midnight(tmp_path):
    rec, store, http, clock = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), usable=False, report_dir=tmp_path)
    row = live_row("RELIANCE", 15, 100)
    store.live[(row[0], row[1])] = row
    first = await rec.tick()
    assert first["status"] == "no_broker_session" and not (tmp_path / "reconciliation").exists()   # not final yet
    assert await rec.tick() is None                                                              # waits before retrying
    rec._next_try = 0
    clock.at = datetime(2026, 9, 21, 23, 50)
    final = await rec.tick()
    assert final["status"] == "no_broker_session"
    assert json.loads((tmp_path / "reconciliation" / "2026-09-21.json").read_text())["bufferCleared"] is False
    assert store.count_live_bars() == 1                                                          # still the only copy
    await http.aclose()


async def test_nothing_buffered_is_a_finished_day(tmp_path):
    rec, store, http, _ = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), report_dir=tmp_path)
    assert (await rec.tick())["status"] == "nothing_buffered" and rec.status()["doneToday"]
    await http.aclose()


async def test_a_holiday_is_skipped(tmp_path):
    rec, store, http, clock = build_reconciler(Broker(default=lambda *a: official([1, 2, 3])), report_dir=tmp_path)
    rec._clock.set_holidays({DAY})
    assert await rec.tick() is None
    await http.aclose()
