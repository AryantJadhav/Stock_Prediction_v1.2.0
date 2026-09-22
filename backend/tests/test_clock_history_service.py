import re
from datetime import date, datetime, timedelta

import pytest

from app.db import DatabaseUnavailable, TableMissing
from app.market.candles import Candle, CandleBuilder
from app.market.clock import BEFORE_OPEN, CLOSED, CLOSING, HOLIDAY, OPEN, MarketClock
from app.market.history import MAX_ROWS, HistoryReader, table_for
from app.market.service import CandleService

MON = datetime(2026, 9, 21)


def hm(h, m, s=0, day=MON):
    return day.replace(hour=h, minute=m, second=s)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class FakeDb:
    """Records SQL and serves canned rows (newest first, as the real query returns them)."""

    def __init__(self, rows=None, error=None):
        self.rows, self.error, self.calls = rows or [], error, []

    def query(self, sql, params=None):
        self.calls.append((sql, list(params or [])))
        if self.error:
            raise self.error
        rows = list(self.rows)
        if "LIMIT" in sql and params:
            rows = rows[:params[-1]]                     # honour LIMIT like the real database
        return rows

    def execute(self, sql, params=None):
        self.calls.append((sql, list(params or [])))
        if self.error:
            raise self.error
        return 0


# ==================================================================== clock

@pytest.mark.parametrize("moment,state", [
    (hm(9, 14, 59), BEFORE_OPEN), (hm(9, 15), OPEN), (hm(15, 29, 59), OPEN),
    (hm(15, 30), CLOSING), (hm(15, 39, 59), CLOSING), (hm(15, 40), CLOSED), (hm(23, 0), CLOSED),
    (hm(11, 0, day=datetime(2026, 9, 26)), HOLIDAY), (hm(11, 0, day=datetime(2026, 9, 27)), HOLIDAY),
])
def test_market_states(moment, state):
    assert MarketClock(Clock(moment)).state_at(moment) == state


def test_holidays_come_from_the_table_and_override_a_weekday():
    clock = MarketClock(Clock(hm(11, 0)))
    assert clock.state() == OPEN
    clock.set_holidays({date(2026, 9, 21)})
    assert clock.state() == HOLIDAY and not clock.use_live_data() and not clock.is_open()


def test_live_data_is_the_right_source_while_open_and_while_closing():
    now = Clock(hm(10, 0))
    clock = MarketClock(now)
    assert clock.use_live_data() and clock.is_open()
    now.now = hm(15, 35)
    assert clock.use_live_data() and not clock.is_open()          # closing: bars still finalising
    now.now = hm(16, 0)
    assert not clock.use_live_data()


def test_minutes_remaining():
    now = Clock(hm(15, 0))
    clock = MarketClock(now)
    assert clock.minutes_remaining() == 30
    now.now = hm(15, 29, 30)
    assert clock.minutes_remaining() == 0
    now.now = hm(8, 0)
    assert clock.minutes_remaining() == 0                          # not trading yet


@pytest.mark.parametrize("now,minutes,expected", [
    (hm(10, 7), 15, hm(10, 0)),          # 10:00-10:15 is still forming
    (hm(10, 15), 15, hm(10, 15)),
    (hm(9, 10), 15, hm(9, 15)),          # before the open: clamp to the open
    (hm(16, 0), 15, hm(15, 30)),         # after the close: the session's end
    (hm(12, 0), 60, hm(11, 15)),         # hourly bars are anchored to 09:15
    (hm(9, 16), 1, hm(9, 16)),
])
def test_last_completed_bar(now, minutes, expected):
    assert MarketClock(Clock(now)).last_completed_bar(minutes) == expected


def test_previous_trading_day_skips_weekends_and_holidays():
    clock = MarketClock(Clock(MON))
    assert clock.previous_trading_day(date(2026, 9, 21)) == date(2026, 9, 18)      # Monday -> Friday
    clock.set_holidays({date(2026, 9, 18)})
    assert clock.previous_trading_day(date(2026, 9, 21)) == date(2026, 9, 17)


def test_describe():
    described = MarketClock(Clock(hm(10, 0))).describe()
    assert described["state"] == OPEN and described["tradingDay"] and described["useLiveData"]
    assert described["minutesRemaining"] == 330 and described["now"] == "2026-09-21T10:00:00"


async def test_holidays_are_loaded_from_the_database_once_a_day():
    db = FakeDb([{"holiday_date": date(2026, 10, 2)}, {"holiday_date": "not a date"}])
    clock = MarketClock(Clock(hm(10, 0)), db)
    await clock.refresh_holidays()
    await clock.refresh_holidays()
    assert clock.describe()["holidaysLoaded"] == 1 and not clock.is_trading_day(date(2026, 10, 2))
    assert sum("CREATE TABLE" in sql for sql, _ in db.calls) == 1 and len(db.calls) == 2, "loaded once, not per call"
    await clock.refresh_holidays(force=True)
    assert len(db.calls) == 4


async def test_a_database_outage_keeps_the_last_known_holidays_and_never_raises():
    db = FakeDb([{"holiday_date": date(2026, 10, 2)}])
    clock = MarketClock(Clock(hm(10, 0)), db)
    await clock.refresh_holidays()
    db.error = DatabaseUnavailable("down")
    await clock.refresh_holidays(force=True)
    assert not clock.is_trading_day(date(2026, 10, 2)), "the market must not suddenly look open on a holiday"
    assert clock.state() == OPEN, "and must not look permanently shut either"


async def test_no_database_at_all_is_fine():
    clock = MarketClock(Clock(hm(10, 0)), None)
    await clock.refresh_holidays()
    assert clock.state() == OPEN


async def test_a_failed_load_is_retried_rather_than_remembered():
    db = FakeDb(error=DatabaseUnavailable("down"))
    clock = MarketClock(Clock(hm(10, 0)), db, retry_seconds=0)
    await clock.refresh_holidays()
    db.error = None
    db.rows = [{"holiday_date": date(2026, 10, 2)}]
    await clock.refresh_holidays()
    assert not clock.is_trading_day(date(2026, 10, 2))


async def test_a_down_database_is_not_hammered_every_poll():
    """The hub polls once a second; each failed attempt holds a worker thread for its connect timeout."""
    db = FakeDb(error=DatabaseUnavailable("down"))
    clock = MarketClock(Clock(hm(10, 0)), db, retry_seconds=60)
    for _ in range(25):
        await clock.refresh_holidays()
    assert len(db.calls) == 1, "one attempt, then a pause"
    await clock.refresh_holidays(force=True)
    assert len(db.calls) == 2, "but an explicit reload still goes through"


async def test_overlapping_loads_are_not_started():
    import asyncio
    release = asyncio.Event()

    class Slow(FakeDb):
        def query(self, sql, params=None):
            return super().query(sql, params)

    db = Slow([{"holiday_date": date(2026, 10, 2)}])
    clock = MarketClock(Clock(hm(10, 0)), db)
    clock._loading = True                                   # a load is already in flight
    await clock.refresh_holidays()
    assert db.calls == [] and not release.is_set()


# =============================================================== table names

@pytest.mark.parametrize("symbol,table", [
    ("RELIANCE", "reliance"), ("M&M", "mm"), ("BAJAJ-AUTO", "bajajauto"), ("J&KBANK", "jkbank"),
    ("M_M", "m_m"), ("360ONE", "360one"), ("", ""),
])
def test_table_names_mirror_the_ingestions_rule(symbol, table):
    assert table_for(symbol) == table


@pytest.mark.parametrize("hostile", ["x`; DROP TABLE company; --", "a b", "../../etc", "x'y", "é", "a" * 200,
                                     "reliance` UNION SELECT password FROM users --"])
def test_a_hostile_symbol_can_never_change_the_statement(hostile):
    name = table_for(hostile)
    assert re.fullmatch(r"[a-z0-9_]*", name) and len(name) <= 64


# ================================================================= history

def minute_rows(start, count, base=100.0, volume=10):
    """`count` consecutive 1-minute rows from `start`, NEWEST FIRST like the real query."""
    rows = []
    for i in range(count):
        p = base + i * 0.1
        rows.append({"date": start + timedelta(minutes=i), "open": p, "high": p + 0.5, "low": p - 0.5,
                     "close": p + 0.2, "volume": volume})
    return list(reversed(rows))


async def test_the_query_uses_a_normalised_backticked_table_and_reads_newest_first():
    db = FakeDb(minute_rows(hm(9, 15), 30))
    await HistoryReader(db).candles("M&M", "15m", 2)
    sql, params = db.calls[0]
    assert "FROM `mm`" in sql and "ORDER BY `date` DESC LIMIT %s" in sql and "WHERE" not in sql
    assert params == [(2 + 1) * 15]


async def test_a_hostile_symbol_never_reaches_the_sql():
    db = FakeDb()
    await HistoryReader(db).candles("x`; DROP TABLE company; --", "1m", 5)
    sql, params = db.calls[0]
    assert sql == ("SELECT `date`, `open`, `high`, `low`, `close`, `volume` FROM `xdroptablecompany` "
                   "ORDER BY `date` DESC LIMIT %s")
    assert params == [6]


async def test_a_symbol_that_normalises_to_nothing_reads_nothing():
    db = FakeDb()
    candles, note = await HistoryReader(db).candles("!!!", "1m", 5)
    assert candles == [] and db.calls == [] and "No stored history" in note


async def test_rows_are_aggregated_to_the_timeframe_oldest_first():
    db = FakeDb(minute_rows(hm(9, 15), 30, volume=10))
    candles, note = await HistoryReader(db).candles("TCS", "15m", 10)
    assert note is None and [c.time for c in candles] == [hm(9, 15), hm(9, 30)]
    first = candles[0]
    assert first.open == 100.0 and first.volume == 150 and first.high == pytest.approx(100.0 + 14 * 0.1 + 0.5)
    assert first.low == pytest.approx(99.5) and first.close == pytest.approx(100.0 + 14 * 0.1 + 0.2)


async def test_the_limit_keeps_the_newest_bars():
    db = FakeDb(minute_rows(hm(9, 15), 60))
    candles, _ = await HistoryReader(db).candles("TCS", "15m", 2)
    assert [c.time for c in candles] == [hm(9, 45), hm(10, 0)]


async def test_null_volume_is_zero():
    rows = minute_rows(hm(9, 15), 3)
    rows[0]["volume"] = None
    candles, _ = await HistoryReader(FakeDb(rows)).candles("TCS", "1m", 5)
    assert candles[-1].volume == 0


async def test_when_the_read_is_cut_by_row_count_the_oldest_bar_is_dropped_as_possibly_partial():
    reader = HistoryReader(FakeDb())
    wanted = reader.rows_needed("15m", 2)
    rows = minute_rows(hm(9, 30), wanted)                    # exactly as many rows as asked for: the cut may split a bar
    rows[-1]["date"] = hm(9, 40)                             # oldest row lands mid-bar
    candles, _ = await HistoryReader(FakeDb(rows)).candles("TCS", "15m", 2)
    assert all(c.time >= hm(9, 45) for c in candles)


async def test_before_restricts_the_window():
    db = FakeDb(minute_rows(hm(9, 15), 5))
    await HistoryReader(db).candles("TCS", "1m", 5, before=hm(10, 0))
    sql, params = db.calls[0]
    assert "WHERE `date` < %s" in sql and params[0] == hm(10, 0)


async def test_a_symbol_with_no_table_is_no_data_not_an_error():
    candles, note = await HistoryReader(FakeDb(error=TableMissing("gone"))).candles("NEWLISTING", "1m", 5)
    assert candles == [] and note == "No stored history for NEWLISTING."


async def test_a_database_outage_is_a_note_not_an_exception():
    candles, note = await HistoryReader(FakeDb(error=DatabaseUnavailable("down"))).candles("TCS", "1m", 5)
    assert candles == [] and "unavailable" in note and "down" in note


async def test_an_empty_table_is_no_data():
    candles, note = await HistoryReader(FakeDb([])).candles("TCS", "1m", 5)
    assert candles == [] and "No stored history" in note


def test_row_budget_scales_with_the_timeframe_and_is_capped():
    reader = HistoryReader(FakeDb())
    assert reader.rows_needed("1m", 300) == 301 and reader.rows_needed("15m", 100) == 101 * 15
    assert reader.rows_needed("1d", 250) == 251 * 375 and reader.rows_needed("1d", 1500) == MAX_ROWS


# ================================================================== service

def live_builder(now):
    clock = Clock(now)
    b = CandleBuilder(clock)
    return b, clock


def feed(b, key, prints):
    """prints: [(time, price, cumulative_qty)]; the first is the baseline."""
    for when, price, qty in prints:
        b.on_tick(key, {"ltp": price, "qty": qty, "ltt": when.strftime("%d/%m/%Y %H:%M:%S")}, "p:1")


async def test_history_and_live_are_joined_at_the_day_boundary():
    yesterday = hm(9, 15, day=MON - timedelta(days=3))
    reader = HistoryReader(FakeDb(minute_rows(yesterday, 30)))
    b, clock = live_builder(hm(9, 16, 5))
    feed(b, "NC1", [(hm(9, 15, 2), 101.0, 1000), (hm(9, 15, 30), 102.0, 1100)])
    result = await CandleService(b, reader).candles("TCS", "NC1", "15m", 10)
    assert [c.time for c in result.candles] == [yesterday, yesterday + timedelta(minutes=15), hm(9, 15)]
    assert result.sources == {"database": 2, "live": 1} and result.note is None


async def test_a_finished_bar_prefers_the_official_stored_one():
    today = minute_rows(hm(9, 15), 15, base=200.0)
    b, clock = live_builder(hm(9, 40))                          # the 09:15-09:30 bar has finished
    feed(b, "NC1", [(hm(9, 15, 2), 101.0, 1000), (hm(9, 15, 30), 102.0, 1100)])
    result = await CandleService(b, HistoryReader(FakeDb(today))).candles("TCS", "NC1", "15m", 10)
    assert len(result.candles) == 1 and result.candles[0].open == 200.0          # stored (200.x), not live (101)
    assert result.sources == {"database": 1, "live": 0}


async def test_the_bar_still_forming_comes_from_live_ticks():
    partial = minute_rows(hm(9, 15), 5, base=200.0)             # stored data covers only the start of the bar
    b, clock = live_builder(hm(9, 20))                          # 09:15-09:30 has NOT finished
    feed(b, "NC1", [(hm(9, 19, 2), 101.0, 1000), (hm(9, 19, 30), 102.0, 1100)])
    result = await CandleService(b, HistoryReader(FakeDb(partial))).candles("TCS", "NC1", "15m", 10)
    assert result.candles[0].open == 101.0 and result.sources == {"database": 0, "live": 1}


async def test_stored_only_and_live_only_and_neither():
    b, _ = live_builder(hm(10, 0))
    stored = await CandleService(b, HistoryReader(FakeDb(minute_rows(hm(9, 15, day=MON - timedelta(days=1)), 20)))
                                 ).candles("TCS", "", "5m", 10)
    assert stored.sources == {"database": 4, "live": 0}
    b2, _ = live_builder(hm(9, 17))
    feed(b2, "NC1", [(hm(9, 16, 2), 1.0, 10), (hm(9, 16, 30), 2.0, 20)])
    only_live = await CandleService(b2, HistoryReader(FakeDb(error=TableMissing("x")))).candles("TCS", "NC1", "1m", 10)
    assert only_live.sources == {"database": 0, "live": 1} and only_live.note is None
    nothing = await CandleService(b, HistoryReader(FakeDb(error=TableMissing("x")))).candles("TCS", "NC9", "1m", 10)
    assert nothing.candles == [] and "No stored history" in nothing.note


async def test_the_limit_applies_after_merging_and_bars_are_in_time_order():
    reader = HistoryReader(FakeDb(minute_rows(hm(9, 15, day=MON - timedelta(days=1)), 375)))
    b, _ = live_builder(hm(9, 30))
    feed(b, "NC1", [(hm(9, 15, 2), 1.0, 10), (hm(9, 16, 30), 2.0, 20)])
    result = await CandleService(b, reader).candles("TCS", "NC1", "1h", 3)
    times = [c.time for c in result.candles]
    assert len(times) == 3 and times == sorted(times) and times[-1].date() == MON.date()
