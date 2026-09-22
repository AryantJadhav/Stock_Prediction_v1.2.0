import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.broker.tick import normalise
from app.market.candles import Candle, CandleBuilder, aggregate
from app.market.timeframes import TIMEFRAMES, bucket_start

TICKS = json.loads((Path(__file__).parent / "fixtures" / "live_ticks.json").read_text())
DAY = datetime(2026, 9, 21)     # a Monday


def hm(h, m, s=0, day=DAY):
    return day.replace(hour=h, minute=m, second=s)


def stamp(moment: datetime) -> str:
    return moment.strftime("%d/%m/%Y %H:%M:%S")


def tick(ltp, qty, when: datetime, **extra):
    return {"ltp": ltp, "qty": qty, "ltt": stamp(when), **extra}


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def builder(now=None):
    clock = Clock(now or hm(10, 0, 30))
    closed = []
    return CandleBuilder(clock, on_close=lambda key, c: closed.append((key, c))), clock, closed


# ------------------------------------------------------------- building a bar

def test_a_fresh_first_tick_starts_a_bar_with_unknown_volume_recorded_as_zero():
    b, _, _ = builder()
    result = b.on_tick("NC1", tick(100, 1000, hm(10, 0, 10)), "p:1")
    bar = result.updated
    assert (bar.time, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.ticks) == (hm(10, 0), 100, 100, 100, 100, 0, 1)
    assert result.closed == []


def test_prints_update_high_low_close_and_add_only_the_volume_increase():
    b, _, _ = builder()
    b.on_tick("NC1", tick(100, 1000, hm(10, 0, 10)), "p:1")
    b.on_tick("NC1", tick(103, 1300, hm(10, 0, 20)), "p:1")
    bar = b.on_tick("NC1", tick(99, 1450, hm(10, 0, 25)), "p:1").updated
    bar = b.on_tick("NC1", tick(101, 1500, hm(10, 0, 29)), "p:1").updated
    assert (bar.open, bar.high, bar.low, bar.close) == (100, 103, 99, 101)
    assert bar.volume == 500, "the day's cumulative 1500 minus the baseline 1000 -- NOT 1500"
    assert bar.ticks == 4


def test_a_depth_only_tick_is_not_a_trade():
    """The order book changes far more often than trades happen."""
    b, _, _ = builder()
    b.on_tick("NC1", tick(100, 1000, hm(10, 0, 10)), "p:1")
    b.on_tick("NC1", tick(101, 1100, hm(10, 0, 15)), "p:1")
    before = b.minute_candles("NC1")[0]
    for _ in range(50):                                          # same cumulative volume: bid/offer moved only
        r = b.on_tick("NC1", tick(101, 1100, hm(10, 0, 16), bidPrice=100.9), "p:1")
        assert r.updated is None
    assert b.minute_candles("NC1")[0] == before and b.stats["depth_only"] == 50


def test_a_new_minute_closes_the_previous_bar_and_reports_its_final_state():
    b, _, closed = builder()
    b.on_tick("NC1", tick(100, 1000, hm(10, 0, 10)), "p:1")
    b.on_tick("NC1", tick(102, 1200, hm(10, 0, 50)), "p:1")
    r = b.on_tick("NC1", tick(101, 1250, hm(10, 1, 5)), "p:1")
    assert len(r.closed) == 1 and (r.closed[0].time, r.closed[0].close, r.closed[0].volume) == (hm(10, 0), 102, 200)
    assert r.updated.time == hm(10, 1) and r.updated.open == 101 and r.updated.volume == 50
    assert [(k, c.time) for k, c in closed] == [("NC1", hm(10, 0))]


def test_bars_are_placed_by_exchange_time_not_arrival_time():
    b, clock, _ = builder(hm(10, 5, 0))                          # the packet arrives at 10:05...
    b.on_tick("NC1", tick(100, 1000, hm(10, 4, 58)), "p:1")
    r = b.on_tick("NC1", tick(101, 1100, hm(10, 4, 59)), "p:1")  # ...but the trade happened at 10:04:59
    assert r.updated.time == hm(10, 4)


def test_a_missing_exchange_time_falls_back_to_the_local_clock():
    b, _, _ = builder(hm(10, 7, 30))
    b.on_tick("NC1", {"ltp": 100, "qty": 10}, "p:1")
    bar = b.on_tick("NC1", {"ltp": 101, "qty": 20}, "p:1").updated
    assert bar.time == hm(10, 7) and bar.volume == 10


def test_last_updated_time_is_used_when_ltt_is_absent():
    b, _, _ = builder()
    b.on_tick("NC1", {"ltp": 100, "qty": 10, "lastUpdatedTime": stamp(hm(10, 0, 5))}, "p:1")
    assert b.minute_candles("NC1")[0].time == hm(10, 0)


# ------------------------------------------------------------- the snapshot

def test_a_stale_snapshot_creates_no_bar():
    """The first tick after subscribing replays the LAST state, possibly hours old."""
    b, _, _ = builder(hm(14, 30))
    for t in TICKS:
        key, row = normalise(t)
        assert b.on_tick(key, row, "p:1").updated is None
    assert b.tracked() and all(b.minute_candles(k) == [] for k in b.tracked())
    distinct = {normalise(t)[0] for t in TICKS}                  # 8 ticks, but only 5 instruments
    assert b.stats["stale_baselines"] == len(distinct) == 5


def test_a_fresh_snapshot_of_real_ticks_starts_a_bar_in_the_right_minute_without_inventing_volume():
    b, _, _ = builder(datetime(2026, 9, 9, 14, 5, 30))           # real ticks are stamped 09/09/2026 14:05
    for t in TICKS:
        key, row = normalise(t)
        b.on_tick(key, row, "p:1")
    for key in b.tracked():
        (bar,) = b.minute_candles(key)
        assert bar.time == datetime(2026, 9, 9, 14, 5) and bar.volume == 0 and bar.open == bar.close


def test_reconnecting_does_not_dump_the_volume_missed_while_disconnected_into_one_bar():
    b, clock, _ = builder()
    b.on_tick("NC1", tick(100, 1000, hm(10, 0, 5)), "p:1")
    b.on_tick("NC1", tick(101, 1100, hm(10, 0, 10)), "p:1")
    clock.now = hm(10, 0, 50)
    r = b.on_tick("NC1", tick(105, 51_100, hm(10, 0, 49)), "p:2")     # new connection: 50,000 traded meanwhile
    bar = r.updated
    assert bar.volume == 100, "unknown volume is left out, not attributed to one bar"
    assert bar.close == 105 and bar.high == 105, "but a FRESH price still moves the bar"
    after = b.on_tick("NC1", tick(106, 51_150, hm(10, 0, 55)), "p:2").updated
    assert after.volume == 150, "and counting resumes from the new baseline"


def test_moving_to_the_other_lane_also_rebaselines():
    b, _, _ = builder()
    b.on_tick("BC1", tick(100, 5000, hm(10, 0, 5)), "secondary:1")
    r = b.on_tick("BC1", tick(100, 9000, hm(10, 0, 10)), "primary:1")
    assert r.updated.volume == 0


# ---------------------------------------------------------- what is ignored

@pytest.mark.parametrize("when", [hm(9, 10), hm(9, 14, 59), hm(15, 30), hm(15, 35), hm(18, 15)])
def test_prints_outside_continuous_trading_are_ignored_and_counted(when):
    b, clock, _ = builder(when)
    b.on_tick("NC1", tick(100, 1000, when), "p:1")
    r = b.on_tick("NC1", tick(101, 1100, when), "p:1")
    assert r.updated is None and b.minute_candles("NC1") == [] and b.stats["off_session"] >= 1


def test_a_late_print_older_than_the_bar_being_built_is_dropped_and_counted():
    b, _, _ = builder(hm(10, 2, 30))
    b.on_tick("NC1", tick(100, 1000, hm(10, 2, 5)), "p:1")
    b.on_tick("NC1", tick(101, 1100, hm(10, 2, 10)), "p:1")
    before = b.minute_candles("NC1")
    r = b.on_tick("NC1", tick(50, 1200, hm(10, 1, 59)), "p:1")
    assert r.updated is None and b.minute_candles("NC1") == before and b.stats["late"] == 1


@pytest.mark.parametrize("bad", [None, 0, -5, "n/a", "", True])
def test_unusable_prices_are_ignored(bad):
    b, _, _ = builder()
    assert b.on_tick("NC1", {"ltp": bad, "qty": 10, "ltt": stamp(hm(10, 0, 5))}, "p:1").updated is None
    assert b.tracked() == []


def test_a_cumulative_counter_reset_is_a_new_baseline_never_negative_volume():
    b, _, _ = builder()
    b.on_tick("NC1", tick(100, 5000, hm(10, 0, 5)), "p:1")
    b.on_tick("NC1", tick(101, 5100, hm(10, 0, 10)), "p:1")
    r = b.on_tick("NC1", tick(102, 40, hm(10, 0, 20)), "p:1")
    assert r.updated.volume == 100 and r.updated.close == 102
    assert b.on_tick("NC1", tick(103, 90, hm(10, 0, 25)), "p:1").updated.volume == 150


# ------------------------------------------------- instruments without volume

def test_indices_have_no_volume_so_a_changed_price_is_the_print():
    b, _, _ = builder()
    b.on_tick("NC26000", {"ltp": 24000, "ltt": stamp(hm(10, 0, 5))}, "p:1")
    r = b.on_tick("NC26000", {"ltp": 24010, "ltt": stamp(hm(10, 0, 8))}, "p:1")
    assert r.updated.close == 24010 and r.updated.volume == 0
    same = b.on_tick("NC26000", {"ltp": 24010, "ltt": stamp(hm(10, 0, 8))}, "p:1")
    assert same.updated is None                                   # nothing changed: not a print
    assert b.on_tick("NC26000", {"ltp": 23990, "ltt": stamp(hm(10, 0, 9))}, "p:1").updated.low == 23990


# ------------------------------------------------------------------- days

def test_a_new_trading_day_finishes_the_old_one_and_restarts_volume_from_zero():
    b, clock, closed = builder(hm(15, 29, 40))
    b.on_tick("NC1", tick(100, 9000, hm(15, 29, 5)), "p:1")
    b.on_tick("NC1", tick(101, 9500, hm(15, 29, 30)), "p:1")
    tomorrow = DAY + timedelta(days=1)
    clock.now = hm(9, 16, 10, tomorrow)
    r = b.on_tick("NC1", tick(103, 800, hm(9, 16, 5, tomorrow)), "p:1")
    assert [c.time for _, c in closed] == [hm(15, 29)], "yesterday's last bar was closed out"
    assert [c.time for c in b.minute_candles("NC1")] == [hm(9, 16, day=tomorrow)]
    assert r.updated.volume == 0                                   # first tick of the day is a baseline
    assert b.on_tick("NC1", tick(104, 900, hm(9, 16, 20, tomorrow)), "p:1").updated.volume == 100


# --------------------------------------------------------- robustness / API

def test_a_failing_close_listener_never_breaks_the_tick_path():
    def boom(key, candle):
        raise RuntimeError("listener bug")
    clock = Clock(hm(10, 1, 30))
    b = CandleBuilder(clock, on_close=boom)
    b.on_tick("NC1", tick(100, 10, hm(10, 0, 5)), "p:1")
    b.on_tick("NC1", tick(101, 20, hm(10, 0, 6)), "p:1")
    assert b.on_tick("NC1", tick(102, 30, hm(10, 1, 5)), "p:1").updated.time == hm(10, 1)


def test_returned_candles_are_copies():
    b, _, _ = builder()
    b.on_tick("NC1", tick(100, 10, hm(10, 0, 5)), "p:1")
    b.on_tick("NC1", tick(101, 20, hm(10, 0, 6)), "p:1")
    b.minute_candles("NC1")[0].close = 999
    b.candles("NC1", "5m")[0].high = 999
    assert b.minute_candles("NC1")[0].close == 101 and b.forming("NC1", "1m").high == 101


def test_keys_are_independent_and_can_be_forgotten():
    b, _, _ = builder()
    for key, price in (("NC1", 100), ("NC2", 200)):
        b.on_tick(key, tick(price, 10, hm(10, 0, 5)), "p:1")
        b.on_tick(key, tick(price + 1, 20, hm(10, 0, 6)), "p:1")
    assert b.forming("NC1", "1m").close == 101 and b.forming("NC2", "1m").close == 201
    b.forget("NC1")
    assert b.tracked() == ["NC2"] and b.candles("NC1", "1m") == [] and b.forming("NC1", "5m") is None


def test_is_closed_follows_the_clock():
    b, clock, _ = builder(hm(10, 0, 30))
    b.on_tick("NC1", tick(100, 10, hm(10, 0, 5)), "p:1")
    bar = b.on_tick("NC1", tick(101, 20, hm(10, 0, 6)), "p:1").updated
    assert not b.is_closed(bar, "1m") and not b.is_closed(bar, "5m")
    clock.now = hm(10, 1, 0)
    assert b.is_closed(bar, "1m") and not b.is_closed(bar, "5m")
    clock.now = hm(10, 5, 0)
    assert b.is_closed(bar, "5m")


# --------------------------------------------- aggregation is exact (property)

def brute_force(prints, label):
    """OHLCV per bucket straight from the raw prints, sharing no code with the builder."""
    out = {}
    for when, price, volume in prints:
        start = bucket_start(when, label)
        if start not in out:
            out[start] = [price, price, price, price, volume]
        else:
            bar = out[start]
            bar[1], bar[2], bar[3] = max(bar[1], price), min(bar[2], price), price
            bar[4] += volume
    return out


@pytest.mark.parametrize("seed", range(12))
def test_every_timeframe_equals_a_direct_computation_from_the_raw_prints(seed):
    rng = random.Random(seed)
    b, clock, _ = builder(hm(9, 15, 1))                          # the baseline below is FRESH (a stale one is refused)
    when, price, qty = hm(9, 15), 500.0, 10_000
    b.on_tick("NC1", tick(price, qty, when), "p:1")             # the baseline: a price-only print
    clock.now = when + timedelta(seconds=1)
    prints = [(when, price, 0.0)]
    while True:
        when += timedelta(seconds=rng.choice([1, 1, 2, 5, 30, 61, 180]))
        if when >= hm(15, 30):
            break
        price = round(max(1.0, price + rng.uniform(-2, 2)), 2)
        volume = rng.choice([0, 1, 5, 100, 2500])               # 0 == book moved, nothing traded
        qty += volume
        clock.now = when + timedelta(seconds=1)
        b.on_tick("NC1", tick(price, qty, when), "p:1")
        if volume:
            prints.append((when, price, float(volume)))
    assert len(prints) > 20
    for label in TIMEFRAMES:
        expected = brute_force(prints, label)
        got = {c.time: (c.open, c.high, c.low, c.close, c.volume) for c in b.candles("NC1", label)}
        assert got == {start: tuple(bar) for start, bar in expected.items()}, label
    # Conservation: the bars hold exactly what traded after the baseline -- never the day's cumulative total.
    traded = sum(v for _, _, v in prints)
    for label in TIMEFRAMES:
        assert sum(c.volume for c in b.candles("NC1", label)) == traded


@pytest.mark.parametrize("seed", range(6))
def test_aggregating_bars_is_associative_across_timeframes(seed):
    """15m built from 5m built from 1m == 15m built straight from 1m."""
    rng = random.Random(seed)
    minute, price = [], 100.0
    for m in range(375):
        o = price
        price = round(price + rng.uniform(-1, 1), 2)
        minute.append(Candle(hm(9, 15) + timedelta(minutes=m), o, max(o, price) + 0.3, min(o, price) - 0.3,
                             price, rng.randint(0, 900), rng.randint(1, 20)))
    direct = aggregate(minute, "15m")
    via_5 = aggregate(aggregate(minute, "5m"), "15m")
    assert direct == via_5
    assert [c.time for c in aggregate(minute, "1d")] == [datetime(2026, 9, 21)]
    day = aggregate(minute, "1d")[0]
    assert (day.open, day.close) == (minute[0].open, minute[-1].close)
    assert day.high == max(c.high for c in minute) and day.low == min(c.low for c in minute)
    assert day.volume == sum(c.volume for c in minute) and day.ticks == sum(c.ticks for c in minute)


def test_aggregate_skips_candles_outside_the_session():
    stray = [Candle(hm(9, 5), 1, 1, 1, 1), Candle(hm(9, 15), 2, 2, 2, 2), Candle(hm(15, 30), 3, 3, 3, 3)]
    assert [c.open for c in aggregate(stray, "5m")] == [2]


def test_candle_serialisation_shape():
    c = Candle(hm(9, 15), 100.123456, 101, 99.5, 100.5, 1234.4, 7)
    d = c.as_dict()
    assert d["iso"] == "2026-09-21T09:15" and d["open"] == 100.1235 and d["volume"] == 1234 and d["ticks"] == 7
    assert isinstance(d["time"], int) and "closed" not in d
    assert c.as_dict(closed=True)["closed"] is True
    json.dumps(d, allow_nan=False)
