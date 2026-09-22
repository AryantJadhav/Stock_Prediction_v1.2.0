from datetime import date, datetime, timedelta, timezone

import pytest

from app.market.timeframes import (DAILY, INTRADAY, TIMEFRAMES, bucket_end, bucket_start, chart_time,
                                   in_session, is_timeframe, minutes_of, now_ist, parse_exchange_time)

D = date(2026, 9, 21)


def at(h, m, s=0):
    return datetime(2026, 9, 21, h, m, s)


@pytest.mark.parametrize("label", list(INTRADAY))
def test_the_first_bar_of_the_day_starts_at_the_open_not_the_clock_hour(label):
    assert bucket_start(at(9, 15), label) == at(9, 15)
    assert bucket_start(at(9, 15, 59), label) == at(9, 15)


@pytest.mark.parametrize("label,moment,expected", [
    ("3m", at(9, 17, 59), at(9, 15)), ("3m", at(9, 18), at(9, 18)),
    ("5m", at(9, 19, 59), at(9, 15)), ("5m", at(9, 20), at(9, 20)),
    ("15m", at(9, 29, 59), at(9, 15)), ("15m", at(9, 30), at(9, 30)),
    ("30m", at(9, 44, 59), at(9, 15)), ("30m", at(9, 45), at(9, 45)),
    ("45m", at(9, 59, 59), at(9, 15)), ("45m", at(10, 0), at(10, 0)), ("45m", at(10, 44, 59), at(10, 0)),
    ("1h", at(10, 14, 59), at(9, 15)), ("1h", at(10, 15), at(10, 15)),
])
def test_bars_are_anchored_to_the_session_open(label, moment, expected):
    assert bucket_start(moment, label) == expected


@pytest.mark.parametrize("label,start", [("15m", at(15, 15)), ("45m", at(15, 15)), ("1h", at(15, 15))])
def test_the_last_bar_of_the_day_can_be_partial_and_is_cut_at_the_close(label, start):
    assert bucket_start(at(15, 29, 59), label) == start
    assert bucket_end(start, label) == at(15, 30)          # 15 minutes, not the nominal 45 / 60


def test_daily_is_one_bar_per_date():
    assert bucket_start(at(9, 15), DAILY) == bucket_start(at(15, 29), DAILY) == datetime(2026, 9, 21)
    assert bucket_end(datetime(2026, 9, 21), DAILY) == at(15, 30)


@pytest.mark.parametrize("moment", [at(0, 0), at(9, 0), at(9, 14, 59), at(15, 30), at(15, 35), at(23, 59)])
@pytest.mark.parametrize("label", TIMEFRAMES)
def test_outside_the_continuous_session_has_no_bar(moment, label):
    """Pre-open and the close auction are excluded: they are not continuous trading."""
    assert bucket_start(moment, label) is None and not in_session(moment)


@pytest.mark.parametrize("label", TIMEFRAMES)
def test_every_minute_of_the_session_lands_in_exactly_one_contiguous_bucket(label):
    starts, previous = [], None
    for minute in range(375):
        moment = at(9, 15) + timedelta(minutes=minute)
        start = bucket_start(moment, label)
        assert start is not None and start <= moment < bucket_end(start, label)
        if start != previous:
            starts.append(start)
            previous = start
    assert len(starts) == len(set(starts)), "a bucket must not reappear later in the day"
    for earlier, later in zip(starts, starts[1:]):
        assert bucket_end(earlier, label) == later, "buckets must tile the session with no gap or overlap"
    assert bucket_end(starts[-1], label) == at(15, 30)


def test_bucket_counts():
    counts = {label: len({bucket_start(at(9, 15) + timedelta(minutes=m), label) for m in range(375)})
              for label in TIMEFRAMES}
    assert counts == {"1m": 375, "3m": 125, "5m": 75, "15m": 25, "30m": 13, "45m": 9, "1h": 7, "1d": 1}


def test_chart_time_makes_the_axis_read_india_wall_clock_time():
    stamp = chart_time(at(9, 15))
    assert datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d %H:%M") == "2026-09-21 09:15"
    assert chart_time(at(9, 16)) - chart_time(at(9, 15)) == 60


def test_exchange_timestamps_are_read_day_first():
    assert parse_exchange_time("09/09/2026 14:05:12") == datetime(2026, 9, 9, 14, 5, 12)
    # The bug that misdated ~40% of the historical rows read this month-first (3 December).
    assert parse_exchange_time("12/03/2026 09:30:00") == datetime(2026, 3, 12, 9, 30)
    assert parse_exchange_time(" 21/09/2026 10:00:00 ") == datetime(2026, 9, 21, 10, 0)


@pytest.mark.parametrize("bad", [None, 5, "", "garbage", "2026-09-21 10:00:00", "31/02/2026 10:00:00", "21/09/2026"])
def test_unparseable_exchange_times_are_none(bad):
    assert parse_exchange_time(bad) is None


def test_labels():
    assert TIMEFRAMES == ("1m", "3m", "5m", "15m", "30m", "45m", "1h", "1d")
    assert all(is_timeframe(t) for t in TIMEFRAMES) and not is_timeframe("2m") and not is_timeframe("")
    assert minutes_of("15m") == 15 and minutes_of("1h") == 60 and minutes_of("1d") == 375


def test_now_ist_is_naive_and_five_and_a_half_hours_ahead_of_utc():
    now = now_ist()
    assert now.tzinfo is None
    utc = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs((now - utc) - timedelta(hours=5, minutes=30)) < timedelta(seconds=5)
