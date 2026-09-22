"""The pure rules of step 5: reading Sharekhan bars, choosing futures contracts,
classifying the universe. No database and no network."""
from datetime import date, datetime

import pytest

from app.ingest.bars import BarParseError, Bar, parse_bars, plausible, sample
from app.ingest.macro import discover, indices, near_month
from app.ingest.store import macro_table_for, safe_table
from app.ingest.universe import classify, scan


def row(date_, time_="09:15:00", o=100, h=101, l=99, c=100.5, qty=1000):
    return {"tradeDate": date_, "tradeTime": time_, "open": o, "high": h, "low": l, "close": c, "qty": qty}


# ================================================================== bars

def test_dates_are_read_day_first_and_unpadded():
    # 12/3/2026 is 12 March. Reading it month-first (3 December) is the bug that put ~40% of the
    # stored rows on the wrong date, so this is the most important assertion in the file.
    bars = parse_bars({"data": [row("12/3/2026", "9:5:0")]})
    assert bars[0].time == datetime(2026, 3, 12, 9, 5, 0)
    assert bars[0].volume == 1000 and bars[0].close == 100.5


def test_ambiguous_days_do_not_swap():
    assert parse_bars({"data": [row("1/2/2026")]})[0].time.month == 2
    assert parse_bars({"data": [row("13/2/2026")]})[0].time.day == 13


def test_volume_comes_from_qty_and_string_numbers_are_read():
    bars = parse_bars({"data": [{"tradeDate": "5/1/2026", "tradeTime": "10:00:00", "open": "1.5",
                                 "high": "2", "low": "1", "close": "1.75", "qty": "42"}]})
    assert (bars[0].open, bars[0].volume) == (1.5, 42)


def test_daily_bars_have_midnight_time_and_are_not_intraday():
    found = sample({"data": [row("1/9/2026", "00:00:00"), row("2/9/2026", "00:00:00")]})
    assert found.bars == 2 and not found.intraday
    assert sample({"data": [row("1/9/2026", "09:15:00")]}).intraday


def test_container_key_is_found_wherever_it_is():
    assert len(parse_bars({"response": {"data": [row("1/9/2026")]}})) == 1
    assert len(parse_bars({"candles": [row("1/9/2026")]})) == 1


def test_a_generic_timestamp_shape_still_parses():
    bars = parse_bars({"data": [{"timestamp": "2026-09-01 09:15:00", "open": 1, "high": 1, "low": 1, "close": 1}]})
    assert bars[0].time == datetime(2026, 9, 1, 9, 15)


def test_empty_body_raises_with_the_reason_but_sample_never_raises():
    with pytest.raises(BarParseError, match="no trades"):
        parse_bars(None)
    assert sample(None).bars == 0 and sample({"data": "x"}).bars == 0 and sample({}).bars == 0


def test_unrecognised_rows_name_the_sample_instead_of_reporting_zero():
    with pytest.raises(BarParseError, match="unrecognised bar fields"):
        parse_bars({"data": [{"foo": 1}]})
    with pytest.raises(BarParseError, match="no bar array"):
        parse_bars({"status": "ok"})
    assert parse_bars({"data": []}) == []


def test_future_bars_are_dropped_and_weekend_bars_are_kept():
    now = datetime(2026, 9, 21, 12, 0)                     # a Monday
    bars = [Bar(datetime(2026, 9, 19, 10, 0), 1, 1, 1, 1, 1),      # Saturday: real (Budget / DR session)
            Bar(datetime(2026, 9, 21, 11, 59), 1, 1, 1, 1, 1),
            Bar(datetime(2026, 9, 21, 12, 1), 1, 1, 1, 1, 1),      # a minute in the future
            Bar(datetime(2026, 12, 3, 9, 15), 1, 1, 1, 1, 1)]      # the transposition signature
    result = plausible(bars, now)
    assert [b.time for b in result.kept] == [bars[0].time, bars[1].time]
    assert (result.future, result.weekend) == (2, 1)


# ================================================================ contracts

def fut(symbol, expiry, code, *, kind="FS", strike=0.0, option="FUT", group=None):
    return {"tradingSymbol": symbol, "instType": kind, "strike": strike, "optionType": option,
            "expiry": expiry, "scripCode": code, "groupName": group}


TODAY = date(2026, 9, 21)


def test_contracts_inside_the_roll_buffer_are_skipped():
    rows = [fut("GOLD", "23/9/2026", 1), fut("GOLD", "5/10/2026", 2)]
    chosen = near_month(rows, "MX", "FS", ("GOLD",), "COMMODITY", TODAY)
    assert [c["scripCode"] for c in chosen] == ["2"]
    # exactly on the buffer edge (today + 3 days) is still eligible
    assert near_month([fut("GOLD", "24/9/2026", 9)], "MX", "FS", ("GOLD",), "COMMODITY", TODAY)
    assert not near_month([fut("GOLD", "23/9/2026", 9)], "MX", "FS", ("GOLD",), "COMMODITY", TODAY)


def test_the_monthly_is_chosen_over_the_weeklies():
    # NSE currency lists weeklies next to the monthly; the weeklies barely trade and one of them
    # returned an empty body. The LAST expiry of the earliest month wins, not the nearest.
    rows = [fut("USDINR", d, code, kind="FUTCUR") for d, code in
            (("25/9/2026", 1), ("2/10/2026", 2), ("28/9/2026", 3), ("29/10/2026", 4))]
    chosen = near_month(rows, "RN", "FUTCUR", ("USDINR",), "CURRENCY", TODAY)
    assert [c["scripCode"] for c in chosen] == ["3"]        # 28 Sep: last expiry in September


def test_symbol_match_is_exact_and_options_are_never_contracts():
    rows = [fut("CRUDEOILM", "19/10/2026", 1),
            fut("CRUDEOIL", "19/10/2026", 3, kind="OS", strike=6000, option="CE"),
            fut("CRUDEOIL", "19/10/2026", 4, strike=5000, option="FUT"),      # a strike disqualifies it
            fut("CRUDEOIL", "19/10/2026", 5, option="PE"),                    # same type, not a future
            fut("CRUDEOIL", "19/10/2026", 2)]                                 # the real one comes LAST
    chosen = near_month(rows, "MX", "FS", ("CRUDEOIL",), "COMMODITY", TODAY)
    assert [c["scripCode"] for c in chosen] == ["2"]


def test_bad_rows_are_ignored_not_fatal():
    rows = [fut("GOLD", "not a date", 1), fut("GOLD", None, 2), fut("GOLD", "5/10/2026", None), "junk"[:0] or {}]
    assert near_month(rows, "MX", "FS", ("GOLD",), "COMMODITY", TODAY) == []


def test_the_commodity_table_cannot_collide_with_the_etf_of_the_same_name():
    assert macro_table_for("COMMODITY", "SILVER") == "com_silver"
    assert macro_table_for("INDEX", "SILVER") == "idx_silver" != "silver"
    assert macro_table_for("CURRENCY", "USD-INR") == "cur_usdinr"


def test_indices_are_found_by_group_and_deduplicated():
    rows = [{"tradingSymbol": "NIFTY", "groupName": "Broad Market Indices", "scripCode": 1, "instType": "EQ"},
            {"tradingSymbol": "INDIAVIX", "groupName": "Strategy Indices", "scripCode": 2},
            {"tradingSymbol": "NIFTY", "groupName": "Broad Market Indices", "scripCode": 99},
            {"tradingSymbol": "RELIANCE", "groupName": "A", "scripCode": 3},
            {"tradingSymbol": "X", "groupName": None, "scripCode": 4}]
    found = indices(rows, "NC")
    assert [i["symbol"] for i in found] == ["NIFTY", "INDIAVIX"]
    assert found[0]["scripCode"] == "1" and found[0]["expiry"] is None


def test_discover_combines_all_segments():
    masters = {"MX": [fut("GOLD", "5/10/2026", 1)], "RN": [fut("USDINR", "28/9/2026", 2, kind="FUTCUR")],
               "NC": [{"tradingSymbol": "NIFTY", "groupName": "Broad Market Indices", "scripCode": 3}],
               "BC": [{"tradingSymbol": "SENSEX", "groupName": "Broad Market Indices", "scripCode": 4}]}
    assert {(i["category"], i["symbol"], i["exchange"]) for i in discover(masters, TODAY)} == {
        ("COMMODITY", "GOLD", "MX"), ("CURRENCY", "USDINR", "RN"), ("INDEX", "NIFTY", "NC"), ("INDEX", "SENSEX", "BC")}
    assert discover({}, TODAY) == []


def test_table_names_are_safe_identifiers():
    assert safe_table("com_Gold; DROP TABLE x") == "com_golddroptablex"
    with pytest.raises(ValueError):
        safe_table("';--")


# ================================================================ universe

def eq(symbol, name, isin, **extra):
    return {"tradingSymbol": symbol, "companyName": name, "isinCode": isin, "instType": "EQ", "scripCode": 1, **extra}


@pytest.mark.parametrize("record, keep, reason", [
    (eq("BRAINBEES", "BRAINBEES SOLUTIONS", "INE0000000"), True, "equity"),                  # "BEES" inside a word
    (eq("HDFCAMC", "HDFC ASSET MANAGEMENT", "INE127D01025"), True, "equity"),                # "AMC" is not a marker
    (eq("NIFTYBEES", "NIPPON NIFTY BEES ETF", "INF204KB14I2"), False, "fund_isin"),
    (eq("SGBSEP31", "GOLD BONDS 2031", "IN0020210012"), False, "government_security_isin"),
    (eq("GOLDBEES", "GOLD ETF", "INE999A01010"), True, "equity"),                            # the ISIN outranks the name
    (eq("NOISIN", "SOMETHING LIQUID FUND", ""), False, "fund_name"),
    (eq("NOISIN2", "PLAIN COMPANY", ""), False, "undecidable_isin=missing"),
    (eq("BRAINBEES", "BRAINBEES SOLUTIONS", ""), False, "undecidable_isin=missing"),      # "BEES" inside a word is not an ETF
    (eq("SGBFOO", "X", ""), False, "government_security_name"),
    (eq("SMECO", "SME CO", "INE1", ), True, "equity"),
    ({**eq("A", "A", "INE1"), "instType": "SM"}, False, "instType=SM"),
    ({**eq("B", "B", "INE1"), "instType": "BE"}, False, "instType=BE"),
    ({**eq("C", "C", "INE1"), "instType": ""}, False, "instType=blank"),
    ({**eq("NIFTY", "N", "INE1"), "groupName": "Broad Market Indices"}, False, "index"),
    ({"instType": "EQ", "isinCode": "INE1"}, False, "no_trading_symbol"),
])
def test_classification(record, keep, reason):
    assert classify(record) == (keep, reason)


def test_word_bounded_markers_do_match_whole_words():
    assert classify(eq("X", "MOTILAL OSWAL NASDAQ ETF", ""))[1] == "fund_name"
    assert classify(eq("Y", "ABSL BEES", ""))[1] == "fund_name"


def test_scan_reports_reasons_duplicates_and_held_symbols():
    rows = [eq("AAA", "Alpha", "INE1", industry="Steel"), eq("AAA", "Alpha again", "INE1"),
            eq("BBB", "Beta", "INE2", industry="NA"), eq("CCC", "Gamma", "INE3"),
            eq("FUND", "X ETF", "INF1"), {**eq("SME", "S", "INE9"), "instType": "SM"}]
    report, candidates = scan(rows, {"CCC"})
    assert [c.symbol for c in candidates] == ["AAA", "BBB"]
    assert candidates[1].industry is None and candidates[0].industry == "Steel"      # "NA" is not an industry
    assert report["excludedByReason"] == {"already_held": 1, "duplicate_symbol": 1, "fund_isin": 1,
                                          "instType=SM": 1}
    assert report["candidates"] == 2 and report["missingIndustry"] == 1 and report["alreadyHeld"] == 1
    assert report["instruments"] == 6 and [s["symbol"] for s in report["sample"]] == ["AAA", "BBB"]


def test_symbols_are_matched_case_insensitively_against_held():
    _, candidates = scan([eq("m&m", "Mahindra", "INE1")], {"M&M"})
    assert candidates == []
