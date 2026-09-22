"""Tick parsing, feed routing and the instrument master, on REAL captured data
(tests/fixtures/live_ticks.json and master_*_sample.json)."""
import asyncio
import json
from pathlib import Path

import pytest

from app.broker.client import SharekhanClient
from app.broker.instruments import InstrumentMaster, rows_of, symbol_map
from app.broker.router import CAP, Lane, assign, preferred_lane
from app.broker.tick import normalise, unwrap
from app.errors import AppError

FIX = Path(__file__).parent / "fixtures"
TICKS = json.loads((FIX / "live_ticks.json").read_text())
NC = json.loads((FIX / "master_nc_sample.json").read_text())
BC = json.loads((FIX / "master_bc_sample.json").read_text())


# ------------------------------------------------------------------- ticks

def test_real_ticks_are_keyed_by_exchange_plus_scrip():
    keys = {normalise(t)[0] for t in TICKS}
    assert {"NC1594", "NC2885", "NC1333", "NC11536", "NC5900"} == keys


def test_close_is_the_previous_close_not_the_price():
    """Verified on every real tick: perChange == (ltp - close) / close."""
    for tick in TICKS:
        _, row = normalise(tick)
        assert row["previousClose"] == tick["close"] and row["ltp"] == tick["ltp"]
        implied = (tick["ltp"] - tick["close"]) / tick["close"] * 100
        assert implied == pytest.approx(tick["perChange"], abs=0.01), tick["scripCode"]


def test_volume_is_qty_and_the_raw_payload_is_kept():
    _, row = normalise(TICKS[0])
    assert row["volume"] == TICKS[0]["qty"] and row["bidPrice"] == TICKS[0]["bidPrice"]
    assert row["receivedAt"].endswith("+00:00")


def test_envelope_forms():
    tick = TICKS[0]
    assert unwrap({"data": tick, "message": "feed", "status": 100}) == [tick]
    assert unwrap({"data": TICKS, "message": "feed"}) == TICKS            # snapshot frame
    assert unwrap(TICKS) == TICKS                                          # bare list
    for ack in ({"data": "connected", "message": "connect", "status": 100}, {"data": None}, "pong", 5, None, {}):
        assert unwrap(ack) == []


def test_unkeyable_ticks_are_skipped_not_guessed():
    for bad in ({"ltp": 1}, {"exchangeCode": "NC"}, {"scripCode": 5}, {"exchangeCode": "NC", "scripCode": " "}):
        assert normalise(bad) is None


def test_price_field_variants_and_junk_values():
    _, row = normalise({"exchangeCode": "nc", "scripCode": 7, "lastTradedPrice": "101.5", "close": "100"})
    assert row["ltp"] == 101.5 and row["previousClose"] == 100.0
    _, row = normalise({"exchangeCode": "NC", "scripCode": 7, "ltp": "n/a", "close": True})
    assert row["ltp"] == "n/a" and "previousClose" not in row      # never coerced into a fake number


# ------------------------------------------------------------------ routing

def test_bse_prefers_the_second_session_everything_else_the_first():
    assert preferred_lane("BC500325") is Lane.SECONDARY
    assert all(preferred_lane(k) is Lane.PRIMARY for k in ("NC2885", "NF37833", "MX253461", "RN7719"))


def test_intended_split_when_both_sessions_are_up():
    out = assign(["NC1", "BC2", "MX3"], True, True)
    assert (out.primary, out.secondary, out.dropped, out.note) == (["NC1", "MX3"], ["BC2"], [], None)


def test_bse_falls_back_to_the_first_key_when_the_second_is_down():
    out = assign(["NC1", "BC2"], True, False)
    assert out.primary == ["NC1", "BC2"] and "BSE instruments moved" in out.note


def test_first_key_work_moves_to_the_second_when_the_first_is_down():
    out = assign(["NC1", "BC2"], False, True)
    assert out.secondary == ["NC1", "BC2"] and out.primary == []


def test_no_session_drops_everything_with_a_reason():
    out = assign(["NC1"], False, False)
    assert out.dropped == ["NC1"] and out.note == "No session is connected."
    assert assign([], False, False).note is None       # nothing wanted is not an error


def test_capacity_keeps_headroom_and_overflows_to_the_other_key_then_drops():
    assert CAP == 950
    many = [f"NC{i}" for i in range(1000)]
    out = assign(many, True, True)
    assert len(out.primary) == 950 and len(out.secondary) == 50 and not out.dropped
    out = assign([f"NC{i}" for i in range(2000)], True, True)
    assert len(out.primary) == len(out.secondary) == 950 and len(out.dropped) == 100
    assert "subscription limit" in out.note and out.summary()["dropped"] == 100


def test_input_is_normalised():
    assert assign([" nc1 ", "", None, "BC2"], True, True).primary == ["NC1"]


# -------------------------------------------------------------- instruments

def test_rows_are_found_wherever_the_payload_keeps_them():
    row = {"tradingSymbol": "X", "scripCode": 1}
    for payload in ({"data": [row]}, {"result": {"data": [row]}}, [row]):
        assert rows_of(payload) == [row]
    for payload in ({}, {"data": []}, {"data": "x"}, "x", None):
        assert rows_of(payload) is None


def test_symbol_map_on_real_rows():
    mapping = symbol_map(NC["data"])
    assert mapping["RELIANCE"] == "2885" and mapping["M&M"] == "2031" and mapping["HDFCBANK"] == "1333"
    assert symbol_map(BC["data"])["RELIANCE"] == "500325"      # BSE uses different codes for the same company


def test_a_duplicated_symbol_is_deterministic_and_prefers_eq():
    dup = [c for c in NC["data"] if c["tradingSymbol"] == "BHARATBOND-APR25"]
    assert len(dup) == 2, "fixture should contain the real duplicate"
    rows = [{**dup[0], "instType": "BE", "scripCode": 1}, {**dup[1], "instType": "EQ", "scripCode": 2}]
    assert symbol_map(rows)["BHARATBOND-APR25"] == "2"
    assert symbol_map(list(reversed(rows)))["BHARATBOND-APR25"] == "2"
    plain = [{"tradingSymbol": "A", "scripCode": 5, "instType": "BE"}, {"tradingSymbol": "A", "scripCode": 6, "instType": "BE"}]
    assert symbol_map(plain)["A"] == "5"                        # otherwise the first wins


class FakeMaster(SharekhanClient):
    def __init__(self, payloads):
        self.payloads, self.calls = payloads, []

    async def master(self, exchange):
        self.calls.append(exchange)
        await asyncio.sleep(0.01)
        return self.payloads[exchange]


async def test_resolve_reports_hits_misses_and_ampersand_matches():
    master = InstrumentMaster(FakeMaster({"NC": NC}))
    out = await master.resolve("nc", ["reliance", "M_M", "NOPE", "  TCS "])
    assert out.resolved == {"RELIANCE": "2885", "M_M": "2031", "TCS": "11536"}
    assert out.matched_via_ampersand == {"M_M": "M&M"} and out.missing == ["NOPE"]
    assert out.exchange == "NC" and out.total == len(symbol_map(NC["data"]))


async def test_an_underscore_never_invents_a_match():
    master = InstrumentMaster(FakeMaster({"NC": NC}))
    out = await master.resolve("NC", ["ZZ_YY"])
    assert out.resolved == {} and out.missing == ["ZZ_YY"] and out.matched_via_ampersand == {}


async def test_master_is_fetched_once_even_under_concurrent_callers_and_refresh_refetches():
    client = FakeMaster({"NC": NC})
    master = InstrumentMaster(client)
    await asyncio.gather(*(master.symbols("NC") for _ in range(8)))
    assert client.calls == ["NC"]
    await master.symbols("nc")
    assert client.calls == ["NC"] and master.cached() == ["NC"]
    await master.symbols("NC", refresh=True)
    assert client.calls == ["NC", "NC"]


async def test_bad_payloads_explain_themselves():
    with pytest.raises(AppError) as error:
        await InstrumentMaster(FakeMaster({"NC": {"status": 200}})).symbols("NC")
    assert "Could not find an instrument list" in error.value.message
    with pytest.raises(AppError) as error:
        await InstrumentMaster(FakeMaster({"NC": {"data": [{"x": 1}]}})).symbols("NC")
    assert "recognisable symbol" in error.value.message


@pytest.mark.parametrize("exchange", ["RN", "MX", "NF", "rn"])
async def test_derivative_exchanges_refuse_symbol_lookup_instead_of_returning_an_arbitrary_contract(exchange):
    """Measured on the live master: RN has 11,106 rows but 22 symbols -- one symbol, many expiries."""
    client = FakeMaster({exchange.upper(): NC})
    master = InstrumentMaster(client)
    for call in (lambda: master.symbols(exchange), lambda: master.resolve(exchange, ["CRUDEOIL"])):
        with pytest.raises(AppError) as error:
            await call()
        assert error.value.status == 400 and "many contracts" in error.value.message
    assert client.calls == [], "must fail before downloading a huge master"


async def test_raw_rows_stay_available_for_derivatives_for_the_later_contract_selection():
    master = InstrumentMaster(FakeMaster({"MX": NC}))
    assert len(await master.rows("MX")) == len(NC["data"])
