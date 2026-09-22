"""The historical download end to end against a fake store and a mock broker."""
import asyncio
from datetime import date, datetime

import pytest

from app.broker.client import Credentials
from app.errors import AppError
from app.ingest.historical import HistoricalIngest
from app.ingest.jobs import Job
from app.ingest.probe import CANDIDATES, IntervalProbe
from tests.ingest_fakes import Broker, FakeStore, bar_rows, creds

NOW = datetime(2026, 9, 21, 16, 0)
COMPANIES = [{"company_id": 7, "symbol": "M&M", "scrip_code": "2031"},
             {"company_id": 8, "symbol": "RELIANCE", "scrip_code": "2885"}]
MASTERS = {
    "MX": [{"tradingSymbol": "GOLD", "instType": "FS", "strike": 0.0, "optionType": "FUT", "expiry": "5/10/2026",
            "scripCode": 483079}],
    "RN": [], "BC": [],
    "NC": [{"tradingSymbol": "NIFTY", "groupName": "Broad Market Indices", "scripCode": 999}],
}
MINUTES = ["9:15:0", "9:16:0", "9:17:0"]


def intraday(_ex, _scrip, interval):
    if interval == "daily":
        return {"data": bar_rows("1/9/2026", ["00:00:00"])}
    return {"data": bar_rows("21/9/2026", MINUTES)} if interval == "1minute" else 400


def build(broker: Broker, store: FakeStore | None = None, companies=COMPANIES, masters=MASTERS):
    store = store or FakeStore()
    client, http = broker.client()

    async def get_masters(exchange):
        return masters[exchange]

    def credentials():
        return creds()

    probe = IntervalProbe(client, store, credentials)
    ingest = HistoricalIngest(client=client, store=store, probe=probe, credentials=credentials,
                              masters=get_masters, query=lambda sql: list(companies), now=lambda: NOW,
                              equity_delay=0, macro_delay=0)
    return ingest, store, http


async def run_to_end(ingest: HistoricalIngest, **kwargs):
    assert ingest.start(**kwargs)
    while ingest.equity.running:
        await asyncio.sleep(0)
    return ingest.equity.progress.as_dict()


# ============================================================== full run

async def test_a_run_downloads_macro_then_every_company_and_stamps_owners():
    broker = Broker(default=intraday)
    ingest, store, http = build(broker)
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "done" and result["error"] is None
    assert result["totalSymbols"] == 2 and result["completedSymbols"] == 2 and result["failedSymbols"] == 0
    # macro instruments (GOLD on MX, NIFTY on NC) were requested BEFORE the first company
    exchanges = [(c[0], c[1]) for c in broker.calls]
    assert exchanges[0][0] in ("MX", "NC") and exchanges.index(("NC", "2031")) > exchanges.index(("MX", "483079"))
    assert sorted(store.tables) == ["com_gold", "idx_nifty", "mm", "reliance"]      # M&M -> mm, the same rule as reads
    assert len(store.tables["mm"]) == 3 and result["inserted"] == 6
    assert store.owners["mm"] == {("company_id", 7)} and store.owners["reliance"] == {("company_id", 8)}
    assert store.owners["com_gold"] == {("instrument_id", 1)} and store.owners["idx_nifty"] == {("instrument_id", 2)}
    assert store.expiries["com_gold"] == {date(2026, 10, 5)} and store.expiries["idx_nifty"] == {None}
    assert ingest.macro.progress.as_dict()["phase"] == "done" and ingest.macro.progress.inserted == 6
    await http.aclose()


async def test_running_twice_never_duplicates_and_fills_only_gaps():
    broker = Broker(default=intraday)
    ingest, store, http = build(broker)
    first = await run_to_end(ingest, interval="1minute")
    second = await run_to_end(ingest, interval="1minute")
    assert first["inserted"] == 6 and second["inserted"] == 0 and len(store.tables["mm"]) == 3
    # a later run with one extra minute adds exactly that minute
    broker.default = lambda *a: {"data": bar_rows("21/9/2026", MINUTES + ["9:18:0"])}
    third = await run_to_end(ingest, interval="1minute")
    assert third["inserted"] == 2 and len(store.tables["mm"]) == 4
    await http.aclose()


async def test_future_dated_bars_are_never_stored():
    broker = Broker(default=lambda *a: {"data": bar_rows("21/9/2026", ["9:15:0"]) + bar_rows("3/12/2026", ["9:15:0"])})
    ingest, store, http = build(broker, companies=COMPANIES[:1])
    await run_to_end(ingest, interval="1minute")
    assert set(store.tables["mm"]) == {datetime(2026, 9, 21, 9, 15)}
    await http.aclose()


# ============================================================ interval

async def test_the_interval_is_discovered_once_then_reused():
    broker = Broker(default=intraday)
    ingest, store, http = build(broker)
    await run_to_end(ingest)                                        # "auto": nothing stored yet
    assert store.settings["interval"] == "1minute"
    probed = [c[2] for c in broker.calls if c[1] == "2885" and c[2] != "1minute"]
    assert probed == ["daily"]                                      # control first, then the FIRST working spelling
    broker.calls.clear()
    await run_to_end(ingest)
    assert all(c[2] == "1minute" for c in broker.calls) and not any(c[1] == "2885" and c[2] == "daily" for c in broker.calls)
    await http.aclose()


async def test_a_candidate_that_only_returns_daily_bars_is_skipped_for_the_next():
    def responses(ex, scrip, interval):
        if interval in ("daily", "1minute"):
            return {"data": bar_rows("1/9/2026", ["00:00:00"])}          # accepted by the API but not intraday
        return {"data": bar_rows("21/9/2026", MINUTES)} if interval == "minute" else 400
    ingest, store, http = build(Broker(default=responses), companies=COMPANIES[:1])
    await run_to_end(ingest)
    assert store.settings["interval"] == "minute"
    await http.aclose()


async def test_a_dead_token_during_discovery_is_reported_as_a_session_problem():
    broker = Broker(default=lambda *a: 302)
    ingest, store, http = build(broker)
    result = await run_to_end(ingest)                                # "auto": the probe runs first
    assert result["phase"] == "failed" and "Reconnect the broker session" in result["error"]
    assert "Even 'daily'" not in result["error"] and len(broker.calls) == 1
    await http.aclose()


async def test_an_explicit_interval_is_used_as_given_without_probing():
    broker = Broker(default=lambda ex, s, i: {"data": bar_rows("21/9/2026", ["9:15:0"])})
    ingest, store, http = build(broker, companies=COMPANIES[:1])
    await run_to_end(ingest, interval="5minute")
    assert {c[2] for c in broker.calls} == {"5minute"} and "interval" not in store.settings
    await http.aclose()


async def test_no_intraday_candidate_aborts_before_a_single_symbol_is_requested():
    # The old fallback guessed "1" and then sent 519 requests that were all already known to fail.
    broker = Broker(default=lambda ex, s, i: {"data": bar_rows("1/9/2026", ["00:00:00"])} if i == "daily" else 400)
    ingest, store, http = build(broker)
    result = await run_to_end(ingest)
    assert result["phase"] == "failed" and "no candidate returned bars with a time of day" in result["error"]
    assert len(broker.calls) == 1 + len(CANDIDATES) and all(c[1] == "2885" for c in broker.calls)
    assert not store.tables and "interval" not in store.settings
    await http.aclose()


async def test_if_even_daily_fails_the_message_blames_the_session_not_the_interval():
    broker = Broker(default=lambda *a: None)                      # empty body for everything
    ingest, _, http = build(broker)
    result = await run_to_end(ingest)
    assert "Even 'daily' returned nothing" in result["error"] and len(broker.calls) == 1
    await http.aclose()


# ============================================================== failures

async def test_a_dead_token_stops_the_run_instead_of_recording_a_failure_per_symbol():
    companies = [{"company_id": i, "symbol": f"S{i}", "scrip_code": str(i)} for i in range(1, 200)]
    broker = Broker(default=lambda *a: 302)
    ingest, _, http = build(broker, companies=companies)
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "failed" and "Reconnect the broker session" in result["error"]
    assert len(broker.calls) == 1                                  # stopped on the first rejected request
    assert result["failedSymbols"] == 0
    await http.aclose()


async def test_one_bad_symbol_is_recorded_and_the_run_continues():
    def responses(ex, scrip, interval):
        if scrip == "2031":
            return None                                            # empty body: no trades in the window
        return {"data": bar_rows("21/9/2026", ["9:15:0"])}
    ingest, store, http = build(Broker(default=responses), masters={"MX": [], "RN": [], "BC": [], "NC": []})
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "done" and result["failedSymbols"] == 1 and result["completedSymbols"] == 2
    assert result["failures"][0].startswith("M&M: Sharekhan returned an empty or non-JSON body")
    assert "reliance" in store.tables and len(store.tables["reliance"]) == 1
    await http.aclose()


async def test_failure_list_is_capped():
    companies = [{"company_id": i, "symbol": f"S{i}", "scrip_code": str(i)} for i in range(60)]
    ingest, _, http = build(Broker(default=lambda *a: None), companies=companies,
                            masters={"MX": [], "RN": [], "BC": [], "NC": []})
    result = await run_to_end(ingest, interval="1minute")
    assert result["failedSymbols"] == 60 and len(result["failures"]) == 20
    await http.aclose()


async def test_a_database_outage_stops_the_run_with_a_reason():
    store = FakeStore()
    store.down = True
    ingest, _, http = build(Broker(default=intraday), store=store, masters={"MX": [], "RN": [], "BC": [], "NC": []})
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "failed" and "Market database unreachable" in result["error"]
    await http.aclose()


async def test_macro_failure_never_blocks_the_equity_download():
    def responses(ex, scrip, interval):
        return None if ex in ("MX", "NC") and scrip in ("483079", "999") else {"data": bar_rows("21/9/2026", ["9:15:0"])}
    ingest, store, http = build(Broker(default=responses))
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "done" and result["inserted"] == 2
    assert ingest.macro.progress.failed == 2
    await http.aclose()


async def test_no_macro_matches_is_reported_and_equities_still_run():
    ingest, store, http = build(Broker(default=lambda *a: {"data": bar_rows("21/9/2026", ["9:15:0"])}),
                                masters={"MX": [], "RN": [], "BC": [], "NC": []})
    result = await run_to_end(ingest, interval="1minute")
    assert result["phase"] == "done" and result["inserted"] == 2
    assert "No commodities, currencies or indices matched" in ingest.macro.progress.error
    await http.aclose()


# ============================================================ macro alone

async def test_macro_alone_needs_an_established_interval():
    ingest, store, http = build(Broker(default=intraday))
    assert ingest.start_macro()
    while ingest.macro.running:
        await asyncio.sleep(0)
    assert "No minute interval has been established" in ingest.macro.progress.error
    store.settings["interval"] = "1minute"
    assert ingest.start_macro()
    while ingest.macro.running:
        await asyncio.sleep(0)
    assert ingest.macro.progress.phase == "done" and ingest.macro.progress.inserted == 6
    await http.aclose()


async def test_refresh_registry_syncs_without_downloading():
    broker = Broker(default=intraday)
    ingest, store, http = build(broker)
    registry = await ingest.refresh_registry()
    assert {(r["category"], r["symbol"]) for r in registry} == {("COMMODITY", "GOLD"), ("INDEX", "NIFTY")}
    assert broker.calls == []
    await http.aclose()


# =============================================================== the job

async def test_running_is_published_before_the_task_exists_and_a_second_start_is_refused():
    gate = asyncio.Event()
    job = Job("t")

    async def work(progress):
        await gate.wait()
        progress.finish("done")

    assert job.start(work) and job.progress.running and job.progress.phase == "Starting..."
    assert not job.start(work)                                     # only one at a time
    gate.set()
    while job.running:
        await asyncio.sleep(0)
    assert job.start(work)                                         # free again after it finishes
    await job.stop()


async def test_an_exception_becomes_the_polled_error_and_frees_the_job():
    job = Job("t")

    async def boom(progress):
        raise RuntimeError("kaput")

    job.start(boom)
    while job.running:
        await asyncio.sleep(0)
    assert job.progress.phase == "failed" and job.progress.error == "kaput"
    assert job.start(boom)
    await job.stop()


async def test_stopping_a_running_job_cancels_it_and_says_why():
    job = Job("t")

    async def forever(progress):
        await asyncio.sleep(3600)

    job.start(forever)
    await asyncio.sleep(0)
    await job.stop()
    assert not job.running and job.progress.phase == "cancelled"


def test_progress_payload_uses_the_unit_in_its_field_names():
    from app.ingest.jobs import JobProgress
    keys = set(JobProgress("instruments").as_dict())
    assert {"totalInstruments", "completedInstruments", "failedInstruments", "inserted", "failures", "error"} <= keys
    assert {"totalSymbols", "completedSymbols", "failedSymbols"} <= set(JobProgress().as_dict())
