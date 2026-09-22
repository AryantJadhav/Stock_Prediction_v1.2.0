package com.stockapp.backend.ingest;

import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Downloads minute bars for commodities, currencies and indices.
 *
 * Separate from HistoricalIngestService because the instrument set is resolved
 * differently -- futures contracts have to be re-selected as they expire -- but
 * the response parsing and the INSERT IGNORE gap-filling are shared, so the two
 * cannot drift apart in how they read Sharekhan's payloads.
 */
@Service
public class MacroIngestService {

    /** Politeness gap between instruments, matching the equity download. */
    private static final long DELAY_MS = 250;

    private final SharekhanService sharekhan;
    private final MacroInstrumentService instruments;
    private final JdbcTemplate jdbc;
    private final org.springframework.beans.factory.ObjectProvider<IntervalProbe> probeProvider;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicReference<Progress> progress =
            new AtomicReference<>(new Progress(false, "idle", 0, 0, 0, 0, null, List.of(), null));

    public MacroIngestService(SharekhanService sharekhan, MacroInstrumentService instruments,
                              JdbcTemplate jdbc,
                              org.springframework.beans.factory.ObjectProvider<IntervalProbe> probeProvider) {
        this.sharekhan = sharekhan;
        this.instruments = instruments;
        this.jdbc = jdbc;
        this.probeProvider = probeProvider;
    }

    public Progress progress() { return progress.get(); }

    /** Raw historical payload, for the single-instrument diagnostic probe. */
    public org.json.JSONObject raw(String exchange, String scripCode, String interval) {
        return sharekhan.historical(exchange, scripCode, interval);
    }

    public boolean start() {
        if (!running.compareAndSet(false, true)) return false;
        // Published before the thread starts, for the same reason as the equity
        // download: the UI polls immediately and a stale "not running" reading
        // makes the button look dead.
        progress.set(new Progress(true, "Starting…", 0, 0, 0, 0, null, List.of(), null));

        Thread worker = new Thread(() -> {
            try {
                runNow(null);
            } catch (Exception error) {
                progress.set(new Progress(false, "failed", 0, 0, 0, 0, null, List.of(),
                        error.getMessage()));
            } finally {
                running.set(false);
            }
        }, "macro-ingest");
        worker.setDaemon(true);
        worker.start();
        return true;
    }

    /**
     * Run the macro download on the CALLING thread.
     *
     * Public and blocking so the equity download can run it inline, before its
     * own 519-symbol loop. Ordering matters: this set is small (about 60
     * instruments, a couple of minutes) and it is the part most likely to be
     * missed. Running it first means an interrupted session still captured the
     * macro series, and anyone checking the database shortly after pressing the
     * button sees results rather than an empty table.
     *
     * @param interval minute interval to request, or null to use the stored one
     */
    public void runNow(String interval) {
        progress.set(new Progress(true, "Reading instrument masters…", 0, 0, 0, 0, null, List.of(), null));
        List<MacroInstrumentService.Instrument> discovered;
        try {
            discovered = instruments.discover();
        } catch (Exception error) {
            progress.set(new Progress(false, "failed", 0, 0, 0, 0, null, List.of(),
                    "Could not read instrument masters: " + error.getMessage()));
            return;
        }
        if (discovered.isEmpty()) {
            progress.set(new Progress(false, "failed", 0, 0, 0, 0, null, List.of(),
                    "No commodities, currencies or indices matched. The Sharekhan session may have "
                  + "expired, or the instrument master format has changed."));
            return;
        }
        instruments.sync(discovered);

        if (interval == null || interval.isBlank()) {
            IntervalProbe probe = probeProvider.getIfAvailable();
            interval = probe == null ? null : probe.stored().orElse(null);
        }
        if (interval == null || interval.isBlank()) {
            progress.set(new Progress(false, "failed", 0, 0, 0, 0, null, List.of(),
                    "No minute interval has been established yet. Run the stock download first, "
                  + "which discovers and stores it."));
            return;
        }

        Map<String, Integer> ids = new java.util.HashMap<>();
        for (Map<String, Object> row : instruments.registry()) {
            ids.put(row.get("category") + "|" + row.get("symbol"),
                    ((Number) row.get("instrument_id")).intValue());
        }

        int total = discovered.size(), done = 0, inserted = 0, failed = 0;
        List<String> failures = new ArrayList<>();

        for (MacroInstrumentService.Instrument instrument : discovered) {
            progress.set(new Progress(true, "Downloading " + instrument.category().toLowerCase(),
                    total, done, inserted, failed, instrument.symbol(), List.copyOf(failures), null));
            try {
                Integer id = ids.get(instrument.category() + "|" + instrument.symbol());
                inserted += ingestOne(instrument, id, interval);
            } catch (Exception error) {
                failed++;
                if (failures.size() < 20) {
                    failures.add(instrument.symbol() + ": " + error.getMessage());
                }
            }
            done++;
            try {
                Thread.sleep(DELAY_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                break;
            }
        }
        progress.set(new Progress(false, "done", total, done, inserted, failed, null,
                List.copyOf(failures), null));
    }

    private int ingestOne(MacroInstrumentService.Instrument instrument, Integer instrumentId,
                          String interval) {
        List<HistoricalIngestService.Bar> bars = HistoricalIngestService.parseBars(
                sharekhan.historical(instrument.exchange(), instrument.scripCode(), interval));
        if (bars.isEmpty()) return 0;

        instruments.ensurePriceTable(instrument.table());
        LocalDate expiry = instrument.expiry();

        String sql = "INSERT IGNORE INTO `" + instrument.table()
                   + "` (instrument_id, date, open, high, low, close, volume, contract_expiry) "
                   + "VALUES (?, ?, ?, ?, ?, ?, ?, ?)";
        int[][] results = jdbc.batchUpdate(sql, bars, 500, (statement, bar) -> {
            if (instrumentId == null) statement.setNull(1, java.sql.Types.INTEGER);
            else statement.setInt(1, instrumentId);
            statement.setTimestamp(2, java.sql.Timestamp.valueOf(bar.timestamp()));
            statement.setDouble(3, bar.open());
            statement.setDouble(4, bar.high());
            statement.setDouble(5, bar.low());
            statement.setDouble(6, bar.close());
            statement.setLong(7, bar.volume());
            if (expiry == null) statement.setNull(8, java.sql.Types.DATE);
            else statement.setDate(8, java.sql.Date.valueOf(expiry));
        });
        int written = 0;
        for (int[] batch : results) for (int result : batch) if (result > 0) written++;
        return written;
    }

    public record Progress(boolean running, String phase, int totalInstruments,
                           int completedInstruments, int inserted, int failed,
                           String currentInstrument, List<String> failures, String error) { }
}
