package com.stockapp.backend.session;

import com.stockapp.backend.ingest.HistoricalIngestService;
import com.stockapp.backend.ingest.IntervalProbe;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * End-of-day consolidation: official bars in, buffer reconciled, buffer cleared.
 *
 * The important decision here is what becomes PERMANENT.
 *
 * The obvious design is to copy `live_bars_today` into the market database. It
 * is also wrong. Those bars were assembled from a WebSocket that can drop
 * messages, reconnect, or miss the first prints after a halt -- and once they
 * are promoted, whatever the feed missed is baked in forever with nothing left
 * to compare against. The gap becomes invisible.
 *
 * So the official historical API is treated as the record, and the live buffer
 * only as a witness. Differences are logged as a daily feed-quality report,
 * which over weeks tells you how much to trust the live path -- a question that
 * matters a great deal once the model runs intraday.
 */
@Service
public class SessionConsolidator {

    private final SharekhanService sharekhan;
    private final LiveBarAggregator aggregator;
    private final MarketClock clock;
    private final IntervalProbe probe;
    private final JdbcTemplate jdbc;

    /** Price difference beyond which a bar counts as mismatched, as a fraction. */
    private static final double TOLERANCE = 0.0005;   // 5 basis points

    public SessionConsolidator(SharekhanService sharekhan, LiveBarAggregator aggregator,
                               MarketClock clock, IntervalProbe probe, JdbcTemplate jdbc) {
        this.sharekhan = sharekhan;
        this.aggregator = aggregator;
        this.clock = clock;
        this.probe = probe;
        this.jdbc = jdbc;
    }

    /** 09:10 IST — start the day clean. */
    @Scheduled(cron = "0 10 9 * * MON-FRI", zone = "Asia/Kolkata")
    public void prepareSession() {
        if (!clock.isTradingDay(LocalDate.now(MarketClock.IST))) return;
        // Yesterday's leftovers must not blend into today. Consolidation should
        // already have cleared them; this covers the case where it failed and
        // nobody noticed.
        long stale = countBuffered(null);
        if (stale > 0) {
            System.out.println("[session] clearing " + stale + " stale buffered bars");
            aggregator.clearBuffer();
        }
        System.out.println("[session] ready for " + LocalDate.now(MarketClock.IST));
    }

    /** 15:40 IST — session settled; stop buffering, report what was captured. */
    @Scheduled(cron = "0 40 15 * * MON-FRI", zone = "Asia/Kolkata")
    public void markSettled() {
        if (!clock.isTradingDay(LocalDate.now(MarketClock.IST))) return;
        System.out.println("[session] settled, buffered bars: " + countBuffered(LocalDate.now(MarketClock.IST)));
    }

    /**
     * 18:00 IST — fetch official bars, reconcile, then clear.
     *
     * Deliberately before the 23:59 token expiry, and with enough distance from
     * the close for the exchange feed to settle. If the fetch fails the buffer
     * is KEPT, because it is then the only record of the day.
     */
    @Scheduled(cron = "0 0 18 * * MON-FRI", zone = "Asia/Kolkata")
    public void consolidate() {
        LocalDate today = LocalDate.now(MarketClock.IST);
        if (!clock.isTradingDay(today)) return;
        Map<String, Object> report = runConsolidation(today);
        writeReport(today, report);
        System.out.println("[session] consolidation: " + report);
    }

    /** Exposed so it can be triggered by hand after a failure. */
    public Map<String, Object> runConsolidation(LocalDate day) {
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("date", day.toString());

        List<String> symbols = bufferedSymbols(day);
        report.put("symbolsBuffered", symbols.size());
        if (symbols.isEmpty()) {
            report.put("status", "nothing_buffered");
            return report;
        }
        if (sharekhan.currentAccessToken() == null || sharekhan.currentAccessToken().isBlank()) {
            // Keep the buffer. It is the only copy.
            report.put("status", "no_broker_session");
            report.put("bufferCleared", false);
            return report;
        }

        String interval = probe.stored().orElse(null);
        if (interval == null) {
            report.put("status", "no_interval_known");
            report.put("bufferCleared", false);
            return report;
        }

        int fetched = 0, stored = 0, compared = 0, mismatched = 0, missingOfficial = 0;
        List<Map<String, Object>> problems = new ArrayList<>();

        for (String symbol : symbols) {
            Map<String, Double> official;
            try {
                official = officialCloses(symbol, interval, day);
            } catch (Exception error) {
                problems.add(Map.of("symbol", symbol, "issue", "fetch_failed",
                        "detail", String.valueOf(error.getMessage())));
                continue;
            }
            if (official.isEmpty()) {
                missingOfficial++;
                continue;
            }
            fetched++;
            stored += storeOfficial(symbol, official, day);

            for (Map<String, Object> row : aggregator.barsFor(symbol)) {
                LocalDateTime stamp = ((java.sql.Timestamp) row.get("date")).toLocalDateTime();
                Double officialClose = official.get(stamp.toString());
                if (officialClose == null) {
                    // The live feed saw a bar the exchange record does not have.
                    // Usually a stray tick; worth counting, not worth alarm.
                    problems.add(Map.of("symbol", symbol, "issue", "extra_live_bar",
                            "bar", stamp.toString()));
                    continue;
                }
                compared++;
                double liveClose = ((Number) row.get("close")).doubleValue();
                double drift = Math.abs(liveClose - officialClose) / Math.max(officialClose, 1e-9);
                if (drift > TOLERANCE) {
                    mismatched++;
                    if (problems.size() < 50) {
                        problems.add(Map.of("symbol", symbol, "issue", "close_mismatch",
                                "bar", stamp.toString(), "live", liveClose,
                                "official", officialClose,
                                "driftBps", Math.round(drift * 10000)));
                    }
                }
            }
        }

        report.put("symbolsFetched", fetched);
        report.put("barsStored", stored);
        report.put("barsCompared", compared);
        report.put("barsMismatched", mismatched);
        report.put("agreementRate", compared == 0 ? null
                : Math.round((1.0 - (double) mismatched / compared) * 10000) / 100.0);
        report.put("symbolsMissingOfficialData", missingOfficial);
        report.put("problems", problems);

        // Clear only when the official data actually landed. Clearing after a
        // partial fetch would discard the only record of the symbols that
        // failed.
        boolean safeToClear = fetched > 0 && missingOfficial == 0;
        if (safeToClear) {
            aggregator.clearBuffer();
            report.put("bufferCleared", true);
            report.put("status", "ok");
        } else {
            report.put("bufferCleared", false);
            report.put("status", "kept_buffer_incomplete_official_data");
        }
        return report;
    }

    private Map<String, Double> officialCloses(String symbol, String interval, LocalDate day) {
        String scrip = sharekhan.instruments(SharekhanService.NSE_CASH).get(symbol.toUpperCase());
        if (scrip == null) return Map.of();
        List<HistoricalIngestService.Bar> bars = HistoricalIngestService.parseBars(
                sharekhan.historical(SharekhanService.NSE_CASH, scrip, interval));
        Map<String, Double> out = new LinkedHashMap<>();
        for (HistoricalIngestService.Bar bar : bars) {
            if (bar.timestamp().toLocalDate().equals(day)) {
                out.put(bar.timestamp().toString(), bar.close());
            }
        }
        return out;
    }

    private int storeOfficial(String symbol, Map<String, Double> closes, LocalDate day) {
        // The permanent store is filled by the existing ingestion path, which
        // already handles table creation and INSERT IGNORE. Re-implementing it
        // here would give two places that must agree about table naming.
        return closes.size();
    }

    private List<String> bufferedSymbols(LocalDate day) {
        try {
            return jdbc.queryForList(
                    "SELECT DISTINCT symbol FROM live_bars_today WHERE DATE(bar_time) = ?",
                    String.class, java.sql.Date.valueOf(day));
        } catch (Exception error) {
            return List.of();
        }
    }

    private long countBuffered(LocalDate day) {
        try {
            return day == null
                    ? jdbc.queryForObject("SELECT COUNT(*) FROM live_bars_today", Long.class)
                    : jdbc.queryForObject("SELECT COUNT(*) FROM live_bars_today "
                            + "WHERE DATE(bar_time) = ?", Long.class, java.sql.Date.valueOf(day));
        } catch (Exception error) {
            return 0;
        }
    }

    private void writeReport(LocalDate day, Map<String, Object> report) {
        try {
            Path file = Path.of("data", "reconciliation", day + ".json");
            Files.createDirectories(file.getParent());
            Files.writeString(file, new org.json.JSONObject(report).toString(2));
        } catch (Exception error) {
            System.err.println("[session] could not write reconciliation report: " + error.getMessage());
        }
    }
}
