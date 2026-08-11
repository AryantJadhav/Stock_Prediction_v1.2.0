package com.stockapp.backend.ingest;

import com.fasterxml.jackson.databind.JsonNode;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Pulls 1-minute bars from Sharekhan into the per-symbol tables.
 *
 * SCOPE LIMIT, stated plainly: Sharekhan serves EOD data since inception but
 * only the last ~7 days of intraday. A "download all history" at 1-minute
 * resolution is therefore not possible through this API -- each run can only
 * fetch the trailing week. Running it regularly is what accumulates depth.
 *
 * Gap filling falls out of the storage design rather than needing date maths:
 * every price table has UNIQUE KEY (date), and inserts use INSERT IGNORE. Bars
 * already stored are skipped by the database; missing ones are added. So a
 * partially-filled day completes on the next run, and re-running never
 * duplicates or overwrites.
 *
 * Runs on a single background thread. Sharekhan is a broker API with rate
 * limits, and hammering it with 519 parallel requests is the fastest way to get
 * throttled or blocked; the small delay between symbols is deliberate.
 */
@Service
public class HistoricalIngestService {

    private static final ZoneId IST = ZoneId.of("Asia/Kolkata");
    /**
     * Politeness gap between symbols.
     *
     * Sharekhan documents no call limit -- the only stated constraint is 1000
     * live subscriptions per key -- so this is caution rather than a published
     * requirement. 120 ms still spaces 519 symbols across roughly a minute of
     * wall time, which is unlikely to look like abuse, while removing about two
     * minutes of pure waiting from a full run.
     */
    private static final long DELAY_MS = 120;

    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;
    private final org.springframework.beans.factory.ObjectProvider<IntervalProbe> probeProvider;
    private final org.springframework.beans.factory.ObjectProvider<MacroIngestService> macroProvider;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicReference<Progress> progress =
            new AtomicReference<>(new Progress(false, "idle", 0, 0, 0, 0, 0, null, List.of(), null));

    /**
     * IntervalProbe is injected lazily via ObjectProvider because it depends on
     * this service's static parser -- taking it as a direct constructor argument
     * would create a circular bean dependency at startup.
     */
    public HistoricalIngestService(SharekhanService sharekhan, JdbcTemplate jdbc,
                                   org.springframework.beans.factory.ObjectProvider<IntervalProbe> probeProvider,
                                   org.springframework.beans.factory.ObjectProvider<MacroIngestService> macroProvider) {
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
        this.probeProvider = probeProvider;
        this.macroProvider = macroProvider;
    }

    /**
     * The interval to request: whatever was explicitly asked for, else the value
     * previously discovered and stored, else discovered now.
     *
     * This is what makes the download a single button press rather than a
     * configuration exercise -- the first run works out the right value and
     * every run after reuses it.
     */
    private String resolveInterval(String requested) {
        if (requested != null && !requested.isBlank() && !"auto".equalsIgnoreCase(requested)) {
            return requested;
        }
        IntervalProbe probe = probeProvider.getIfAvailable();
        if (probe == null) {
            throw new IllegalStateException("Interval discovery unavailable and no interval given");
        }
        return probe.stored().orElseGet(() -> {
            // Probing downloads a full daily history plus a week of minutes, so
            // it can take a minute. Say so: an unexplained silent gap before the
            // first symbol appears reads as "the button did nothing".
            phase("Working out which interval Sharekhan accepts (first run only)…");
            IntervalProbe.ProbeResult result = probe.probe();
            if (result.chosen() == null) {
                // Abort rather than proceed with a guess. The previous version
                // fell back to "1" and then sent 519 requests that every one of
                // them was already known to reject -- noise for the user, and a
                // pointless hammering of a rate-limited broker API.
                throw new IllegalStateException(result.warning());
            }
            return result.chosen();
        });
    }

    public Progress progress() { return progress.get(); }

    /**
     * Start a background pull. Returns false when one is already running --
     * two concurrent runs would double the API load for no benefit, since the
     * second would find every bar already inserted.
     */
    public boolean start(String interval) {
        if (!running.compareAndSet(false, true)) return false;

        // Publish "running" HERE, synchronously, before the worker thread exists
        // and before this call returns. The UI starts polling /progress the
        // instant the button is pressed; if the first poll saw the previous
        // run's finished state it would re-enable the button and the click would
        // look ignored -- which is exactly what happened while interval
        // discovery held the worker up for a minute before it reached the loop.
        progress.set(new Progress(true, "Starting…", 0, 0, 0, 0, 0, null, List.of(), null));

        Thread worker = new Thread(() -> {
            try {
                run(resolveInterval(interval));
            } catch (Exception error) {
                // Surface the reason in the polled progress payload; the UI has
                // no other channel once the start request has returned.
                progress.set(new Progress(false, "failed", 0, 0, 0, 0, 0, null, List.of(),
                        error.getMessage()));
            } finally {
                running.set(false);
            }
        }, "historical-ingest");
        worker.setDaemon(true);
        worker.start();
        return true;
    }

    /** Update the human-readable phase without disturbing the counters. */
    private void phase(String phase) {
        Progress now = progress.get();
        progress.set(new Progress(true, phase, now.totalSymbols(), now.completedSymbols(),
                now.inserted(), now.skipped(), now.failedSymbols(), now.currentSymbol(),
                now.failures(), null));
    }

    private void run(String interval) {
        // Commodities, currencies and indices FIRST. They are only ~60
        // instruments and take a couple of minutes, whereas the equity loop
        // takes 20-30. Running them first means an interrupted session still
        // captured them, and it makes them impossible to forget -- as a separate
        // button they could go uncollected for weeks, and gaps in these series
        // cannot be backfilled because Sharekhan only serves a trailing window.
        try {
            MacroIngestService macro = macroProvider.getIfAvailable();
            if (macro != null) {
                phase("Downloading commodities, currencies and indices…");
                macro.runNow(interval);
            }
        } catch (Exception error) {
            // Never block the equity download on this; it reports its own state.
            System.err.println("[ingest] macro download failed: " + error.getMessage());
        }

        List<Map<String, Object>> symbols;
        try {
            symbols = jdbc.queryForList(
                    "SELECT company_id, symbol, scrip_code FROM company "
                  + "WHERE scrip_code IS NOT NULL AND scrip_code <> '' ORDER BY symbol");
        } catch (Exception error) {
            progress.set(new Progress(false, "failed", 0, 0, 0, 0, 0, null, List.of(),
                    "Could not read the company table: " + error.getMessage()));
            return;
        }

        int total = symbols.size(), done = 0, inserted = 0, skipped = 0, failed = 0;
        List<String> failures = new ArrayList<>();
        String current = null;

        for (Map<String, Object> row : symbols) {
            String symbol = String.valueOf(row.get("symbol"));
            String scripCode = String.valueOf(row.get("scrip_code"));
            Object companyId = row.get("company_id");
            current = symbol;
            progress.set(new Progress(true, "Downloading " + interval + " bars", total, done,
                    inserted, skipped, failed, current, List.copyOf(failures), null));
            try {
                int added = ingestSymbol(symbol, scripCode, companyId, interval);
                inserted += added;
            } catch (Exception error) {
                failed++;
                // Cap the retained list: 519 failure strings in a status payload
                // polled every second is noise, and the first few identify the
                // pattern anyway.
                if (failures.size() < 20) failures.add(symbol + ": " + error.getMessage());
            }
            done++;
            try {
                Thread.sleep(DELAY_MS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                break;
            }
        }
        progress.set(new Progress(false, "done", total, done, inserted, skipped, failed,
                null, List.copyOf(failures), null));

    }

    /**
     * Drop bars whose date cannot be real, before they reach the database.
     *
     * WHY THIS EXISTS
     *
     * The tables inherited ~40% of their rows with the day and month
     * transposed. Sharekhan sends "12/3/2026" -- day first -- and the pandas
     * loader that originally populated them read it month first, falling back
     * to day-first only when the leading field exceeded 12. So every date on
     * the 1st to the 12th of a month moved, and every date from the 13th
     * onward survived. On HDFCBANK that put 62,557 rows on Saturdays and
     * Sundays and pushed the series end four months into the future.
     *
     * None of it was noticed for years, because nothing ever asked whether a
     * trade date was a day the market was open. The parser here is correct
     * (d/M/yyyy) and this check is not needed to protect it -- it is here so
     * that the NEXT tool to write these tables cannot repeat the mistake
     * quietly. A wrong date is not a cosmetic defect: Branch A splits
     * chronologically and purges around the boundary, so misdated rows put
     * future bars into the training set and every accuracy figure downstream
     * becomes a measurement of something else.
     *
     * ONLY ONE HARD RULE: a trade cannot have happened in the future. That is
     * true without exception and is the half of the transposition signature
     * that can be acted on safely.
     *
     * WEEKEND BARS ARE KEPT, and this is the important part. The NSE does trade
     * some weekends -- Muhurat on Diwali, whichever day it falls on; Saturday
     * disaster-recovery sessions; a Union Budget landing on a Saturday. An
     * earlier version of this method dropped them, and the matching cleanup
     * deleted six real sessions from HDFCBANK before anyone noticed. Rejecting
     * real market data to guard against a bug that no longer exists in this
     * parser would be the more expensive mistake, and a silent one.
     *
     * So weekend bars are counted and reported, never discarded. A run that
     * suddenly reports many of them is worth investigating; a run reporting one
     * in late October is Diwali.
     *
     * Public holidays need no rule at all -- they show up as an absent date
     * rather than a wrong one.
     */
    private List<Bar> plausible(List<Bar> bars, String symbol) {
        java.time.LocalDateTime now = java.time.LocalDateTime.now(IST);
        List<Bar> kept = new ArrayList<>(bars.size());
        int weekend = 0, future = 0;
        for (Bar bar : bars) {
            if (bar.timestamp().isAfter(now)) {
                future++;
                continue;                       // impossible; the only safe drop
            }
            java.time.DayOfWeek day = bar.timestamp().getDayOfWeek();
            if (day == java.time.DayOfWeek.SATURDAY || day == java.time.DayOfWeek.SUNDAY) {
                weekend++;                      // noted, and KEPT
            }
            kept.add(bar);
        }
        if (future > 0) {
            System.err.println("[ingest] " + symbol + ": dropped " + future
                    + " future-dated bars of " + bars.size() + ". A trade cannot "
                    + "have happened tomorrow -- this is the signature of a "
                    + "day/month transposition in the date parser.");
        }
        if (weekend > 0) {
            System.err.println("[ingest] " + symbol + ": " + weekend + " weekend-dated "
                    + "bars kept. Expected around Diwali (Muhurat), on exchange "
                    + "disaster-recovery Saturdays, and on a Budget Saturday. "
                    + "Investigate only if this is large or frequent.");
        }
        return kept;
    }

    /** @return number of bars actually written (duplicates are ignored by the database). */
    private int ingestSymbol(String symbol, String scripCode, Object companyId, String interval) {
        JSONObjectLike payload = new JSONObjectLike(
                sharekhan.historical(SharekhanService.NSE_CASH, scripCode, interval));
        List<Bar> bars = plausible(payload.bars(), symbol);
        if (bars.isEmpty()) return 0;

        String table = tableFor(symbol);
        ensureTable(table);

        // company_id is stamped on every row even though the table name already
        // identifies the symbol. It is what lets a query join across symbols --
        // reconstructing the link from 519 table names would mean parsing
        // identifiers, and the '&'-flattening (M&M -> mm) is not reversible.
        // INSERT IGNORE against UNIQUE(date) is the whole gap-filling mechanism:
        // already-present minutes are dropped by the database, absent ones land.
        String sql = "INSERT IGNORE INTO `" + table
                   + "` (company_id, date, open, high, low, close, volume) VALUES (?, ?, ?, ?, ?, ?, ?)";
        int[][] results = jdbc.batchUpdate(sql, bars, 500, (statement, bar) -> {
            if (companyId == null) statement.setNull(1, java.sql.Types.INTEGER);
            else statement.setInt(1, ((Number) companyId).intValue());
            statement.setTimestamp(2, java.sql.Timestamp.valueOf(bar.timestamp()));
            statement.setDouble(3, bar.open());
            statement.setDouble(4, bar.high());
            statement.setDouble(5, bar.low());
            statement.setDouble(6, bar.close());
            statement.setLong(7, bar.volume());
        });
        int written = 0;
        for (int[] batch : results) for (int result : batch) if (result > 0) written++;
        return written;
    }

    /**
     * Count parsable bars in a raw payload without storing anything.
     * Used by IntervalProbe to tell a working interval from one that returns
     * nothing, reusing the same tolerant parser the real ingest uses so the
     * probe cannot succeed on a shape ingestion would later choke on.
     */
    public static int countBars(org.json.JSONObject payload) {
        return sample(payload).bars();
    }

    /**
     * Parse a payload and describe it, without storing anything.
     *
     * `intraday` is the field that matters to interval discovery. Bar COUNT
     * cannot distinguish a minute interval from a daily one: Sharekhan serves
     * daily bars since inception (thousands) but only a trailing week of
     * intraday (fewer), so "more bars than daily" is exactly backwards and
     * discards the correct answer. Whether any bar carries a time other than
     * midnight is unambiguous -- daily bars all report 00:00:00.
     *
     * @param bars      parsable bars; 0 means the response was unusable
     * @param intraday  at least one bar has a non-midnight time of day
     * @param first     earliest stamp seen, for reporting the covered window
     * @param last      latest stamp seen
     */
    public record Sample(int bars, boolean intraday, String first, String last) { }

    /**
     * Parse a payload into bars, for callers that want the data rather than a
     * summary. Shared deliberately: this parser is the one thing here that has
     * been validated against real Sharekhan responses (tradeDate + tradeTime as
     * separate fields, unpadded dates, "qty" for volume), and a second
     * implementation for commodities would re-introduce every bug it took to
     * get this right.
     */
    public static List<Bar> parseBars(org.json.JSONObject payload) {
        return new JSONObjectLike(payload).bars();
    }

    public static Sample sample(org.json.JSONObject payload) {
        if (payload == null) return new Sample(0, false, null, null);
        try {
            List<Bar> parsed = new JSONObjectLike(payload).bars();
            if (parsed.isEmpty()) return new Sample(0, false, null, null);
            boolean intraday = false;
            LocalDateTime earliest = parsed.get(0).timestamp();
            LocalDateTime latest = earliest;
            for (Bar bar : parsed) {
                if (!bar.timestamp().toLocalTime().equals(java.time.LocalTime.MIDNIGHT)) intraday = true;
                if (bar.timestamp().isBefore(earliest)) earliest = bar.timestamp();
                if (bar.timestamp().isAfter(latest)) latest = bar.timestamp();
            }
            return new Sample(parsed.size(), intraday, earliest.toString(), latest.toString());
        } catch (Exception error) {
            return new Sample(0, false, null, null);
        }
    }

    /** Table naming mirrors the existing convention: lowercase, '&' dropped. */
    static String tableFor(String symbol) {
        return symbol.toLowerCase().replace("&", "").replaceAll("[^a-z0-9_]", "");
    }

    /**
     * Tables already prepared this run. Schema checks hit information_schema,
     * which is not free; doing it 519 times per run for tables that cannot
     * change mid-run is waste.
     */
    private final java.util.Set<String> preparedTables =
            java.util.concurrent.ConcurrentHashMap.newKeySet();

    private void ensureTable(String table) {
        if (!preparedTables.add(table)) return;
        jdbc.execute("CREATE TABLE IF NOT EXISTS `" + table + "` ("
                + "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                + "company_id INT NULL,"
                + "date DATETIME NOT NULL,"
                + "open DECIMAL(18,4) NOT NULL,"
                + "high DECIMAL(18,4) NOT NULL,"
                + "low DECIMAL(18,4) NOT NULL,"
                + "close DECIMAL(18,4) NOT NULL,"
                + "volume BIGINT DEFAULT 0,"
                + "UNIQUE KEY uq_bar (date),"
                + "KEY idx_company (company_id)"
                + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
        // The 519 tables provisioned earlier were created without company_id.
        // CREATE TABLE IF NOT EXISTS will not add it, and MySQL has no
        // ADD COLUMN IF NOT EXISTS, so check and patch. Left in place rather
        // than done once by hand: any table restored from an older backup would
        // otherwise silently break the insert below.
        try {
            Integer present = jdbc.queryForObject(
                    "SELECT COUNT(*) FROM information_schema.columns "
                  + "WHERE table_schema = DATABASE() AND table_name = ? AND column_name = 'company_id'",
                    Integer.class, table);
            if (present == null || present == 0) {
                jdbc.execute("ALTER TABLE `" + table + "` "
                        + "ADD COLUMN company_id INT NULL AFTER id, ADD KEY idx_company (company_id)");
            }
        } catch (Exception error) {
            preparedTables.remove(table);   // retry next time rather than cache a failure
            throw error;
        }
    }

    // ---------------------------------------------------------------- parsing

    /**
     * Tolerant reader for Sharekhan's historical payload.
     *
     * The field names are not documented, so rather than assume one shape this
     * probes the plausible container keys and per-bar field names. An
     * unrecognised payload raises with a sample row, which turns a silent
     * "0 bars" into a one-line fix.
     */
    private record JSONObjectLike(org.json.JSONObject raw) {

        List<Bar> bars() {
            // The SDK returns null (after printing its own parse complaint) when
            // the body is not JSON at all. That happens for contracts with no
            // trades in the window -- NSE weekly currency futures in particular
            // return an empty body rather than an empty array. Without this
            // guard it surfaced as a bare NullPointerException, which said
            // nothing about the actual cause.
            if (raw == null) {
                throw new IllegalStateException(
                        "Sharekhan returned an empty or non-JSON body. This normally means the "
                      + "contract had no trades in the requested window -- typically a thin or "
                      + "near-expiry contract.");
            }
            org.json.JSONArray rows = arrayIn(raw);
            if (rows == null) {
                throw new IllegalStateException("no bar array in response; keys=" + raw.keySet());
            }
            List<Bar> bars = new ArrayList<>(rows.length());
            for (int index = 0; index < rows.length(); index++) {
                org.json.JSONObject row = rows.optJSONObject(index);
                if (row == null) continue;
                LocalDateTime timestamp = timestampOf(row);
                if (timestamp == null) continue;
                bars.add(new Bar(timestamp,
                        number(row, "open", "o", "openPrice"),
                        number(row, "high", "h", "highPrice"),
                        number(row, "low", "l", "lowPrice"),
                        number(row, "close", "c", "closePrice"),
                        // Sharekhan calls volume "qty"; the others are fallbacks.
                        (long) number(row, "qty", "volume", "v", "vol", "quantity")));
            }
            if (bars.isEmpty() && rows.length() > 0) {
                throw new IllegalStateException("unrecognised bar fields; sample=" + rows.optJSONObject(0));
            }
            return bars;
        }

        private org.json.JSONArray arrayIn(org.json.JSONObject node) {
            for (String key : new String[]{"data", "Data", "DATA", "response", "candles", "result"}) {
                if (node.opt(key) instanceof org.json.JSONArray array) return array;
                if (node.opt(key) instanceof org.json.JSONObject nested) {
                    org.json.JSONArray inner = arrayIn(nested);
                    if (inner != null) return inner;
                }
            }
            return null;
        }

        private LocalDateTime timestampOf(org.json.JSONObject row) {
            // Sharekhan splits the stamp across two fields and uses non-padded
            // day/month ("24/7/2026"), so handle that pairing first. Intraday
            // responses carry a real tradeTime; daily ones send "00:00:00".
            String tradeDate = optText(row, "tradeDate");
            if (tradeDate != null) {
                String tradeTime = optText(row, "tradeTime");
                if (tradeTime == null || tradeTime.isBlank()) tradeTime = "00:00:00";
                try {
                    return LocalDateTime.parse(tradeDate.trim() + " " + tradeTime.trim(),
                            SHAREKHAN_STAMP);
                } catch (Exception ignored) {
                    // fall through to the generic attempts below
                }
            }
            for (String key : new String[]{"timestamp", "time", "datetime", "date", "t"}) {
                Object value = row.opt(key);
                if (value == null || value == org.json.JSONObject.NULL) continue;
                if (value instanceof Number epoch) {
                    long millis = epoch.longValue();
                    // Heuristic: values below ~10^11 are seconds, above are millis.
                    if (millis < 100_000_000_000L) millis *= 1000;
                    return LocalDateTime.ofInstant(Instant.ofEpochMilli(millis), IST);
                }
                String text = String.valueOf(value).trim();
                if (text.isEmpty()) continue;
                for (DateTimeFormatter format : FORMATS) {
                    try {
                        return LocalDateTime.parse(text, format);
                    } catch (Exception ignored) { /* try the next shape */ }
                }
                try {
                    return LocalDateTime.ofInstant(Instant.parse(text), IST);
                } catch (Exception ignored) { /* not ISO instant either */ }
            }
            return null;
        }

        private String optText(org.json.JSONObject row, String key) {
            Object value = row.opt(key);
            if (value == null || value == org.json.JSONObject.NULL) return null;
            String text = String.valueOf(value).trim();
            return text.isEmpty() ? null : text;
        }

        private double number(org.json.JSONObject row, String... keys) {
            for (String key : keys) {
                Object value = row.opt(key);
                if (value instanceof Number found) return found.doubleValue();
                if (value != null && value != org.json.JSONObject.NULL) {
                    try {
                        return Double.parseDouble(String.valueOf(value));
                    } catch (NumberFormatException ignored) { /* try the next key */ }
                }
            }
            return 0d;
        }
    }

    /**
     * Sharekhan's own stamp: "24/7/2026" + "00:00:00".
     * Single 'd'/'M'/'H' rather than doubled, because the API does not zero-pad
     * -- "dd/MM/yyyy" would reject exactly the dates seen in real responses.
     */
    private static final DateTimeFormatter SHAREKHAN_STAMP =
            DateTimeFormatter.ofPattern("d/M/yyyy H:m:s");

    private static final DateTimeFormatter[] FORMATS = {
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"),
            DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss"),
            DateTimeFormatter.ofPattern("dd/MM/yyyy HH:mm:ss"),
            DateTimeFormatter.ofPattern("dd-MM-yyyy HH:mm:ss"),
            DateTimeFormatter.ofPattern("yyyy/MM/dd HH:mm:ss"),
    };

    public record Bar(LocalDateTime timestamp, double open, double high,
                      double low, double close, long volume) { }

    /**
     * @param phase    what the run is doing right now, in plain words. Exists
     *                 because the long pause during interval discovery is
     *                 otherwise indistinguishable from a button that did nothing.
     * @param inserted bars actually written; excludes ones the database skipped
     *                 as already present, which is what makes repeat runs cheap.
     */
    public record Progress(boolean running, String phase, int totalSymbols, int completedSymbols,
                           int inserted, int skipped, int failedSymbols,
                           String currentSymbol, List<String> failures, String error) { }
}
