package com.stockapp.backend.session;

import com.stockapp.backend.live.LiveFeedService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Builds 1-minute bars from live ticks and writes them to MySQL.
 *
 * Written to a TABLE rather than held in memory. A backend restart at 14:00
 * would otherwise lose the whole morning with no way to rebuild it -- the
 * historical API does not serve today's bars until after the session settles.
 * Disk-backed means a crash costs seconds.
 *
 * `tick_count` is stored per bar on purpose. A bar built from three ticks is a
 * far weaker observation than one built from three hundred, and at reconciliation
 * time it is how you identify which bars to distrust rather than guessing.
 */
@Service
public class LiveBarAggregator {

    private static final String TABLE = "live_bars_today";

    private final LiveFeedService feed;
    private final SharekhanService sharekhan;
    private final MarketClock clock;
    private final JdbcTemplate jdbc;

    /** Symbols currently buffered. Deliberately not all 519 -- see watch(). */
    private final Map<String, String> watched = new ConcurrentHashMap<>();   // symbol -> feed key
    /** symbol -> bar being accumulated for the current minute. */
    private final Map<String, Bar> building = new ConcurrentHashMap<>();
    private ScheduledExecutorService scheduler;

    private volatile long barsWritten = 0;
    private volatile String lastError;
    /** Whether the bar table has been confirmed to exist. See ensureTable(). */
    private volatile boolean tableReady = false;

    public LiveBarAggregator(LiveFeedService feed, SharekhanService sharekhan,
                             MarketClock clock, JdbcTemplate jdbc) {
        this.feed = feed;
        this.sharekhan = sharekhan;
        this.clock = clock;
        this.jdbc = jdbc;
    }

    private static final class Bar {
        LocalDateTime minute;
        double open, high, low, close;
        long volume;
        int ticks;

        Bar(LocalDateTime minute, double price, long volume) {
            this.minute = minute;
            this.open = this.high = this.low = this.close = price;
            this.volume = volume;
            this.ticks = 1;
        }

        void add(double price, long cumulativeVolume) {
            high = Math.max(high, price);
            low = Math.min(low, price);
            close = price;
            // Feed volume is cumulative for the day, so the bar's volume is the
            // increase within it. Taking the raw value would record the whole
            // day's volume on every bar.
            if (cumulativeVolume > volume) volume = cumulativeVolume;
            ticks++;
        }
    }

    @PostConstruct
    public void start() {
        // Attempted, not required. This used to throw straight out of the
        // @PostConstruct when MySQL was unreachable or the credentials were
        // missing, which failed the whole Spring context -- the backend exited
        // and every frontend page got ERR_CONNECTION_REFUSED, for want of a
        // table that only this one service uses. application.properties already
        // promises the opposite ("do not let a missing/unreachable database
        // stop the whole app from starting"); this is what keeps that promise.
        // write() retries, so a database that comes up later still records bars.
        scheduler = Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "live-bar-aggregator");
            thread.setDaemon(true);
            return thread;
        });
        // On the aggregator thread, not this one. An unreachable database makes
        // the first connection attempt sit out Hikari's 30s timeout, and on the
        // main thread that is 30s of boot -- longer than the readiness poll in
        // start.ps1 allows, so the launcher would give up on a backend that was
        // going to come up fine. The single-threaded executor runs this before
        // the first sample, so a healthy setup still has its table immediately.
        scheduler.execute(this::ensureTable);
        // Every second. Ticks arrive faster, but a 1-minute bar only needs
        // enough samples to capture its high and low; sampling at 1 Hz gives 60
        // observations per bar, which is ample and costs almost nothing.
        scheduler.scheduleAtFixedRate(this::sample, 5, 1, TimeUnit.SECONDS);
    }

    @PreDestroy
    public void stop() {
        // Flush whatever is half-built. Losing the final partial bar on
        // shutdown is avoidable, so avoid it.
        flushCompleted(true);
        if (scheduler != null) scheduler.shutdownNow();
    }

    /**
     * Create the bar table if it is not there yet; report whether it is usable.
     *
     * Never throws. Every other database call in this class already swallows its
     * failure into `lastError` and carries on, and this one is no different --
     * it is just the only one that ran early enough to take the process with it.
     * A failure here is recorded and retried on the next write, so a database
     * that is down at boot and up an hour later needs no restart.
     */
    private boolean ensureTable() {
        if (tableReady) return true;
        try {
            createTable();
            tableReady = true;
            lastError = null;
        } catch (Exception error) {
            lastError = "live bar table unavailable: " + error.getMessage();
        }
        return tableReady;
    }

    private void createTable() {
        jdbc.execute("CREATE TABLE IF NOT EXISTS " + TABLE + " ("
                + "symbol VARCHAR(32) NOT NULL,"
                + "bar_time DATETIME NOT NULL,"
                + "open DECIMAL(18,4) NOT NULL,"
                + "high DECIMAL(18,4) NOT NULL,"
                + "low DECIMAL(18,4) NOT NULL,"
                + "close DECIMAL(18,4) NOT NULL,"
                + "volume BIGINT DEFAULT 0,"
                + "tick_count INT DEFAULT 0,"
                + "written_at DATETIME,"
                + "PRIMARY KEY (symbol, bar_time)"
                + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
    }

    /**
     * Set which symbols are buffered.
     *
     * Not all 519. Each costs a broker subscription against a 1000-per-key
     * ceiling, and a symbol nobody is watching produces bars nobody reads.
     * Callers register what is actually on screen or held.
     */
    public void watch(List<String> symbols) {
        Map<String, String> resolved = new LinkedHashMap<>();
        for (String raw : symbols) {
            if (raw == null || raw.isBlank()) continue;
            String symbol = raw.trim().toUpperCase();
            String key = watched.get(symbol);
            if (key == null) key = resolveFeedKey(symbol);
            if (key != null && !key.isBlank()) resolved.put(symbol, key);
        }
        watched.clear();
        watched.putAll(resolved);
    }

    private String resolveFeedKey(String symbol) {
        try {
            Map<String, String> master = sharekhan.instruments(SharekhanService.NSE_CASH);
            String scrip = master.get(symbol);
            if (scrip == null) scrip = master.get(symbol.replace("_", "&"));
            return scrip == null ? "" : SharekhanService.NSE_CASH + scrip;
        } catch (Exception error) {
            return "";
        }
    }

    private void sample() {
        try {
            if (!clock.useLiveData() || watched.isEmpty()) {
                // Outside the session, finish anything still open and stop.
                flushCompleted(true);
                return;
            }
            List<String> keys = new ArrayList<>(watched.values());
            feed.watch("bar-aggregator", keys);
            Map<String, Object> snapshot = feed.snapshot(keys);
            if (snapshot.isEmpty()) return;

            LocalDateTime minute = clock.now().withSecond(0).withNano(0);
            for (Map.Entry<String, String> entry : watched.entrySet()) {
                Object raw = snapshot.get(entry.getValue());
                if (!(raw instanceof Map<?, ?> tick)) continue;
                Double price = number(tick.get("ltp"));
                if (price == null || price <= 0) continue;
                long volume = Math.max(0, Math.round(orZero(tick.get("volume"))));

                building.compute(entry.getKey(), (symbol, current) -> {
                    if (current == null || !current.minute.equals(minute)) {
                        // The minute rolled: the previous bar is complete.
                        if (current != null) write(symbol, current);
                        return new Bar(minute, price, volume);
                    }
                    current.add(price, volume);
                    return current;
                });
            }
            flushCompleted(false);
        } catch (Exception error) {
            lastError = error.getClass().getSimpleName() + ": " + error.getMessage();
        }
    }

    /** Write bars whose minute has passed. `force` also writes the current one. */
    private void flushCompleted(boolean force) {
        LocalDateTime minute = clock.now().withSecond(0).withNano(0);
        for (Map.Entry<String, Bar> entry : new ArrayList<>(building.entrySet())) {
            Bar bar = entry.getValue();
            if (force || bar.minute.isBefore(minute)) {
                write(entry.getKey(), bar);
                building.remove(entry.getKey(), bar);
            }
        }
    }

    private void write(String symbol, Bar bar) {
        // Retry point for a table that could not be created at startup. Cheap
        // once it succeeds -- a volatile read -- and the only way a backend that
        // booted without a database ever starts recording.
        if (!ensureTable()) return;
        try {
            // Upsert rather than insert: a restart mid-minute may re-emit a bar,
            // and the later version has seen more ticks so it wins.
            jdbc.update("INSERT INTO " + TABLE
                      + " (symbol, bar_time, open, high, low, close, volume, tick_count, written_at) "
                      + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NOW()) "
                      + "ON DUPLICATE KEY UPDATE high = GREATEST(high, VALUES(high)), "
                      + "low = LEAST(low, VALUES(low)), close = VALUES(close), "
                      + "volume = GREATEST(volume, VALUES(volume)), "
                      + "tick_count = tick_count + VALUES(tick_count), written_at = NOW()",
                    symbol, java.sql.Timestamp.valueOf(bar.minute),
                    bar.open, bar.high, bar.low, bar.close, bar.volume, bar.ticks);
            barsWritten++;
        } catch (Exception error) {
            lastError = "write failed for " + symbol + ": " + error.getMessage();
        }
    }

    /** Today's buffered bars for one symbol, oldest first. */
    public List<Map<String, Object>> barsFor(String symbol) {
        try {
            return jdbc.queryForList(
                    "SELECT bar_time AS date, open, high, low, close, volume, tick_count "
                  + "FROM " + TABLE + " WHERE symbol = ? AND DATE(bar_time) = CURDATE() "
                  + "ORDER BY bar_time", symbol.toUpperCase());
        } catch (Exception error) {
            return List.of();
        }
    }

    public void clearBuffer() {
        try {
            jdbc.update("DELETE FROM " + TABLE);
            building.clear();
            barsWritten = 0;
        } catch (Exception error) {
            lastError = "clear failed: " + error.getMessage();
        }
    }

    public Map<String, Object> status() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("watching", watched.size());
        out.put("symbols", new ArrayList<>(watched.keySet()));
        out.put("barsWrittenThisRun", barsWritten);
        out.put("buildingNow", building.size());
        out.put("marketState", clock.state().name());
        out.put("error", lastError);
        try {
            out.put("bufferedBars", jdbc.queryForObject(
                    "SELECT COUNT(*) FROM " + TABLE + " WHERE DATE(bar_time) = CURDATE()",
                    Integer.class));
        } catch (Exception ignored) {
            out.put("bufferedBars", 0);
        }
        return out;
    }

    private Double number(Object value) {
        if (value instanceof Number found) return found.doubleValue();
        if (value == null) return null;
        try {
            return Double.parseDouble(String.valueOf(value));
        } catch (NumberFormatException ignored) {
            return null;
        }
    }

    private double orZero(Object value) {
        Double parsed = number(value);
        return parsed == null ? 0d : parsed;
    }
}
