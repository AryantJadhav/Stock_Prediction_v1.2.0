package com.stockapp.backend.live;

import com.stockapp.backend.auth.AuthService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.http.HttpHeaders;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Live prices for the instruments currently on screen.
 *
 * The browser sends the symbols it is displaying; this resolves them to feed
 * keys, keeps the broker subscription aligned with that set, and returns the
 * latest ticks. Nothing is persisted -- prices exist only in memory for as long
 * as something is watching them.
 */
@RestController
@RequestMapping("/api/live")
public class LiveFeedController {

    private final LiveFeedService feed;
    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;
    private final AuthService auth;

    /** symbol+exchange -> feed key, so the instrument master is read once. */
    private final Map<String, String> feedKeyCache = new ConcurrentHashMap<>();

    public LiveFeedController(LiveFeedService feed, SharekhanService sharekhan,
                              JdbcTemplate jdbc, AuthService auth) {
        this.feed = feed;
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
        this.auth = auth;
    }

    public record WatchRequest(List<String> symbols, List<String> exchanges) { }

    /**
     * Set the watched instruments and return their current prices.
     *
     * One call rather than separate subscribe and read endpoints: the screen
     * always wants both, and splitting them would leave a window where the UI
     * has subscribed but has nothing to show.
     */
    @PostMapping("/watch")
    public Map<String, Object> watch(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestBody WatchRequest request) {
        auth.requireUsername(bearer(authorization));

        List<String> symbols = request == null || request.symbols() == null ? List.of() : request.symbols();
        // NSE by default, BSE as well when asked -- that is what fills BSE LTP
        // alongside the NSE price for the same stock.
        List<String> exchanges = request == null || request.exchanges() == null || request.exchanges().isEmpty()
                ? List.of("NC") : request.exchanges();

        Map<String, Map<String, String>> keysBySymbol = new LinkedHashMap<>();
        List<String> allKeys = new ArrayList<>();
        for (String rawSymbol : symbols) {
            if (rawSymbol == null || rawSymbol.isBlank()) continue;
            String symbol = rawSymbol.trim().toUpperCase();
            Map<String, String> perExchange = new LinkedHashMap<>();
            for (String exchange : exchanges) {
                String key = feedKeyFor(symbol, exchange.trim().toUpperCase());
                if (key != null) { perExchange.put(exchange.trim().toUpperCase(), key); allKeys.add(key); }
            }
            if (!perExchange.isEmpty()) keysBySymbol.put(symbol, perExchange);
        }

        feed.watch("quotes", allKeys);
        Map<String, Object> ticks = feed.snapshot(allKeys);

        /* Outside market hours nothing ticks, so every price column would be
           empty -- which is indistinguishable from a broken feed. Fill the gaps
           from the last completed bar instead: after the close that IS the
           closing price, and during a quiet session it is the last trade.
           Each filled entry is marked so the UI can say "close" rather than
           implying a live quote. */
        for (Map.Entry<String, Map<String, String>> entry : keysBySymbol.entrySet()) {
            for (Map.Entry<String, String> perExchange : entry.getValue().entrySet()) {
                String exchange = perExchange.getKey();
                String key = perExchange.getValue();
                String scrip = key.substring(exchange.length());

                if (!ticks.containsKey(key)) {
                    Map<String, Object> close = lastClose(exchange, scrip);
                    if (close != null) ticks.put(key, close);
                }

                /* Ensure a previous close on BOTH exchanges, whatever the price
                   source was. Live ticks carry only the last price, and the
                   minute-bar response contains an earlier day only when the
                   window happens to span one -- so today's % change was blank
                   exactly when it was most wanted. A daily call settles it, and
                   yesterday's close cannot change during the session, so it is
                   fetched once per instrument per day. */
                // snapshot() returns Map<String,Object>, so the value is typed
                // Object here; pattern-match rather than cast blindly.
                if (ticks.get(key) instanceof Map<?, ?> existing
                        && existing.get("previousClose") == null) {
                    Double previous = previousClose(exchange, scrip);
                    if (previous != null) {
                        Map<String, Object> merged = new LinkedHashMap<>();
                        existing.forEach((name, value) -> merged.put(String.valueOf(name), value));
                        merged.put("previousClose", previous);
                        ticks.put(key, merged);
                    }
                }
            }
        }

        // Return prices keyed by SYMBOL, with one entry per exchange, so the UI
        // does not have to know anything about feed key construction.
        Map<String, Object> prices = new LinkedHashMap<>();
        keysBySymbol.forEach((symbol, perExchange) -> {
            Map<String, Object> bySegment = new LinkedHashMap<>();
            perExchange.forEach((exchange, key) -> {
                Object tick = ticks.get(key);
                if (tick != null) bySegment.put(exchange, tick);
            });
            if (!bySegment.isEmpty()) prices.put(symbol, bySegment);
        });

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("prices", prices);
        out.put("watching", allKeys.size());
        out.put("feed", feed.status());
        return out;
    }

    @GetMapping("/status")
    public Map<String, Object> status(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        feed.ensureConnected();
        return feed.status();
    }

    /**
     * Feed key for a symbol on an exchange, e.g. RELIANCE on NC -> "NC2885".
     *
     * BSE codes are read from company.bse_scrip_code when present, since the BSE
     * master uses different codes for the same company and resolving by ticker
     * alone is unreliable there.
     */
    /** exchange+scrip -> last close, cached briefly so a screen refresh is one call. */
    private final Map<String, Object[]> closeCache = new ConcurrentHashMap<>();
    /** Bars do not change after the close, so this can be generous. */
    private static final long CLOSE_CACHE_MS = 60_000;

    /**
     * Last completed bar for an instrument, plus the previous day's close.
     *
     * Uses the same minute-bar endpoint the ingestion uses, so the parsing is
     * shared and already proven against real responses. Returns null rather
     * than a zero price when nothing can be read -- an empty cell is honest,
     * a price of 0 is not.
     */
    private Map<String, Object> lastClose(String exchange, String scrip) {
        String cacheKey = exchange + scrip;
        Object[] cached = closeCache.get(cacheKey);
        long now = System.currentTimeMillis();
        if (cached != null && now - (Long) cached[1] < CLOSE_CACHE_MS) {
            @SuppressWarnings("unchecked")
            Map<String, Object> hit = (Map<String, Object>) cached[0];
            return hit;
        }
        try {
            List<com.stockapp.backend.ingest.HistoricalIngestService.Bar> bars =
                    com.stockapp.backend.ingest.HistoricalIngestService.parseBars(
                            sharekhan.historical(exchange, scrip, "1minute"));
            if (bars.isEmpty()) return null;

            var last = bars.get(0);
            for (var bar : bars) if (bar.timestamp().isAfter(last.timestamp())) last = bar;

            // Previous close: latest bar from an earlier date in the same
            // response, which is what today's change is measured against.
            java.time.LocalDate lastDay = last.timestamp().toLocalDate();
            Double previous = null;
            java.time.LocalDateTime best = null;
            for (var bar : bars) {
                if (!bar.timestamp().toLocalDate().isBefore(lastDay)) continue;
                if (best == null || bar.timestamp().isAfter(best)) {
                    best = bar.timestamp();
                    previous = bar.close();
                }
            }

            Map<String, Object> quote = new LinkedHashMap<>();
            quote.put("ltp", last.close());
            quote.put("previousClose", previous);
            quote.put("source", "close");          // not a live tick
            quote.put("asOf", last.timestamp().toString());
            quote.put("receivedAt", java.time.Instant.now().toString());
            closeCache.put(cacheKey, new Object[]{quote, now});
            return quote;
        } catch (Exception ignored) {
            return null;
        }
    }

    /** exchange+scrip -> yesterday's close, valid for the whole trading day. */
    private final Map<String, Double> previousCloseCache = new ConcurrentHashMap<>();
    private volatile java.time.LocalDate previousCloseDay;

    /**
     * The last close BEFORE today, on the given exchange.
     *
     * Works for NSE and BSE identically -- the same daily endpoint serves both,
     * only the exchange code differs, so a BSE-held stock is compared against
     * the BSE close rather than the NSE one. Comparing across venues would
     * produce a small but permanent error in today's change.
     */
    private Double previousClose(String exchange, String scrip) {
        java.time.LocalDate today = java.time.LocalDate.now(java.time.ZoneId.of("Asia/Kolkata"));
        // One cache generation per day: yesterday's close is fixed for the
        // session, but must not survive into tomorrow.
        if (!today.equals(previousCloseDay)) {
            previousCloseCache.clear();
            previousCloseDay = today;
        }
        String cacheKey = exchange + scrip;
        Double cached = previousCloseCache.get(cacheKey);
        if (cached != null) return cached;

        try {
            List<com.stockapp.backend.ingest.HistoricalIngestService.Bar> bars =
                    com.stockapp.backend.ingest.HistoricalIngestService.parseBars(
                            sharekhan.historical(exchange, scrip, "daily"));
            if (bars.isEmpty()) return null;

            // Latest bar strictly before today. Using "second from last" would
            // break on a holiday or a day with no trades in this instrument.
            java.time.LocalDateTime best = null;
            Double close = null;
            for (var bar : bars) {
                if (!bar.timestamp().toLocalDate().isBefore(today)) continue;
                if (best == null || bar.timestamp().isAfter(best)) {
                    best = bar.timestamp();
                    close = bar.close();
                }
            }
            if (close != null) previousCloseCache.put(cacheKey, close);
            return close;
        } catch (Exception ignored) {
            return null;
        }
    }

    private String feedKeyFor(String symbol, String exchange) {
        String cacheKey = exchange + "|" + symbol;
        String cached = feedKeyCache.get(cacheKey);
        if (cached != null) return cached;

        String scrip = null;
        if ("BC".equals(exchange)) {
            try {
                scrip = jdbc.queryForObject(
                        "SELECT bse_scrip_code FROM company WHERE symbol = ? AND bse_scrip_code IS NOT NULL "
                      + "AND bse_scrip_code <> '' LIMIT 1", String.class, symbol);
            } catch (Exception ignored) { /* not stored yet */ }
        }
        if (scrip == null) {
            try {
                Map<String, String> master = sharekhan.instruments(exchange);
                scrip = master.get(symbol);
                if (scrip == null) scrip = master.get(symbol.replace("_", "&"));
            } catch (Exception ignored) { return null; }
        }
        if (scrip == null) return null;
        String key = exchange + scrip;
        feedKeyCache.put(cacheKey, key);
        return key;
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
