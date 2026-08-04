package com.stockapp.backend.portfolio;

import com.stockapp.backend.auth.AuthService;
import com.stockapp.backend.ingest.HistoricalIngestService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.http.HttpHeaders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.time.Instant;
import java.time.LocalDate;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Live prices, straight from Sharekhan. Nothing is read from the database.
 *
 * The earlier version served prices from our own ingested minute bars, which
 * made them as stale as the last download -- useless for watching the market.
 * This asks the broker for the current session's minute data and takes the most
 * recent bar, so a price is at most a minute old.
 *
 * The short cache is not storage, it is rate-limit protection: the holdings
 * screen refreshes every 60s and several columns derive from the same price, so
 * without it one screen refresh would fire the same request repeatedly. Cached
 * entries live for seconds and never touch disk.
 */
@RestController
@RequestMapping("/api")
public class QuoteController {

    /** How long a fetched price may be reused. Short enough to look live. */
    private static final long CACHE_MS = 10_000;

    private final SharekhanService sharekhan;
    private final AuthService auth;

    private record Cached(Map<String, Object> quote, long at) { }
    private final Map<String, Cached> cache = new ConcurrentHashMap<>();

    public QuoteController(SharekhanService sharekhan, AuthService auth) {
        this.sharekhan = sharekhan;
        this.auth = auth;
    }

    @GetMapping("/quotes")
    public Map<String, Object> quotes(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam String symbols,
            @RequestParam(defaultValue = "NC") String exchange) {
        auth.requireUsername(bearer(authorization));

        Map<String, String> master;
        try {
            master = sharekhan.instruments(exchange);
        } catch (Exception error) {
            return Map.of("quotes", Map.of(), "count", 0,
                    "error", "Instrument master unavailable: " + error.getMessage());
        }

        Map<String, Object> out = new LinkedHashMap<>();
        long now = System.currentTimeMillis();
        for (String raw : symbols.split("\\s*,\\s*")) {
            String symbol = raw.trim().toUpperCase();
            if (symbol.isEmpty()) continue;

            Cached hit = cache.get(symbol);
            if (hit != null && now - hit.at() < CACHE_MS) { out.put(symbol, hit.quote()); continue; }

            // Sanitised names (M_M) come back from some callers; the master
            // holds the real ticker (M&M).
            String scrip = master.get(symbol);
            if (scrip == null) scrip = master.get(symbol.replace("_", "&"));
            if (scrip == null) continue;

            try {
                List<HistoricalIngestService.Bar> bars = HistoricalIngestService.parseBars(
                        sharekhan.historical(exchange, scrip, "1minute"));
                if (bars.isEmpty()) continue;

                HistoricalIngestService.Bar last = bars.get(bars.size() - 1);
                for (var bar : bars) if (bar.timestamp().isAfter(last.timestamp())) last = bar;

                // Previous close: last bar of the most recent earlier date in the
                // same response. Today's change is measured against it.
                LocalDate today = last.timestamp().toLocalDate();
                Double previous = null;
                java.time.LocalDateTime bestStamp = null;
                for (var bar : bars) {
                    if (!bar.timestamp().toLocalDate().isBefore(today)) continue;
                    if (bestStamp == null || bar.timestamp().isAfter(bestStamp)) {
                        bestStamp = bar.timestamp();
                        previous = bar.close();
                    }
                }

                Map<String, Object> quote = new LinkedHashMap<>();
                quote.put("ltp", last.close());
                quote.put("open", last.open());
                quote.put("high", last.high());
                quote.put("low", last.low());
                quote.put("previousClose", previous);
                quote.put("asOf", last.timestamp().toString());
                quote.put("fetchedAt", Instant.now().toString());

                cache.put(symbol, new Cached(quote, now));
                out.put(symbol, quote);
            } catch (Exception ignored) {
                // Omitted rather than zeroed: a missing price must show as "-",
                // never as a price of 0 that looks real.
            }
        }
        return Map.of("quotes", out, "count", out.size(), "live", true);
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
