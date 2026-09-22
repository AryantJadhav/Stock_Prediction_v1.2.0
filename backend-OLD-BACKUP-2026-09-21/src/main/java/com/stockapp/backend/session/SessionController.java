package com.stockapp.backend.session;

import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.time.LocalDate;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Market state, live buffer status, and a manual consolidation trigger. */
@RestController
@RequestMapping("/api/session")
public class SessionController {

    private final MarketClock clock;
    private final LiveBarAggregator aggregator;
    private final SessionConsolidator consolidator;
    private final AuthService auth;

    public SessionController(MarketClock clock, LiveBarAggregator aggregator,
                             SessionConsolidator consolidator, AuthService auth) {
        this.clock = clock;
        this.aggregator = aggregator;
        this.consolidator = consolidator;
        this.auth = auth;
    }

    @GetMapping("/status")
    public Map<String, Object> status(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("clock", clock.describe());
        out.put("buffer", aggregator.status());
        // Stated explicitly so the UI never has to infer it from the clock and
        // risk disagreeing with the backend about which source is in use.
        out.put("dataSource", clock.useLiveData() ? "live" : "Stock_market_new_data");
        return out;
    }

    public record WatchRequest(List<String> symbols) { }

    /** Choose which symbols are buffered. Kept small: subscriptions are finite. */
    @PostMapping("/watch")
    public Map<String, Object> watch(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestBody WatchRequest request) {
        auth.requireUsername(bearer(authorization));
        aggregator.watch(request == null || request.symbols() == null ? List.of() : request.symbols());
        return aggregator.status();
    }

    /**
     * Run consolidation now.
     *
     * Exists because the 18:00 job can fail for reasons outside its control --
     * an expired token, the exchange feed not yet settled -- and the buffer is
     * deliberately kept when that happens. Without a manual trigger the only
     * recovery would be waiting a day, by which point the token has rolled and
     * today's data is unrecoverable.
     */
    @PostMapping("/consolidate")
    public Map<String, Object> consolidate(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return consolidator.runConsolidation(LocalDate.now(MarketClock.IST));
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
