package com.stockapp.backend.ingest;

import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.Map;

/**
 * Endpoints behind the "Download historical data" button.
 *
 * The pull runs in the background and the UI polls /progress, rather than the
 * request blocking for the length of a 519-symbol download -- which would
 * exceed any sane HTTP timeout and give the user no feedback in the meantime.
 */
@RestController
@RequestMapping("/api/ingest")
public class HistoricalIngestController {

    private final HistoricalIngestService service;
    private final AuthService auth;
    private final JdbcTemplate jdbc;
    private final IntervalProbe probe;

    public HistoricalIngestController(HistoricalIngestService service, AuthService auth,
                                      JdbcTemplate jdbc, IntervalProbe probe) {
        this.service = service;
        this.auth = auth;
        this.jdbc = jdbc;
        this.probe = probe;
    }

    /**
     * Re-run interval discovery and show what each candidate returned.
     *
     * Useful when Sharekhan changes behaviour or the stored value stops working:
     * the attempt list makes it obvious whether the account simply has no
     * intraday entitlement (every candidate returns 0) or one particular
     * spelling is now required.
     */
    @PostMapping("/probe-interval")
    public IntervalProbe.ProbeResult probeInterval(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return probe.probe();
    }

    /** The interval currently in use, if one has been established. */
    @GetMapping("/interval")
    public Map<String, Object> interval(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return Map.of("interval", probe.stored().orElse(""),
                      "discovered", probe.stored().isPresent());
    }

    @PostMapping("/historical")
    public Map<String, Object> start(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam(defaultValue = "auto") String interval) {
        auth.requireUsername(bearer(authorization));
        boolean started = service.start(interval);
        if (!started) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                    "A download is already running. Watch its progress rather than starting a second one.");
        }
        return Map.of("started", true, "interval", interval);
    }

    @GetMapping("/progress")
    public HistoricalIngestService.Progress progress(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return service.progress();
    }

    /** How much minute data is already stored, so the button can report before/after. */
    @GetMapping("/coverage")
    public Map<String, Object> coverage(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        try {
            // information_schema is used deliberately: counting rows across 519
            // tables with UNION would be far slower, and an approximate row
            // count is fine for a coverage indicator.
            Map<String, Object> summary = jdbc.queryForMap(
                    "SELECT COUNT(*) AS tables_present, COALESCE(SUM(table_rows), 0) AS approx_rows "
                  + "FROM information_schema.tables WHERE table_schema = DATABASE()");
            Integer companies = jdbc.queryForObject("SELECT COUNT(*) FROM company", Integer.class);
            return Map.of("companies", companies == null ? 0 : companies,
                          "tablesPresent", summary.get("tables_present"),
                          "approxBars", summary.get("approx_rows"));
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                    "Market database unreachable: " + error.getMessage());
        }
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
