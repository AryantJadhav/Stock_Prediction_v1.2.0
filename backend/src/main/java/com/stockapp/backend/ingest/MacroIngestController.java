package com.stockapp.backend.ingest;

import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Map;

/** Endpoints for the commodity / currency / index download. */
@RestController
@RequestMapping("/api/macro")
public class MacroIngestController {

    private final MacroIngestService service;
    private final MacroInstrumentService instruments;
    private final AuthService auth;

    public MacroIngestController(MacroIngestService service, MacroInstrumentService instruments,
                                 AuthService auth) {
        this.service = service;
        this.instruments = instruments;
        this.auth = auth;
    }

    /**
     * Resolve the current instrument set without downloading anything.
     *
     * Useful on its own: it shows which futures contract is currently near month
     * and when it expires, which is the part most likely to surprise.
     */
    @PostMapping("/refresh")
    public Map<String, Object> refresh(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        List<MacroInstrumentService.Instrument> discovered = instruments.discover();
        return Map.of("discovered", discovered.size(), "instruments", instruments.sync(discovered));
    }

    @GetMapping("/instruments")
    public List<Map<String, Object>> registry(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return instruments.registry();
    }

    /**
     * Fetch one instrument at one interval and report what came back.
     *
     * Exists because "0 bars" has several very different causes -- wrong scrip
     * code, a segment with no historical entitlement, an interval the segment
     * does not accept, or a contract that genuinely stopped trading -- and they
     * are indistinguishable from the outside. This isolates a single request so
     * the cause can be identified without re-running a 60-instrument download.
     */
    @GetMapping("/probe")
    public Map<String, Object> probe(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @org.springframework.web.bind.annotation.RequestParam String exchange,
            @org.springframework.web.bind.annotation.RequestParam String scrip,
            @org.springframework.web.bind.annotation.RequestParam(defaultValue = "daily") String interval) {
        auth.requireUsername(bearer(authorization));
        Map<String, Object> out = new java.util.LinkedHashMap<>();
        out.put("exchange", exchange);
        out.put("scrip", scrip);
        out.put("interval", interval);
        try {
            org.json.JSONObject payload = service.raw(exchange, scrip, interval);
            HistoricalIngestService.Sample sample = HistoricalIngestService.sample(payload);
            out.put("ok", true);
            out.put("bars", sample.bars());
            out.put("intraday", sample.intraday());
            out.put("first", sample.first());
            out.put("last", sample.last());
            out.put("message", String.valueOf(payload.opt("message")));
            out.put("status", String.valueOf(payload.opt("status")));
        } catch (Throwable error) {
            out.put("ok", false);
            out.put("error", error.getClass().getSimpleName() + ": " + error.getMessage());
        }
        return out;
    }

    @PostMapping("/download")
    public Map<String, Object> download(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        if (!service.start()) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                    "A macro download is already running.");
        }
        return Map.of("started", true);
    }

    @GetMapping("/progress")
    public MacroIngestService.Progress progress(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return service.progress();
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
