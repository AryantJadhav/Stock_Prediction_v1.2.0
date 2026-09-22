package com.stockapp.backend.universe;

import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.LinkedHashMap;
import java.util.Map;

/** Scan the NSE master for tradable equities, and add them to the universe. */
@RestController
@RequestMapping("/api/universe")
public class UniverseController {

    private final UniverseService universe;
    private final AuthService auth;

    public UniverseController(UniverseService universe, AuthService auth) {
        this.universe = universe;
        this.auth = auth;
    }

    /**
     * Classify the master and report. Writes nothing.
     *
     * Separate from /add on purpose: the exclusion counts are the part worth
     * reading before anything is committed. Two filter bugs were caught exactly
     * this way -- asset managers excluded on the word "AMC", and Brainbees
     * excluded because "BrainBEES" contains the ETF suffix "BEES". Neither
     * would have been visible in a list of what was kept.
     */
    @PostMapping("/scan")
    public Map<String, Object> scan(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam(defaultValue = "NC") String exchange) {
        auth.requireUsername(bearer(authorization));
        UniverseService.ScanResult result = universe.scan(exchange);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("exchange", exchange);
        out.put("instrumentsInMaster", result.instruments());
        out.put("alreadyHeld", result.alreadyHeld());
        out.put("candidates", result.candidates());
        out.put("excludedByReason", result.excludedByReason());
        out.put("sample", result.sample());
        long withIndustry = result.all().stream().filter(c -> c.industry() != null).count();
        out.put("candidatesWithIndustry", withIndustry);
        if (withIndustry < result.candidates()) {
            out.put("industryNote", (result.candidates() - withIndustry)
                    + " candidates carry no industry label and will fall into the "
                    + "shared UNKNOWN bucket in the sector embedding.");
        }
        return out;
    }

    /** Insert the scanned candidates and create their price tables. */
    @PostMapping("/add")
    public Map<String, Object> add(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam(defaultValue = "NC") String exchange,
            @RequestParam(defaultValue = "0") int limit) {
        auth.requireUsername(bearer(authorization));
        // Rescanned rather than taking a list from the client: the master is
        // authoritative and may have changed since the scan, and accepting
        // symbols from a request would let anything be inserted.
        UniverseService.ScanResult result = universe.scan(exchange);
        return universe.add(result.all(), limit);
    }

    /** How many symbols actually hold bars. */
    @GetMapping("/coverage")
    public Map<String, Object> coverage(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return universe.coverage();
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
