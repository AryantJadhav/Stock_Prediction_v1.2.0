package com.stockapp.backend.live;

import com.stockapp.backend.auth.AuthService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.http.HttpHeaders;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Attach BSE scrip codes to the existing companies.
 *
 * Interpreting "add BSE data" as a SECOND LISTING of the companies already
 * tracked, rather than a separate universe: these are the same businesses, and
 * what the holdings screen needs is a BSE price beside the NSE one for the same
 * row. Creating parallel BSE company records would duplicate every sector,
 * industry and index membership for no gain.
 *
 * BSE codes are stored on the company row rather than resolved on demand
 * because the BSE master runs to 15,000 instruments and scanning it per price
 * request would be wasteful.
 */
@RestController
@RequestMapping("/api/bse")
public class BseResolveController {

    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;
    private final AuthService auth;

    public BseResolveController(SharekhanService sharekhan, JdbcTemplate jdbc, AuthService auth) {
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
        this.auth = auth;
    }

    @PostMapping("/resolve")
    public Map<String, Object> resolve(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));

        // Added here rather than in a migration script so the feature works on a
        // fresh database without a separate manual step.
        try {
            Integer present = jdbc.queryForObject(
                    "SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = DATABASE() "
                  + "AND table_name = 'company' AND column_name = 'bse_scrip_code'", Integer.class);
            if (present == null || present == 0) {
                jdbc.execute("ALTER TABLE company ADD COLUMN bse_scrip_code VARCHAR(32) NULL");
            }
        } catch (Exception error) {
            return Map.of("error", "Could not add bse_scrip_code column: " + error.getMessage());
        }

        Map<String, String> master;
        try {
            master = sharekhan.instruments("BC");
        } catch (Exception error) {
            return Map.of("error", "BSE instrument master unavailable: " + error.getMessage());
        }

        List<Map<String, Object>> companies = jdbc.queryForList("SELECT symbol FROM company ORDER BY symbol");
        int matched = 0;
        List<String> missing = new ArrayList<>();
        for (Map<String, Object> row : companies) {
            String symbol = String.valueOf(row.get("symbol")).toUpperCase();
            String code = master.get(symbol);
            // Same '&' handling as the NSE resolution: sanitised names (M_M)
            // must find the real ticker (M&M), and only when it truly exists.
            if (code == null && symbol.contains("_")) code = master.get(symbol.replace("_", "&"));
            if (code == null) { missing.add(symbol); continue; }
            jdbc.update("UPDATE company SET bse_scrip_code = ? WHERE symbol = ?", code, row.get("symbol"));
            matched++;
        }
        return Map.of(
                "companies", companies.size(),
                "matched", matched,
                "missing", missing.size(),
                "missingSymbols", missing.size() > 40 ? missing.subList(0, 40) : missing,
                "note", "Symbols missing from BSE are normally NSE-only listings, not errors.");
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
