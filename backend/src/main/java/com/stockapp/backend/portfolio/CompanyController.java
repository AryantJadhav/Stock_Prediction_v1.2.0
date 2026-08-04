package com.stockapp.backend.portfolio;

import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Map;

/**
 * The tradable universe, read from the company table.
 *
 * The frontend previously carried four hard-coded symbols, so the watchlist
 * showed four stocks regardless of the 519 in the database. Serving the list
 * from the same table the ingestion writes to means the two cannot disagree:
 * add a company and it appears, with no frontend change.
 */
@RestController
@RequestMapping("/api")
public class CompanyController {

    private final JdbcTemplate jdbc;
    private final AuthService auth;

    public CompanyController(JdbcTemplate jdbc, AuthService auth) {
        this.jdbc = jdbc;
        this.auth = auth;
    }

    @GetMapping("/companies")
    public Map<String, Object> companies(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        try {
            List<Map<String, Object>> rows = jdbc.queryForList(
                    "SELECT company_id, symbol, company_name, sector, industry, scrip_code "
                  + "FROM company ORDER BY symbol");
            return Map.of("count", rows.size(), "companies", rows);
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                    "Could not read the company table: " + error.getMessage());
        }
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
