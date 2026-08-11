package com.stockapp.backend.universe;

import com.stockapp.backend.sharekhan.SharekhanService;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Pattern;

/**
 * Expands the tradable universe from the NSE instrument master.
 *
 * The `EQ` series is not what its name suggests. Alongside common stock it
 * carries ETFs, mutual fund units, sovereign gold bonds, government securities
 * and REITs -- all on the same series, none distinguishable by instType alone.
 * Taking the raw EQ list as "stocks" would put liquid-fund NAVs and gold-bond
 * prices into an equity model.
 *
 * Reads the master live rather than a saved dump: listings change weekly, and a
 * stale file quietly reintroduces delisted names.
 */
@Service
public class UniverseService {

    // ── ISIN prefixes ───────────────────────────────────────────────────────
    // The only authoritative signal here, because the depository assigns it
    // rather than it being inferred from a name.
    //   INE...  operating company equity
    //   INF...  mutual fund / ETF unit
    //   IN00/IN9  government security, sovereign gold bond
    private static final Pattern EQUITY_ISIN = Pattern.compile("^INE", Pattern.CASE_INSENSITIVE);
    private static final Pattern FUND_ISIN = Pattern.compile("^INF", Pattern.CASE_INSENSITIVE);
    private static final Pattern GOVERNMENT_ISIN = Pattern.compile("^IN(00|9)", Pattern.CASE_INSENSITIVE);

    /**
     * Name markers, applied ONLY where the ISIN cannot decide.
     *
     * "AMC" is deliberately absent: HDFCAMC and ABSLAMC are listed asset
     * managers, not fund units, and a name rule excluded both. Matching is
     * word-bounded because "BEES" inside "BRAINBEES" is not an ETF -- that is
     * how FIRSTCRY was lost.
     */
    private static final List<String> FUND_MARKERS =
            List.of("ETF", "BEES", "MUTUAL FUND", "INDEX FUND", "LIQUID", "GILT", "FOF", "BHARAT BOND");
    private static final List<String> GOVERNMENT_MARKERS =
            List.of("GOLDBONDS", "GOLD BONDS", "SGB", "GOI LOAN", "GOVT STOCK");

    /**
     * instType values excluded, with the reason each matters:
     *   GB  sovereign gold bond
     *   SM/ST  SME platform -- separate market, different lot sizes and tick
     *          rules, so a different microstructure regime
     *   BE/BZ  trade-for-trade -- delivery only, NO INTRADAY squaring off, so
     *          untradable by a tactical model even when the data flows
     *   GS  government securities
     */
    private static final Set<String> EXCLUDED_TYPES = Set.of("GB", "SM", "ST", "BE", "BZ", "GS", "MF");

    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;

    public UniverseService(SharekhanService sharekhan, JdbcTemplate jdbc) {
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
    }

    public record Candidate(String symbol, String companyName, String isin,
                            String scripCode, String industry) { }

    public record ScanResult(int instruments, int candidates, int alreadyHeld,
                             Map<String, Integer> excludedByReason,
                             List<Candidate> sample, List<Candidate> all) { }

    /**
     * Table name for a symbol. Must mirror the ingestion exactly -- every
     * non-alphanumeric stripped. A mismatch creates a table nothing writes to,
     * and the symbol then looks permanently empty. That is precisely why
     * BAJAJ-AUTO appeared to be missing while its data sat in `bajajauto`.
     */
    public static String tableFor(String symbol) {
        return symbol.toLowerCase().replace("&", "").replaceAll("[^a-z0-9_]", "");
    }

    private record Decision(boolean keep, String reason) { }

    private Decision classify(JSONObject row) {
        String instType = text(row, "instType").toUpperCase();
        String name = text(row, "companyName").toUpperCase();
        String symbol = text(row, "tradingSymbol").toUpperCase();
        String isin = text(row, "isinCode").toUpperCase();
        String group = text(row, "groupName");

        if (symbol.isEmpty()) return new Decision(false, "no_trading_symbol");
        if (EXCLUDED_TYPES.contains(instType)) return new Decision(false, "instType=" + instType);
        if (!"EQ".equals(instType)) return new Decision(false, "instType=" + (instType.isEmpty() ? "blank" : instType));
        if (group.toLowerCase().endsWith("indices")) return new Decision(false, "index");

        // ISIN decides, and no name rule may override it.
        if (EQUITY_ISIN.matcher(isin).find()) return new Decision(true, "equity");
        if (GOVERNMENT_ISIN.matcher(isin).find()) return new Decision(false, "government_security_isin");
        if (FUND_ISIN.matcher(isin).find()) return new Decision(false, "fund_isin");

        for (String marker : GOVERNMENT_MARKERS) {
            if (name.contains(marker) || symbol.contains(marker)) {
                return new Decision(false, "government_security_name");
            }
        }
        for (String marker : FUND_MARKERS) {
            if (Pattern.compile("\\b" + Pattern.quote(marker) + "\\b").matcher(name).find()) {
                return new Decision(false, "fund_name");
            }
        }
        return new Decision(false, "undecidable_isin=" + (isin.isEmpty() ? "missing" : isin));
    }

    /** Classify the whole master. Writes nothing. */
    public ScanResult scan(String exchange) {
        JSONObject payload = sharekhan.activeScripts(exchange);
        JSONArray rows = payload.opt("data") instanceof JSONArray array ? array : new JSONArray();

        Set<String> held = heldSymbols();
        Map<String, Integer> reasons = new TreeMap<>();
        List<Candidate> candidates = new ArrayList<>();
        Set<String> seen = new LinkedHashSet<>();

        for (int index = 0; index < rows.length(); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;
            Decision decision = classify(row);
            String symbol = text(row, "tradingSymbol").toUpperCase();

            if (!decision.keep()) {
                reasons.merge(decision.reason(), 1, Integer::sum);
                continue;
            }
            if (!seen.add(symbol)) {
                reasons.merge("duplicate_symbol", 1, Integer::sum);
                continue;
            }
            if (held.contains(symbol)) {
                reasons.merge("already_held", 1, Integer::sum);
                continue;
            }
            String industry = text(row, "industry");
            candidates.add(new Candidate(symbol, text(row, "companyName"), text(row, "isinCode"),
                    String.valueOf(row.opt("scripCode")),
                    industry.isEmpty() || "NA".equals(industry) ? null : industry));
        }

        return new ScanResult(rows.length(), candidates.size(), held.size(), reasons,
                candidates.subList(0, Math.min(15, candidates.size())), candidates);
    }

    /** Insert candidates into `company` and create their price tables. */
    public Map<String, Object> add(List<Candidate> candidates, int limit) {
        List<Candidate> batch = limit > 0 && limit < candidates.size()
                ? candidates.subList(0, limit) : candidates;
        Set<String> held = heldSymbols();

        int inserted = 0, tablesCreated = 0, skipped = 0;
        List<String> failures = new ArrayList<>();

        for (Candidate candidate : batch) {
            if (held.contains(candidate.symbol())) { skipped++; continue; }
            String table = tableFor(candidate.symbol());
            if (table.isEmpty()) {
                // A symbol of only punctuation would map to an empty table name
                // and collide with everything else that does.
                failures.add(candidate.symbol() + ": unusable table name");
                continue;
            }
            try {
                // sector and sub_industry stay NULL. Sharekhan's master carries
                // `industry` but no sector, and inventing one would put a
                // fabricated category into the model's sector embedding. NULL
                // falls into the shared UNKNOWN bucket, which is honest.
                jdbc.update(
                        "INSERT INTO company (symbol, company_name, exchange, industry, scrip_code, isin) "
                      + "VALUES (?, ?, 'NSE', ?, ?, ?) "
                      + "ON DUPLICATE KEY UPDATE "
                      + "company_name = COALESCE(VALUES(company_name), company_name), "
                      + "industry = COALESCE(VALUES(industry), industry), "
                      + "scrip_code = VALUES(scrip_code), "
                      + "isin = COALESCE(VALUES(isin), isin)",
                        candidate.symbol(), blankToNull(candidate.companyName()),
                        candidate.industry(), blankToNull(candidate.scripCode()),
                        blankToNull(candidate.isin()));
                inserted++;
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
                tablesCreated++;
            } catch (Exception error) {
                if (failures.size() < 25) {
                    failures.add(candidate.symbol() + ": " + error.getMessage());
                }
            }
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("requested", batch.size());
        out.put("inserted", inserted);
        out.put("tablesCreated", tablesCreated);
        out.put("skippedAlreadyHeld", skipped);
        out.put("failures", failures);
        out.put("companyTotal", count("SELECT COUNT(*) FROM company"));
        out.put("note", "Press 'Download historical data'. Sharekhan serves roughly "
                + "10 trading days of intraday, so new symbols start shallow and "
                + "deepen with each daily run.");
        return out;
    }

    /** Coverage: which symbols actually hold bars. */
    public Map<String, Object> coverage() {
        List<String> symbols = jdbc.queryForList("SELECT symbol FROM company ORDER BY symbol", String.class);
        Map<String, Long> rowCounts = new LinkedHashMap<>();
        for (Map<String, Object> row : jdbc.queryForList(
                "SELECT table_name, table_rows FROM information_schema.tables "
              + "WHERE table_schema = DATABASE()")) {
            rowCounts.put(String.valueOf(row.get("table_name")).toLowerCase(),
                    row.get("table_rows") == null ? 0L : ((Number) row.get("table_rows")).longValue());
        }

        List<String> empty = new ArrayList<>();
        int withData = 0, noTable = 0;
        for (String symbol : symbols) {
            Long rows = rowCounts.get(tableFor(symbol));
            if (rows == null) noTable++;
            else if (rows > 0) withData++;
            else empty.add(symbol);
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("companies", symbols.size());
        out.put("withData", withData);
        out.put("emptyTable", empty.size());
        out.put("noTable", noTable);
        // Capped: 1,500 symbol names in a status payload helps nobody, and the
        // first few identify the pattern.
        out.put("emptySample", empty.subList(0, Math.min(40, empty.size())));
        out.put("note", "table_rows is an InnoDB estimate — good for 'has any data', "
                + "not for exact counts.");
        return out;
    }

    private Set<String> heldSymbols() {
        Set<String> held = new LinkedHashSet<>();
        try {
            for (String symbol : jdbc.queryForList("SELECT UPPER(symbol) FROM company", String.class)) {
                held.add(symbol);
            }
        } catch (Exception ignored) {
            // An empty company table is a valid starting state.
        }
        return held;
    }

    private long count(String sql) {
        try {
            Long value = jdbc.queryForObject(sql, Long.class);
            return value == null ? 0 : value;
        } catch (Exception error) {
            return 0;
        }
    }

    private String text(JSONObject row, String key) {
        Object value = row.opt(key);
        if (value == null || value == JSONObject.NULL) return "";
        String out = String.valueOf(value).trim();
        return "null".equals(out) ? "" : out;
    }

    private String blankToNull(String value) {
        return value == null || value.isBlank() || "null".equals(value) ? null : value;
    }
}
