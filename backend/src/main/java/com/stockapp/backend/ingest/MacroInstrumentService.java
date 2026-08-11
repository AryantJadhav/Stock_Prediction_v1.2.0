package com.stockapp.backend.ingest;

import com.stockapp.backend.sharekhan.SharekhanService;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Registry of the non-equity instruments: commodities, currencies and indices.
 *
 * These need their own handling for one reason: MCX and currency instruments are
 * FUTURES. "CRUDEOIL" is not one instrument, it is a new monthly contract each
 * time the last one expires, each with its own scrip code. A single symbol
 * therefore maps to a different code depending on the date, and any code stored
 * permanently would stop returning data within weeks.
 *
 * Indices are the opposite -- one permanent scrip code, no expiry -- and are
 * included here rather than in `company` because they are not companies and
 * carry no sector, industry or market cap.
 *
 * All field names and values below were read from a live instrument-master dump
 * (backend/data/instruments/*.json), not guessed.
 */
@Service
public class MacroInstrumentService {

    /** Sharekhan's expiry format, e.g. "19/08/2026". Single letters: not zero-padded. */
    private static final DateTimeFormatter EXPIRY = DateTimeFormatter.ofPattern("d/M/yyyy");

    /**
     * MCX commodities to track, by exact trading symbol.
     *
     * Exact match matters: the master holds both "CRUDEOIL" (lot size 100) and
     * "CRUDEOILM" (the mini contract, lot size 10). A prefix or contains match
     * would pick up the mini contract, which is a different, thinner market.
     */
    private static final List<String> COMMODITIES = List.of("CRUDEOIL", "GOLD", "SILVER", "NATURALGAS");

    /**
     * Currency futures on the RN segment.
     *
     * GBPINR and EURINR removed: both returned an empty body on every attempt.
     * NSE currency futures other than USDINR trade very thinly, and a contract
     * with no trades in the window yields nothing to store -- so each cost a
     * request per run and produced a failure line for a symbol that was never
     * going to contribute data.
     *
     * If JPYINR behaves the same way, USDINR is the only currency worth
     * carrying, which is also the only one with a real macro link to Indian
     * equities.
     */
    private static final List<String> CURRENCIES = List.of("USDINR", "JPYINR");

    /** instType values seen in the masters. */
    private static final String MCX_FUTURE = "FS";       // MCX future ("OS" is an option)
    private static final String CURRENCY_FUTURE = "FUTCUR";  // ("OPTCUR" is an option)

    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;

    public MacroInstrumentService(SharekhanService sharekhan, JdbcTemplate jdbc) {
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
    }

    // ------------------------------------------------------------------ schema

    public void ensureRegistry() {
        jdbc.execute("CREATE TABLE IF NOT EXISTS instrument ("
                + "instrument_id INT AUTO_INCREMENT PRIMARY KEY,"
                + "symbol VARCHAR(64) NOT NULL,"
                + "category VARCHAR(16) NOT NULL,"      // COMMODITY | CURRENCY | INDEX
                + "exchange VARCHAR(4) NOT NULL,"       // NC | BC | RN | MX
                + "inst_type VARCHAR(16),"
                + "group_name VARCHAR(96),"
                + "scrip_code VARCHAR(32),"             // near-month code for futures
                + "expiry DATE NULL,"                   // null for indices
                + "table_name VARCHAR(80) NOT NULL,"
                + "updated_at DATETIME,"
                + "UNIQUE KEY uq_instrument (category, symbol)"
                + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
    }

    /**
     * Table name for an instrument.
     *
     * Prefixed by category on purpose. The equity tables live in the same
     * database and are named from ticker symbols, and there are genuine
     * collisions: "SILVER" is both an MCX commodity and the ticker of a Birla
     * silver ETF on NSE. Without the prefix the commodity would overwrite the
     * ETF's bars, and nothing would report an error.
     */
    static String tableFor(String category, String symbol) {
        String prefix = switch (category) {
            case "COMMODITY" -> "com_";
            case "CURRENCY" -> "cur_";
            default -> "idx_";
        };
        return prefix + symbol.toLowerCase().replaceAll("[^a-z0-9]", "");
    }

    public void ensurePriceTable(String table) {
        jdbc.execute("CREATE TABLE IF NOT EXISTS `" + table + "` ("
                + "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                + "instrument_id INT NULL,"
                + "date DATETIME NOT NULL,"
                + "open DECIMAL(18,4) NOT NULL,"
                + "high DECIMAL(18,4) NOT NULL,"
                + "low DECIMAL(18,4) NOT NULL,"
                + "close DECIMAL(18,4) NOT NULL,"
                + "volume BIGINT DEFAULT 0,"
                // Which contract produced this bar. Futures prices jump at a
                // roll -- the new contract trades at a different level, and that
                // step is not a market move. Without this column a model would
                // read the roll as a real price shock; with it, roll boundaries
                // are detectable and can be adjusted for.
                + "contract_expiry DATE NULL,"
                + "UNIQUE KEY uq_bar (date),"
                + "KEY idx_instrument (instrument_id)"
                + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
    }

    // ---------------------------------------------------------------- discovery

    /** One instrument as it should be recorded today. */
    public record Instrument(String symbol, String category, String exchange, String instType,
                             String groupName, String scripCode, LocalDate expiry, String table) { }

    /**
     * Work out the current instrument set from the live masters.
     *
     * For futures this means picking the near-month contract; for indices it is
     * a straight listing.
     */
    public List<Instrument> discover() {
        List<Instrument> found = new ArrayList<>();
        LocalDate today = LocalDate.now(java.time.ZoneId.of("Asia/Kolkata"));

        found.addAll(nearMonth(SharekhanService.MCX, MCX_FUTURE, COMMODITIES, "COMMODITY", today));
        found.addAll(nearMonth("RN", CURRENCY_FUTURE, CURRENCIES, "CURRENCY", today));
        found.addAll(indices("NC"));
        found.addAll(indices("BC"));
        return found;
    }

    /**
     * Days before expiry at which to roll to the next contract.
     *
     * A contract's final days are thin: traders have already moved on, so prices
     * are erratic and some sessions have no trades at all. Observed directly --
     * the GOLD contract expiring 05/08 returned nothing for 03/08, while CRUDEOIL
     * (expiring 19/08) returned a full set for the same day.
     */
    private static final int ROLL_BUFFER_DAYS = 3;

    /**
     * Pick the contract that is actually liquid for each wanted symbol.
     *
     * Two rules, both learned from real instrument data rather than assumed:
     *
     * 1. Skip anything expiring within ROLL_BUFFER_DAYS. The last days of a
     *    contract are thin or dead.
     *
     * 2. Among the remaining contracts, take the LAST expiry in the earliest
     *    month that has one -- not simply the nearest expiry.
     *
     * Rule 2 is the important one. NSE currency lists WEEKLY futures alongside
     * monthlies: USDINR has expiries on 07/08, 14/08, 21/08 and then the August
     * monthly. The weeklies barely trade -- picking the nearest expiry chose a
     * weekly contract, and Sharekhan returned an empty (non-JSON) body for it,
     * which is why all four currency pairs stored zero bars. Taking the last
     * expiry within a month selects the monthly contract, where the volume is.
     *
     * For MCX commodities there is normally one contract per month, so rule 2 is
     * a no-op there and rule 1 does the work.
     */
    private List<Instrument> nearMonth(String exchange, String futureType, List<String> wanted,
                                       String category, LocalDate today) {
        JSONArray rows = rowsFor(exchange);
        if (rows == null) return List.of();
        LocalDate earliest = today.plusDays(ROLL_BUFFER_DAYS);

        // symbol -> (year-month -> latest contract in that month)
        Map<String, Map<java.time.YearMonth, Instrument>> byMonth = new LinkedHashMap<>();

        for (int index = 0; index < rows.length(); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;

            String symbol = text(row, "tradingSymbol");
            if (symbol == null || !wanted.contains(symbol)) continue;
            if (!futureType.equals(text(row, "instType"))) continue;
            // Futures carry no strike. Options in these segments do, and an
            // option would otherwise look like a valid contract.
            if (row.optDouble("strike", 0d) != 0d) continue;
            if (!"FUT".equalsIgnoreCase(String.valueOf(row.opt("optionType")))) continue;

            LocalDate expiry = expiryOf(row);
            if (expiry == null || expiry.isBefore(earliest)) continue;

            Instrument candidate = new Instrument(symbol, category, exchange,
                    futureType, text(row, "groupName"), String.valueOf(row.opt("scripCode")),
                    expiry, tableFor(category, symbol));
            java.time.YearMonth month = java.time.YearMonth.from(expiry);
            Map<java.time.YearMonth, Instrument> months =
                    byMonth.computeIfAbsent(symbol, key -> new LinkedHashMap<>());
            Instrument held = months.get(month);
            if (held == null || expiry.isAfter(held.expiry())) months.put(month, candidate);
        }

        List<Instrument> chosen = new ArrayList<>();
        for (Map<java.time.YearMonth, Instrument> months : byMonth.values()) {
            months.values().stream()
                    .min(java.util.Comparator.comparing(Instrument::expiry))
                    .ifPresent(chosen::add);
        }
        return chosen;
    }

    /**
     * Every index on a cash segment.
     *
     * Identified by groupName, which is how the master marks them: "Broad Market
     * Indices", "Sectoral Indices", "Thematic Indices", "Strategy Indices".
     * India VIX sits under "Strategy Indices" and is picked up by the same rule
     * rather than needing a special case.
     */
    private List<Instrument> indices(String exchange) {
        JSONArray rows = rowsFor(exchange);
        if (rows == null) return List.of();
        Map<String, Instrument> found = new LinkedHashMap<>();

        for (int index = 0; index < rows.length(); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;
            String group = text(row, "groupName");
            if (group == null || !group.toLowerCase().endsWith("indices")) continue;
            String symbol = text(row, "tradingSymbol");
            if (symbol == null) continue;

            found.putIfAbsent(symbol, new Instrument(symbol, "INDEX", exchange,
                    text(row, "instType"), group, String.valueOf(row.opt("scripCode")),
                    null, tableFor("INDEX", symbol)));
        }
        return List.copyOf(found.values());
    }

    private JSONArray rowsFor(String exchange) {
        JSONObject payload = sharekhan.activeScripts(exchange);
        Object data = payload.opt("data");
        return data instanceof JSONArray array ? array : null;
    }

    private LocalDate expiryOf(JSONObject row) {
        String raw = text(row, "expiry");
        if (raw == null) return null;
        try {
            return LocalDate.parse(raw, EXPIRY);
        } catch (Exception ignored) {
            return null;
        }
    }

    private String text(JSONObject row, String key) {
        Object value = row.opt(key);
        if (value == null || value == JSONObject.NULL) return null;
        String out = String.valueOf(value).trim();
        return out.isEmpty() || "null".equals(out) ? null : out;
    }

    // ------------------------------------------------------------------ persist

    /** Write the discovered set into the registry and return it with ids attached. */
    public List<Map<String, Object>> sync(List<Instrument> discovered) {
        ensureRegistry();
        for (Instrument instrument : discovered) {
            jdbc.update("INSERT INTO instrument "
                      + "(symbol, category, exchange, inst_type, group_name, scrip_code, expiry, table_name, updated_at) "
                      + "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NOW()) "
                      + "ON DUPLICATE KEY UPDATE "
                      // scrip_code and expiry are the fields that MOVE: each roll
                      // gives the same symbol a new contract. Everything else is
                      // refreshed too so a renamed group is picked up.
                      + "exchange = VALUES(exchange), inst_type = VALUES(inst_type), "
                      + "group_name = VALUES(group_name), scrip_code = VALUES(scrip_code), "
                      + "expiry = VALUES(expiry), table_name = VALUES(table_name), updated_at = NOW()",
                    instrument.symbol(), instrument.category(), instrument.exchange(),
                    instrument.instType(), instrument.groupName(), instrument.scripCode(),
                    instrument.expiry() == null ? null : java.sql.Date.valueOf(instrument.expiry()),
                    instrument.table());
            ensurePriceTable(instrument.table());
        }
        return jdbc.queryForList(
                "SELECT instrument_id, symbol, category, exchange, scrip_code, expiry, table_name "
              + "FROM instrument ORDER BY category, symbol");
    }

    public List<Map<String, Object>> registry() {
        ensureRegistry();
        return jdbc.queryForList(
                "SELECT instrument_id, symbol, category, exchange, scrip_code, expiry, table_name "
              + "FROM instrument ORDER BY category, symbol");
    }
}
