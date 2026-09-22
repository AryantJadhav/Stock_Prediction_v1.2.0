package com.stockapp.backend.ingest;

import com.stockapp.backend.auth.AuthService;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.http.HttpHeaders;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.stockapp.backend.sharekhan.SharekhanService;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Reports what each Sharekhan market segment actually contains.
 *
 * Why this exists: only "NC" (NSE cash) and "MX" (MCX) are confirmed by
 * Sharekhan's own SDK examples. The codes for currency, indices and the
 * derivative segments are not, and the per-instrument field names -- especially
 * whatever carries a futures EXPIRY -- are undocumented.
 *
 * Selecting a near-month contract requires reading an expiry field. Writing that
 * selection logic against guessed field names is how the equity ingestion lost
 * two days to a parser looking for "timestamp" when the API sends "tradeDate".
 * So: look first, then write the logic against what is actually there.
 *
 * This endpoint changes nothing. It calls getActiveScript for each candidate
 * code, reports whether it worked, how many instruments came back, which field
 * names appear, and a couple of real rows.
 */
@RestController
@RequestMapping("/api/discovery")
public class SegmentDiscoveryController {

    /**
     * Exchange codes, from Sharekhan's own documentation. These are the complete
     * confirmed set, not guesses:
     *
     *   NC = NSE Equity     BC = BSE Equity     RN = NSE Currency
     *   NF = NSE F&O        MX = MCX F&O
     *
     * Worth recording why this list is now hard-coded rather than probed: an
     * earlier version guessed "CD"/"NCD"/"CU" for currency and would have
     * reported the segment as unavailable, since the real code is RN.
     *
     * Note there is NO separate index segment. NIFTY 50 and India VIX must
     * therefore live inside one of these -- most likely NC -- which is part of
     * what this probe is for.
     */
    private static final List<String> CANDIDATES = List.of("NC", "BC", "RN", "NF", "MX");

    private final SharekhanService sharekhan;
    private final AuthService auth;
    private final MacroInstrumentService macroInstruments;

    public SegmentDiscoveryController(SharekhanService sharekhan, AuthService auth,
                                      MacroInstrumentService macroInstruments) {
        this.sharekhan = sharekhan;
        this.auth = auth;
        this.macroInstruments = macroInstruments;
    }

    /**
     * Try to actually FETCH each non-index instrument, at both intraday and
     * daily resolution.
     *
     * Listing an instrument in the master proves only that it exists, not that
     * its history can be retrieved. The currency segment returns a non-JSON body
     * for intraday requests, and an expiring commodity contract can stop
     * trading days before it expires -- both show up as "0 bars" and neither is
     * distinguishable from a wrong scrip code without trying the request.
     */
    private List<Map<String, Object>> historicalProbes() {
        List<Map<String, Object>> out = new ArrayList<>();
        for (MacroInstrumentService.Instrument instrument : macroInstruments.discover()) {
            if ("INDEX".equals(instrument.category())) continue;   // indices already work
            for (String interval : new String[]{"1minute", "daily"}) {
                Map<String, Object> attempt = new LinkedHashMap<>();
                attempt.put("symbol", instrument.symbol());
                attempt.put("exchange", instrument.exchange());
                attempt.put("scrip", instrument.scripCode());
                attempt.put("expiry", String.valueOf(instrument.expiry()));
                attempt.put("interval", interval);
                try {
                    JSONObject payload = sharekhan.historical(
                            instrument.exchange(), instrument.scripCode(), interval);
                    HistoricalIngestService.Sample sample = HistoricalIngestService.sample(payload);
                    attempt.put("bars", sample.bars());
                    attempt.put("intraday", sample.intraday());
                    attempt.put("first", sample.first());
                    attempt.put("last", sample.last());
                    attempt.put("apiMessage", String.valueOf(payload.opt("message")));
                } catch (Throwable error) {
                    attempt.put("bars", 0);
                    attempt.put("error", error.getClass().getSimpleName() + ": " + error.getMessage());
                }
                out.add(attempt);
            }
        }
        return out;
    }

    /**
     * @param exchanges comma-separated codes to probe; defaults to all candidates
     * @param dump      when true, write each successful raw payload to
     *                  data/instruments/&lt;code&gt;.json for offline inspection.
     *                  These payloads are large, so they are not returned inline.
     */
    @GetMapping("/segments")
    public Map<String, Object> segments(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam(required = false) String exchanges,
            @RequestParam(defaultValue = "false") boolean dump) {
        auth.requireUsername(bearer(authorization));

        List<String> codes = exchanges == null || exchanges.isBlank()
                ? CANDIDATES
                : List.of(exchanges.toUpperCase().split("\\s*,\\s*"));

        List<Map<String, Object>> results = new ArrayList<>();
        for (String code : codes) {
            results.add(probeOne(code, dump));
        }
        return Map.of("probed", codes, "results", results);
    }

    private Map<String, Object> probeOne(String code, boolean dump) {
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("exchange", code);
        try {
            JSONObject payload = sharekhan.activeScripts(code);
            JSONArray rows = firstArrayIn(payload);
            if (rows == null) {
                report.put("ok", false);
                report.put("detail", "no instrument array; payload keys=" + payload.keySet()
                        + " message=" + payload.opt("message"));
                return report;
            }
            report.put("ok", true);
            report.put("instruments", rows.length());
            report.put("fields", fieldNames(rows));
            // Two samples rather than one: a single row cannot show whether a
            // field like expiry varies per contract or is constant.
            report.put("samples", samples(rows, 2));
            report.put("expiryLikeFields", expiryLike(rows));

            if (dump) {
                Path directory = Path.of("data", "instruments");
                Files.createDirectories(directory);
                Path file = directory.resolve(code + ".json");
                Files.writeString(file, payload.toString(2));
                report.put("dumpedTo", file.toAbsolutePath().toString());
            }
        } catch (Exception error) {
            report.put("ok", false);
            report.put("detail", error.getClass().getSimpleName() + ": " + error.getMessage());
        }
        return report;
    }

    /**
     * List what the Sharekhan SDK actually exposes.
     *
     * The jar is a compiled dependency with no published javadoc, so the only
     * reliable way to learn the method names and signatures for holdings,
     * positions, orders and funds is to ask the class itself. Cheaper and more
     * certain than guessing names against a rate-limited API.
     */
    @GetMapping("/sdk")
    public Map<String, Object> sdk(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        List<String> signatures = new ArrayList<>();
        for (java.lang.reflect.Method method : com.sharekhan.SharekhanConnect.class.getMethods()) {
            if (method.getDeclaringClass() == Object.class) continue;
            StringBuilder line = new StringBuilder(method.getReturnType().getSimpleName())
                    .append(' ').append(method.getName()).append('(');
            Class<?>[] parameters = method.getParameterTypes();
            for (int index = 0; index < parameters.length; index++) {
                if (index > 0) line.append(", ");
                line.append(parameters[index].getSimpleName());
            }
            signatures.add(line.append(')').toString());
        }
        java.util.Collections.sort(signatures);
        return Map.of("methods", signatures);
    }

    /**
     * Run the full discovery sweep and write it to a file.
     *
     * Exists so discovery is one button press rather than a hand-assembled
     * fetch() in the browser console: the report is large, and copying it
     * through a console is both awkward and lossy. Writing it to the project
     * folder means it can be read, diffed and kept.
     */
    @PostMapping("/report")
    public Map<String, Object> report(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization)
            throws Exception {
        auth.requireUsername(bearer(authorization));

        List<Map<String, Object>> segments = new ArrayList<>();
        Map<String, Object> located = new LinkedHashMap<>();
        for (String term : DEFAULT_TERMS) located.put(term, new ArrayList<Map<String, Object>>());

        // ONE fetch per segment, profiled and searched in the same pass, and the
        // payload released before moving on. The previous version fetched every
        // master twice (once to profile, once to search) and held all five in
        // memory simultaneously -- NSE F&O alone runs to tens of thousands of
        // instruments, so that was a plausible out-of-memory on a default heap.
        for (String code : CANDIDATES) {
            Map<String, Object> report = new LinkedHashMap<>();
            report.put("exchange", code);
            try {
                JSONObject payload = sharekhan.activeScripts(code);
                JSONArray rows = firstArrayIn(payload);
                if (rows == null) {
                    report.put("ok", false);
                    report.put("detail", "no instrument array; payload keys=" + payload.keySet()
                            + " message=" + payload.opt("message"));
                } else {
                    report.put("ok", true);
                    report.put("instruments", rows.length());
                    report.put("fields", fieldNames(rows));
                    report.put("samples", samples(rows, 2));
                    report.put("expiryLikeFields", expiryLike(rows));
                    searchInto(located, rows, code, 6);
                    dumpSegment(code, payload, report);
                }
            } catch (Throwable error) {
                // Throwable, not Exception: OutOfMemoryError on a large segment
                // must degrade to "this segment unavailable" rather than losing
                // the four segments already collected.
                report.put("ok", false);
                report.put("detail", error.getClass().getSimpleName() + ": " + error.getMessage());
            }
            segments.add(report);
        }

        Map<String, Object> full = new LinkedHashMap<>();
        full.put("generatedAt", java.time.ZonedDateTime.now().toString());
        full.put("segments", segments);
        full.put("located", located);
        try {
            full.put("historicalProbes", historicalProbes());
        } catch (Throwable error) {
            full.put("historicalProbes", "failed: " + error.getMessage());
        }
        // Also record what discover() currently resolves to. The registry showed
        // stale contracts after a rebuild and this makes the selection itself
        // visible, separately from whether it was written to the database.
        try {
            List<Map<String, Object>> resolved = new ArrayList<>();
            for (MacroInstrumentService.Instrument instrument : macroInstruments.discover()) {
                if ("INDEX".equals(instrument.category())) continue;
                resolved.add(Map.of("symbol", instrument.symbol(),
                        "exchange", instrument.exchange(),
                        "scrip", instrument.scripCode(),
                        "expiry", String.valueOf(instrument.expiry())));
            }
            full.put("resolvedContracts", resolved);
        } catch (Throwable error) {
            full.put("resolvedContracts", "failed: " + error.getMessage());
        }
        try {
            full.put("sdkMethods", sdk(authorization).get("methods"));
        } catch (Throwable error) {
            full.put("sdkMethods", "failed: " + error.getMessage());
        }

        Path file = Path.of("data", "discovery-report.json").toAbsolutePath();
        Files.createDirectories(file.getParent());
        Files.writeString(file, new JSONObject(full).toString(2));

        // Return a summary only. The full report is on disk; echoing megabytes
        // of instrument master back into a browser panel helps nobody.
        List<String> lines = new ArrayList<>();
        for (Map<String, Object> segment : segments) {
            lines.add(segment.get("exchange") + ": "
                    + (Boolean.TRUE.equals(segment.get("ok"))
                        ? segment.get("instruments") + " instruments"
                        : "unavailable (" + segment.get("detail") + ")"));
        }
        return Map.of("writtenTo", file.toString(), "summary", lines);
    }

    private static final List<String> DEFAULT_TERMS = List.of(
            "NIFTY", "VIX", "SENSEX", "CRUDEOIL", "GOLD", "SILVER",
            "NATURALGAS", "USDINR", "EURINR", "GBPINR", "JPYINR");

    /**
     * Find which segment carries a given instrument, by substring match on every
     * field of every row.
     *
     * Sharekhan publishes no index segment, so NIFTY 50 and India VIX are
     * somewhere inside NC, NF or BC and there is no documentation saying which.
     * Searching the actual masters settles it, and returns the exact symbol
     * spelling and scrip code needed to fetch them -- guessing "NIFTY50" versus
     * "NIFTY 50" versus "Nifty 50" would otherwise be another round of trial
     * and error against a rate-limited API.
     *
     * @param terms comma-separated substrings, matched case-insensitively
     */
    @GetMapping("/find")
    public Map<String, Object> find(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam String terms,
            @RequestParam(required = false) String exchanges,
            @RequestParam(defaultValue = "6") int perTerm) {
        auth.requireUsername(bearer(authorization));
        List<String> codes = exchanges == null || exchanges.isBlank()
                ? CANDIDATES
                : List.of(exchanges.toUpperCase().split("\\s*,\\s*"));
        return locate(List.of(terms.toUpperCase().split("\\s*,\\s*")), codes, perTerm);
    }

    /**
     * Write one segment's raw master to disk, best-effort.
     *
     * A failure here (disk full, a payload too large to render) must not lose
     * the profiling work already done, so it is reported in the segment entry
     * rather than thrown.
     */
    private void dumpSegment(String code, JSONObject payload, Map<String, Object> report) {
        try {
            Path directory = Path.of("data", "instruments");
            Files.createDirectories(directory);
            Path file = directory.resolve(code + ".json");
            Files.writeString(file, payload.toString(2));
            report.put("dumpedTo", file.toAbsolutePath().toString());
        } catch (Throwable error) {
            report.put("dumpFailed", error.getClass().getSimpleName() + ": " + error.getMessage());
        }
    }

    /** Accumulate substring matches from one already-fetched segment. */
    private void searchInto(Map<String, Object> byTerm, JSONArray rows, String code, int perTerm) {
        for (int index = 0; index < rows.length(); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;
            String haystack = row.toString().toUpperCase();
            for (Map.Entry<String, Object> entry : byTerm.entrySet()) {
                @SuppressWarnings("unchecked")
                List<Map<String, Object>> hits = (List<Map<String, Object>>) entry.getValue();
                if (hits.size() >= perTerm || !haystack.contains(entry.getKey())) continue;
                Map<String, Object> hit = new LinkedHashMap<>();
                hit.put("exchange", code);
                hit.put("row", row.toMap());
                hits.add(hit);
            }
        }
    }

    private Map<String, Object> locate(List<String> wanted, List<String> codes, int perTerm) {
        Map<String, Object> byTerm = new LinkedHashMap<>();
        for (String term : wanted) byTerm.put(term, new ArrayList<Map<String, Object>>());

        for (String code : codes) {
            JSONArray rows;
            try {
                rows = firstArrayIn(sharekhan.activeScripts(code));
            } catch (Exception error) {
                continue;   // segment reported separately by /segments
            }
            if (rows == null) continue;
            for (int index = 0; index < rows.length(); index++) {
                JSONObject row = rows.optJSONObject(index);
                if (row == null) continue;
                String haystack = row.toString().toUpperCase();
                for (String term : wanted) {
                    @SuppressWarnings("unchecked")
                    List<Map<String, Object>> hits = (List<Map<String, Object>>) byTerm.get(term);
                    if (hits.size() >= perTerm || !haystack.contains(term)) continue;
                    Map<String, Object> hit = new LinkedHashMap<>();
                    hit.put("exchange", code);
                    hit.put("row", row.toMap());
                    hits.add(hit);
                }
            }
        }
        return byTerm;
    }

    /** Field names across the first 200 rows; segments are not always uniform. */
    private List<String> fieldNames(JSONArray rows) {
        Set<String> names = new LinkedHashSet<>();
        for (int index = 0; index < Math.min(rows.length(), 200); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row != null) names.addAll(row.keySet());
        }
        return List.copyOf(names);
    }

    /**
     * Fields whose name or value looks like a contract expiry.
     *
     * Surfaced separately because this is the single field the roll logic
     * depends on, and its name differs across broker APIs (expiry, expiryDate,
     * expiry_date, contractExpiry...). Reporting distinct values shows at a
     * glance whether a segment holds multiple monthly contracts.
     */
    private Map<String, Object> expiryLike(JSONArray rows) {
        Map<String, Set<String>> values = new LinkedHashMap<>();
        for (int index = 0; index < Math.min(rows.length(), 500); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;
            for (String key : row.keySet()) {
                if (!key.toLowerCase().contains("expir")) continue;
                Object value = row.opt(key);
                if (value == null || value == JSONObject.NULL) continue;
                values.computeIfAbsent(key, k -> new LinkedHashSet<>())
                      .add(String.valueOf(value));
            }
        }
        Map<String, Object> report = new LinkedHashMap<>();
        values.forEach((key, seen) -> report.put(key, Map.of(
                "distinctValues", seen.size(),
                "examples", seen.stream().limit(8).toList())));
        return report;
    }

    private List<JSONObject> samples(JSONArray rows, int count) {
        List<JSONObject> out = new ArrayList<>();
        for (int index = 0; index < Math.min(rows.length(), count); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row != null) out.add(row);
        }
        return out;
    }

    /** Depth-first search for the first array of objects in the payload. */
    private JSONArray firstArrayIn(JSONObject node) {
        for (String key : node.keySet()) {
            Object value = node.opt(key);
            if (value instanceof JSONArray array && array.length() > 0
                    && array.optJSONObject(0) != null) {
                return array;
            }
        }
        for (String key : node.keySet()) {
            if (node.opt(key) instanceof JSONObject nested) {
                JSONArray inner = firstArrayIn(nested);
                if (inner != null) return inner;
            }
        }
        return null;
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
