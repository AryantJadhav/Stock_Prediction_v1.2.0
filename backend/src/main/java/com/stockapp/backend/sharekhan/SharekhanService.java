package com.stockapp.backend.sharekhan;

import com.sharekhan.SharekhanConnect;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import java.time.Instant;
import java.time.LocalDate;
import java.time.ZoneId;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@Service
public class SharekhanService {
    /**
     * Exchange codes accepted by getActiveScript/getHistorical. "NC" (NSE cash)
     * and "MX" (MCX) are the two confirmed by Sharekhan's own Java SDK examples;
     * the others are the documented segments (NSE F&O, BSE cash, currency) but
     * their exact codes are NOT confirmed against the SDK, so treat a failure on
     * those as "wrong code" rather than "no data".
     */
    public static final String NSE_CASH = "NC";
    public static final String MCX = "MX";

    /** Sharekhan tokens roll over at midnight India time, not UTC. */
    private static final ZoneId IST = ZoneId.of("Asia/Kolkata");
    private static final Pattern REQUEST_TOKEN_IN_URL =
            Pattern.compile("[?&][Rr]equest_?[Tt]oken=([^&]+)");
    private static final Pattern PERCENT_ESCAPE = Pattern.compile("%([0-9A-Fa-f]{2})");

    private volatile String apiKey, vendorKey, secretKey;
    private final Long state, versionId;
    private volatile String accessToken;
    private volatile Instant issuedAt;
    /** Required by getHolding/getPosition/getFunds/getOrder; captured at login. */
    private volatile Long customerId;

    /**
     * exchange -> (UPPERCASE trading symbol -> scrip code).
     *
     * The instrument master is a large payload and changes at most daily
     * (new listings, symbol changes), so it is fetched once per exchange and
     * cached in memory. Callers that need it fresh use refreshInstruments().
     */
    private final Map<String, Map<String, String>> instrumentCache = new ConcurrentHashMap<>();

    public SharekhanService(@Value("${sharekhan.api-key:}") String apiKey, @Value("${sharekhan.vendor-key:}") String vendorKey, @Value("${sharekhan.version-id:}") String versionId, @Value("${sharekhan.state:12345}") Long state, @Value("${sharekhan.secret-key:}") String secretKey, @Value("${sharekhan.access-token:}") String accessToken, @Value("${sharekhan.customer-id:}") String customerId) {
        this.apiKey = blank(apiKey); this.vendorKey = blank(vendorKey); this.secretKey = blank(secretKey); this.state = state; this.versionId = number(versionId); this.accessToken = blank(accessToken);
        // Configured value is a fallback only: a real login response overwrites
        // it, so a stale configured id can never mask the account actually
        // signed in.
        this.customerId = number(customerId);
    }
    /**
     * Set the API key, and the secret only when one is actually supplied.
     *
     * A blank secret means "keep what is already held", not "clear it". The
     * connection page never shows the stored secret back to the user, so a
     * returning user re-saving their API key submits an empty secret field --
     * treating that as a clear would silently break the next login.
     */
    public void configure(String apiKey, String secretKey) {
        this.apiKey = blank(apiKey);
        if (secretKey != null && !secretKey.isBlank()) this.secretKey = secretKey.trim();
    }

    /**
     * Reinstate a previously issued access token (e.g. loaded from Supabase
     * after a restart) instead of forcing a fresh Sharekhan login.
     *
     * issuedAt is carried across so sessionStatus() can still tell whether the
     * token has crossed midnight IST -- a restored token that was already stale
     * must not look fresh just because it was loaded a moment ago.
     */
    public void restoreSession(String apiKey, String secretKey, String accessToken, Instant issuedAt) {
        if (apiKey != null && !apiKey.isBlank()) this.apiKey = apiKey.trim();
        if (secretKey != null && !secretKey.isBlank()) this.secretKey = secretKey.trim();
        if (accessToken != null && !accessToken.isBlank()) {
            this.accessToken = accessToken.trim();
            this.issuedAt = issuedAt == null ? Instant.now() : issuedAt;
            // A restored token belongs to a different login than whatever the
            // instrument cache was filled from; drop it so lookups re-fetch
            // under the credentials now in effect.
            instrumentCache.clear();
        }
    }

    /** The live access token, so it can be persisted. Null when not connected. */
    public String currentAccessToken() { return accessToken; }
    /** Needed by the live feed: some SDK constructors take the key alongside the token. */
    public String currentApiKey() { return apiKey; }

    public Instant issuedAt() { return issuedAt; }
    /**
     * getLoginURL declares "throws NullPointerException", and the known-good
     * Python flow (auth_helper.py) calls it with EMPTY STRINGS for vendor_key
     * and version_id rather than nulls. Mirror that: an unset optional becomes
     * "" here, not null.
     */
    public String loginUrl() {
        require(apiKey, "SHAREKHAN_API_KEY");
        return new SharekhanConnect().getLoginURL(
                apiKey,
                vendorKey == null ? "" : vendorKey,
                versionId == null ? "" : versionId.toString(),
                state);
    }

    /**
     * Pull the RequestToken out of either a bare token or a full redirect URL.
     *
     * Deliberately regex over URI/query parsing: the token is base64 and often
     * contains '+', which standard query parsing turns into a space and thereby
     * corrupts the token. Only %XX escapes are decoded; a literal '+' is left
     * exactly as it arrived.
     */
    /** Package-private no longer: the secondary session needs the same parsing. */
    public static String extractRequestToken(String raw) {
        String value = raw == null ? "" : raw.trim();
        if (value.regionMatches(true, 0, "http", 0, 4)) {
            Matcher matcher = REQUEST_TOKEN_IN_URL.matcher(value);
            if (!matcher.find()) return "";
            value = matcher.group(1);
        }
        // Decode %XX only. URLDecoder.decode() would also map '+' to ' '.
        return PERCENT_ESCAPE.matcher(value).replaceAll(match ->
                Matcher.quoteReplacement(String.valueOf((char) Integer.parseInt(match.group(1), 16))));
    }

    public boolean connect(String requestToken) {
        require(apiKey, "SHAREKHAN_API_KEY");
        require(secretKey, "SHAREKHAN_SECRET_KEY");
        String token = extractRequestToken(requestToken);
        if (token.isBlank()) return false;
        SharekhanConnect connect = new SharekhanConnect();
        // The two variants are NOT interchangeable: per the SDK's own docs the
        // versionId path decodes/encodes the request token with
        // Base64.getUrlEncoder() (alphabet '-' and '_'), while the no-versionId
        // path uses Base64.getEncoder() (alphabet '+' and '/'). Feeding a token
        // minted for one alphabet to the other yields a corrupt decrypt and an
        // opaque failure. Route by whether a versionId is actually configured
        // rather than passing null into the versionId method.
        JSONObject response = versionId == null
                ? connect.generateSessionWithoutVersionId(apiKey, token, vendorKey, state, secretKey)
                : connect.generateSession(apiKey, token, vendorKey, state, secretKey, versionId);
        if (response == null) return false;
        String issued = response.optString("accessToken", response.optString("access_token", ""));
        if (issued.isBlank() && response.opt("data") instanceof JSONObject data) {
            issued = data.optString("accessToken", data.optString("access_token", data.optString("token", "")));
        }
        if (issued.isBlank()) return false;
        accessToken = issued;
        issuedAt = Instant.now();
        // Holdings, positions, orders and funds all require the customer id --
        // getHolding(Long), getPosition(Long), getFunds(String, Long). It is not
        // derivable from the access token, so it has to be captured here, from
        // the only response that carries it.
        Long fromLogin = customerIdIn(response);
        if (fromLogin != null) customerId = fromLogin;   // keep any configured fallback otherwise
        return true;
    }

    /**
     * Pull the customer id out of the session response.
     *
     * Searched by key name rather than assumed, because the field's exact
     * spelling and nesting are undocumented -- it may be customerId, customer_id
     * or cust_id, at the top level or inside "data".
     */
    private Long customerIdIn(JSONObject response) {
        Long found = scanForCustomerId(response);
        if (found == null && response.opt("data") instanceof JSONObject data) {
            found = scanForCustomerId(data);
        }
        return found;
    }

    private Long scanForCustomerId(JSONObject node) {
        for (String key : node.keySet()) {
            String lower = key.toLowerCase();
            if (!lower.contains("cust")) continue;
            Object value = node.opt(key);
            if (value instanceof Number number) return number.longValue();
            try {
                return Long.parseLong(String.valueOf(value).trim());
            } catch (NumberFormatException ignored) { /* not the numeric id */ }
        }
        return null;
    }

    /** Customer id from the current session, if the login response carried one. */
    public Long customerId() { return customerId; }

    /** Manual override, for accounts whose session response omits the id. */
    public void setCustomerId(Long value) { this.customerId = value; }

    /**
     * Sharekhan access tokens expire at midnight IST, so a token issued on a
     * previous IST day is already dead even though it is still held in memory.
     * Reporting that explicitly beats letting every downstream call fail with an
     * opaque auth error.
     */
    public SessionStatus sessionStatus() {
        if (accessToken == null || issuedAt == null) {
            return new SessionStatus(false, null, false, 0,
                    "Not connected. Generate a token and paste the redirect URL to connect.");
        }
        LocalDate issuedDay = issuedAt.atZone(IST).toLocalDate();
        LocalDate today = Instant.now().atZone(IST).toLocalDate();
        boolean stale = issuedDay.isBefore(today);
        if (stale) {
            return new SessionStatus(true, issuedAt.toString(), true, 0,
                    "Token was issued on " + issuedDay + " IST and expired at 11:59 PM that day. "
                  + "Generate a new one.");
        }
        // Sharekhan tokens die at the IST day boundary, so "time left" is simply
        // the distance to the next midnight rather than a fixed lifetime.
        long minutesLeft = java.time.Duration.between(
                Instant.now().atZone(IST),
                today.plusDays(1).atStartOfDay(IST)).toMinutes();
        long hours = minutesLeft / 60, minutes = minutesLeft % 60;
        return new SessionStatus(true, issuedAt.toString(), false, minutesLeft,
                "Active until 11:59 PM IST today — about " + hours + "h " + minutes + "m left.");
    }

    /**
     * @param expiredLikely  true when the token predates today's IST midnight rollover
     * @param minutesRemaining minutes until 11:59 PM IST; 0 when already expired
     */
    public record SessionStatus(boolean present, String issuedAt, boolean expiredLikely,
                                long minutesRemaining, String detail) { }
    /**
     * Suppress the SDK's own stdout while a call runs.
     *
     * The vendor jar prints every response body to System.out, pretty-printed.
     * A historical call returns ~3,750 bars, which is roughly 34,000 lines and
     * about 1 MB of text -- per symbol. Across 519 symbols that is half a
     * gigabyte of log writes that nobody reads, and it is the largest single
     * cost in the download, larger than the HTTP calls themselves.
     *
     * System.setOut is JVM-global, so this is synchronized and held for the
     * shortest possible span. The trade-off is accepted knowingly: any other
     * thread printing during these milliseconds loses its output. Everything
     * this application writes deliberately goes to System.err or the response,
     * and losing a line of vendor noise is preferable to half a gigabyte of it.
     */
    private static final Object STDOUT_LOCK = new Object();
    private static final java.io.PrintStream SINK = new java.io.PrintStream(
            java.io.OutputStream.nullOutputStream());

    private <T> T quietly(java.util.function.Supplier<T> call) {
        synchronized (STDOUT_LOCK) {
            java.io.PrintStream original = System.out;
            System.setOut(SINK);
            try {
                return call.get();
            } finally {
                System.setOut(original);
            }
        }
    }

    public JSONObject historical(String exchange, String scripCode, String interval) {
        require(apiKey, "SHAREKHAN_API_KEY");
        require(accessToken, "SHAREKHAN_ACCESS_TOKEN");
        return quietly(() -> new SharekhanConnect(vendorKey, apiKey, accessToken)
                .getHistorical(exchange, scripCode, interval));
    }

    /**
     * A configured SDK client, for calls this service does not wrap explicitly.
     *
     * Exposed so the portfolio endpoints can locate holdings/positions methods
     * reflectively: the jar ships without javadoc, and hard-coding a guessed
     * method name would fail at runtime with a NoSuchMethodError rather than
     * anything diagnosable.
     */
    public com.sharekhan.SharekhanConnect client() {
        require(apiKey, "SHAREKHAN_API_KEY");
        require(accessToken, "SHAREKHAN_ACCESS_TOKEN");
        return new SharekhanConnect(vendorKey, apiKey, accessToken);
    }

    /** Raw instrument-master response for an exchange, straight from the SDK. */
    public JSONObject activeScripts(String exchange) {
        require(apiKey, "SHAREKHAN_API_KEY");
        require(accessToken, "SHAREKHAN_ACCESS_TOKEN");
        // The instrument masters are the worst offenders: NSE F&O alone is
        // 73,932 instruments, and the SDK prints all of them.
        return quietly(() -> new SharekhanConnect(vendorKey, apiKey, accessToken)
                .getActiveScript(exchange));
    }

    /**
     * Trading symbol -> scrip code for one exchange, cached after the first call.
     *
     * Sharekhan addresses instruments by numeric scrip code, not by ticker, so
     * every historical pull and every WebSocket subscription needs this mapping
     * first. Nothing else in the integration works without it.
     */
    public Map<String, String> instruments(String exchange) {
        return instrumentCache.computeIfAbsent(exchange.toUpperCase(), this::loadInstruments);
    }

    /** Drop the cache for an exchange so the next instruments() call refetches. */
    public Map<String, String> refreshInstruments(String exchange) {
        instrumentCache.remove(exchange.toUpperCase());
        return instruments(exchange);
    }

    /**
     * Resolve specific tickers, reporting misses rather than silently dropping them.
     *
     * A symbol absent from the master is a real signal -- delisted, renamed, or
     * simply not traded on that exchange -- and silently returning a short map
     * would later surface as a confusing "no data" for that stock. The caller
     * gets both halves so it can decide.
     */
    public Resolution resolve(String exchange, List<String> symbols) {
        Map<String, String> master = instruments(exchange);
        Map<String, String> found = new LinkedHashMap<>();
        List<String> missing = new java.util.ArrayList<>();
        Map<String, String> viaFallback = new LinkedHashMap<>();
        for (String symbol : symbols) {
            String key = symbol == null ? "" : symbol.trim().toUpperCase();
            String code = master.get(key);
            if (code != null) { found.put(key, code); continue; }
            // Underscore -> ampersand fallback. Branch B sanitizes categorical
            // values for MLflow (which rejects '&' in parameter names), so tickers
            // reach us as M_M / J_KBANK while Sharekhan's master has the real
            // M&M / J&KBANK. Tried ONLY after an exact match fails, and only when
            // the '&' form actually exists in the master, so it can never
            // fabricate a match -- and every substitution is reported back in
            // matchedViaAmpersand rather than hidden.
            if (key.indexOf('_') >= 0) {
                String ampersand = key.replace('_', '&');
                String fallbackCode = master.get(ampersand);
                if (fallbackCode != null) {
                    found.put(key, fallbackCode);
                    viaFallback.put(key, ampersand);
                    continue;
                }
            }
            missing.add(symbol);
        }
        return new Resolution(exchange.toUpperCase(), master.size(), found, missing, viaFallback);
    }

    /**
     * Flatten the instrument-master payload into symbol -> scripCode.
     *
     * The SDK returns a JSONObject whose shape is not documented field-by-field,
     * so this probes the common container keys ("data", "Data", "response") and
     * then, for each row, the plausible symbol and code field names. Anything it
     * cannot interpret is skipped rather than guessed at. If the result comes
     * back empty the payload shape differs from every form handled here -- that
     * is surfaced as an error with a sample row, so the fix is a one-line field
     * name change instead of a silent empty map.
     */
    private Map<String, String> loadInstruments(String exchange) {
        JSONObject payload = activeScripts(exchange);
        JSONArray rows = rowsOf(payload);
        if (rows == null) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Could not find an instrument array in the getActiveScript response for " + exchange
                            + "; payload keys=" + payload.keySet());
        }
        Map<String, String> mapping = new LinkedHashMap<>();
        for (int index = 0; index < rows.length(); index++) {
            JSONObject row = rows.optJSONObject(index);
            if (row == null) continue;
            String symbol = firstNonBlank(row, "tradingSymbol", "trading_symbol", "symbol", "scripName", "scrip_name");
            String code = firstNonBlank(row, "scripCode", "scrip_code", "scripcode", "token", "symbolToken");
            if (symbol != null && code != null) mapping.put(symbol.toUpperCase(), code);
        }
        if (mapping.isEmpty()) {
            JSONObject sample = rows.optJSONObject(0);
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "getActiveScript returned " + rows.length() + " rows for " + exchange
                            + " but no recognizable symbol/scripCode fields. Sample row: " + sample);
        }
        return mapping;
    }

    private JSONArray rowsOf(JSONObject payload) {
        if (payload == null) return null;
        for (String key : new String[]{"data", "Data", "DATA", "response", "scripts", "result"}) {
            if (payload.opt(key) instanceof JSONArray array) return array;
            if (payload.opt(key) instanceof JSONObject nested) {
                JSONArray inner = rowsOf(nested);
                if (inner != null) return inner;
            }
        }
        return null;
    }

    private String firstNonBlank(JSONObject row, String... keys) {
        for (String key : keys) {
            String value = row.optString(key, "");
            if (!value.isBlank()) return value;
        }
        return null;
    }

    /**
     * @param total             size of the full instrument master, for sanity-checking a small hit count.
     * @param matchedViaAmpersand requested symbol -> the '&' form it actually matched, so an
     *                            underscore-substituted match is auditable rather than invisible.
     */
    public record Resolution(String exchange, int total, Map<String, String> resolved,
                             List<String> missing, Map<String, String> matchedViaAmpersand) { }

    private void require(String value, String name) { if (value == null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Configure " + name + " before using Sharekhan API"); }
    private String blank(String value) { return value == null || value.isBlank() ? null : value; }
    private Long number(String value) { return value == null || value.isBlank() ? null : Long.valueOf(value); }
}