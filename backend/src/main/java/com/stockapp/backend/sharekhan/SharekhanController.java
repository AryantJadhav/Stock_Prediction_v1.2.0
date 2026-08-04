package com.stockapp.backend.sharekhan;

import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.Arrays;
import java.util.List;

@RestController
@RequestMapping("/api/sharekhan")
public class SharekhanController {
    private final SharekhanService service;
    private final com.stockapp.backend.storage.BrokerCredentialController credentials;
    private final com.stockapp.backend.auth.AuthService auth;

    public SharekhanController(SharekhanService service,
                               com.stockapp.backend.storage.BrokerCredentialController credentials,
                               com.stockapp.backend.auth.AuthService auth) {
        this.service = service;
        this.credentials = credentials;
        this.auth = auth;
    }

    /**
     * Reload this user's saved credentials and access token from Supabase into
     * the running service.
     *
     * Called by the dashboard on load so a backend restart no longer costs a
     * fresh Sharekhan login -- the token is only invalid once it crosses
     * midnight IST, not because this process bounced.
     */
    @PostMapping("/restore")
    public SharekhanService.SessionStatus restore(
            @RequestHeader(value = org.springframework.http.HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        String user = auth.requireUsername(bearerToken(authorization));
        var saved = credentials.load(user);
        if (saved == null) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND,
                    "No saved Sharekhan credentials for this account");
        }
        java.time.Instant issuedAt = null;
        try {
            if (saved.tokenIssuedAt() != null) issuedAt = java.time.Instant.parse(saved.tokenIssuedAt());
        } catch (Exception ignored) {
            // A malformed timestamp should not block restoring the token; the
            // session check will simply treat it as issued now.
        }
        // Sharekhan tokens die at midnight IST, so one issued on an earlier
        // calendar day is already dead. Restoring it would report a healthy
        // session that fails on the first real call -- worse than reporting
        // "not connected", because it hides the reason.
        if (issuedAt != null) {
            java.time.ZoneId ist = java.time.ZoneId.of("Asia/Kolkata");
            java.time.LocalDate issuedOn = issuedAt.atZone(ist).toLocalDate();
            if (issuedOn.isBefore(java.time.LocalDate.now(ist))) {
                throw new ResponseStatusException(HttpStatus.GONE,
                        "The saved access token was issued on " + issuedOn
                      + " and expired at midnight IST. Generate a new one.");
            }
        }
        service.restoreSession(saved.apiKey(), saved.secretKey(), saved.accessToken(), issuedAt);
        // Restore the customer id too, otherwise holdings and positions fail
        // after a restart even though the token came back fine -- the session
        // looks healthy and only those two screens break, which is a confusing
        // way to discover a missing field.
        if (saved.customerId() != null && !saved.customerId().isBlank()) {
            try {
                service.setCustomerId(Long.parseLong(saved.customerId().trim()));
            } catch (NumberFormatException ignored) { /* stored value not numeric */ }
        }
        return service.sessionStatus();
    }

    private String bearerToken(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
    @PostMapping("/configure") public ConfigurationResponse configure(@RequestBody ConfigurationRequest request) { service.configure(request.apiKey(), request.secretKey()); return new ConfigurationResponse(true); }
    @GetMapping("/login-url") public LoginUrlResponse loginUrl() { return new LoginUrlResponse(service.loginUrl()); }
    /**
     * Exchange a RequestToken for an access token.
     *
     * Takes the token in a JSON BODY, not a query parameter, and this is not
     * cosmetic: the RequestToken is base64 and frequently contains '+'. In a
     * query string '+' is decoded as a space, which silently corrupts the token
     * and surfaces later as an unhelpful "session generation failed". A JSON
     * body is not subject to that decoding.
     *
     * Accepts either the bare token or the whole redirect URL pasted straight
     * from the browser address bar -- see SharekhanService.extractRequestToken.
     *
     * Example:
     *   POST /api/sharekhan/connect
     *   {"requestToken": "http://127.0.0.1/?RequestToken=abc+def%3D&state=12345"}
     */
    @PostMapping("/connect")
    public ConnectionResponse connect(
            @RequestBody ConnectRequest request,
            @RequestHeader(value = org.springframework.http.HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        if (request == null || request.requestToken() == null || request.requestToken().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "requestToken must not be empty");
        }
        boolean connected = service.connect(request.requestToken());
        // Persist the freshly issued token so it outlives this process. Best
        // effort on purpose: a Supabase outage should not turn a successful
        // Sharekhan login into a reported failure -- the session is live either
        // way, it just would not survive a restart.
        boolean saved = false;
        if (connected) {
            try {
                String user = auth.usernameFor(bearerToken(authorization)).orElse(null);
                if (user != null) {
                    credentials.storeAccessToken(user, service.currentAccessToken());
                    saved = true;
                }
            } catch (Exception ignored) {
                // reported via the saved=false flag below
            }
        }
        return new ConnectionResponse(connected, saved);
    }

    /** Whether a usable access token is currently held, and when it was issued. */
    @GetMapping("/session")
    public SharekhanService.SessionStatus session() { return service.sessionStatus(); }
    @GetMapping("/history") public Object history(@RequestParam String exchange, @RequestParam String scripCode, @RequestParam(defaultValue = "daily") String interval) { return service.historical(exchange, scripCode, interval).toMap(); }

    /** Full instrument master for an exchange, as symbol -> scripCode. Cached after first call. */
    @GetMapping("/instruments")
    public Object instruments(@RequestParam(defaultValue = SharekhanService.NSE_CASH) String exchange,
                              @RequestParam(defaultValue = "false") boolean refresh) {
        return refresh ? service.refreshInstruments(exchange) : service.instruments(exchange);
    }

    /**
     * Resolve a specific ticker list, e.g.
     * GET /api/sharekhan/scrip-codes?symbols=RELIANCE,TCS,INFY
     * Returns both the resolved codes and the symbols that were not found, so a
     * partial match is visible instead of silently shrinking the result.
     */
    @GetMapping("/scrip-codes")
    public SharekhanService.Resolution scripCodes(@RequestParam String symbols,
                                                  @RequestParam(defaultValue = SharekhanService.NSE_CASH) String exchange) {
        List<String> requested = Arrays.stream(symbols.split(","))
                .map(String::trim).filter(value -> !value.isEmpty()).toList();
        if (requested.isEmpty()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "symbols must not be empty");
        return service.resolve(exchange, requested);
    }

    /**
     * Same as the GET form, but takes the ticker list in a JSON body.
     *
     * The GET variant puts every symbol in the query string, which for the full
     * ~529-symbol universe runs to several kilobytes and risks tripping Tomcat's
     * max header size (8 KB by default) -- a failure that shows up as an opaque
     * 400 rather than anything about length. A body has no such limit.
     *
     * POST /api/sharekhan/scrip-codes  {"symbols":["RELIANCE","TCS"],"exchange":"NC"}
     */
    @PostMapping("/scrip-codes")
    public SharekhanService.Resolution scripCodesBulk(@RequestBody ScripCodeRequest request) {
        if (request == null || request.symbols() == null || request.symbols().isEmpty()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "symbols must not be empty");
        }
        String exchange = request.exchange() == null || request.exchange().isBlank()
                ? SharekhanService.NSE_CASH : request.exchange();
        return service.resolve(exchange, request.symbols());
    }

    public record ScripCodeRequest(List<String> symbols, String exchange) { }
    public record ConnectRequest(String requestToken) { }
    public record ConfigurationRequest(String apiKey, String secretKey) { }
    public record ConfigurationResponse(boolean configured) { }
    public record LoginUrlResponse(String url) { }
    /** @param tokenSaved false when the session is live but could not be persisted to Supabase. */
    public record ConnectionResponse(boolean connected, boolean tokenSaved) { }
}