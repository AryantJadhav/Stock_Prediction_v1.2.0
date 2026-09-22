package com.stockapp.backend.sharekhan;

import com.sharekhan.SharekhanConnect;
import com.stockapp.backend.auth.AuthService;
import org.json.JSONObject;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * An optional second Sharekhan session, used purely to split live-feed load.
 *
 * Worth being clear about what this is NOT for: a single WebSocket carries every
 * segment, because instruments are addressed as exchange code plus scrip code
 * ("NC2885", "BC500325"). Reaching BSE does not require a second key. This
 * exists only for the case where one connection runs out of subscription slots,
 * at which point BSE instruments move to this session and NSE stays on the
 * first.
 *
 * Deliberately separate from SharekhanService rather than generalising it: the
 * primary session is what every other feature depends on, and making it
 * multi-tenant to serve an optional optimisation would put that at risk.
 */
@RestController
@RequestMapping("/api/sharekhan/secondary")
public class SecondarySessionController {

    private final AuthService auth;
    private final com.stockapp.backend.storage.BrokerCredentialController credentials;
    private final com.stockapp.backend.live.LiveFeedService feed;
    private final String vendorKey;
    private final Long state;
    private final Long versionId;

    private volatile String apiKey;
    private volatile String secretKey;
    private volatile String accessToken;

    public SecondarySessionController(AuthService auth,
                                      com.stockapp.backend.storage.BrokerCredentialController credentials,
                                      com.stockapp.backend.live.LiveFeedService feed,
                                      @Value("${sharekhan.vendor-key:}") String vendorKey,
                                      @Value("${sharekhan.state:12345}") Long state,
                                      @Value("${sharekhan.version-id:}") String versionId) {
        this.auth = auth;
        this.credentials = credentials;
        this.feed = feed;
        this.vendorKey = vendorKey == null || vendorKey.isBlank() ? null : vendorKey.trim();
        this.state = state;
        Long parsed = null;
        try {
            if (versionId != null && !versionId.isBlank()) parsed = Long.parseLong(versionId.trim());
        } catch (NumberFormatException ignored) { }
        this.versionId = parsed;
    }

    public record Credentials(String apiKey, String secretKey) { }
    public record TokenRequest(String requestToken) { }

    @PostMapping("/configure")
    public Map<String, Object> configure(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestBody Credentials request) {
        auth.requireUsername(bearer(authorization));
        if (request == null || request.apiKey() == null || request.apiKey().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "apiKey is required");
        }
        String user = auth.requireUsername(bearer(authorization));
        apiKey = request.apiKey().trim();
        if (request.secretKey() != null && !request.secretKey().isBlank()) secretKey = request.secretKey().trim();
        // Persist as well as hold in memory. Previously these lived only in the
        // running process, so every restart lost them -- which is exactly the
        // "not getting stored" behaviour.
        boolean saved = false;
        try {
            credentials.saveSecondary("Bearer " + bearer(authorization),
                    new com.stockapp.backend.storage.BrokerCredentialController.SaveRequest(
                            apiKey, secretKey, null));
            saved = true;
        } catch (Exception error) {
            // The session still works for now; only persistence failed, and the
            // response says which so it is not mistaken for a full success.
            return Map.of("configured", true, "saved", false, "detail", error.getMessage());
        }
        return Map.of("configured", true, "saved", saved, "user", user);
    }

    /** Reinstate the stored second session after a restart. */
    @PostMapping("/restore")
    public Map<String, Object> restore(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        String user = auth.requireUsername(bearer(authorization));
        var saved = credentials.loadSecondary(user);
        if (saved == null || saved.apiKey() == null || saved.apiKey().isBlank()) {
            return Map.of("restored", false, "detail", "No second session saved for this account.");
        }
        apiKey = saved.apiKey();
        if (saved.secretKey() != null) secretKey = saved.secretKey();
        // Tokens die at midnight IST, so only today's is worth reinstating.
        boolean tokenLive = false;
        if (saved.accessToken() != null && saved.tokenIssuedAt() != null) {
            try {
                java.time.ZoneId ist = java.time.ZoneId.of("Asia/Kolkata");
                java.time.LocalDate issuedOn = java.time.Instant.parse(saved.tokenIssuedAt())
                        .atZone(ist).toLocalDate();
                if (!issuedOn.isBefore(java.time.LocalDate.now(ist))) {
                    accessToken = saved.accessToken();
                    feed.setSecondaryToken(accessToken);
                    tokenLive = true;
                }
            } catch (Exception ignored) { /* unreadable timestamp: treat as expired */ }
        }
        return Map.of("restored", true, "hasToken", tokenLive);
    }

    @GetMapping("/login-url")
    public Map<String, Object> loginUrl(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        if (apiKey == null) {
            throw new ResponseStatusException(HttpStatus.PRECONDITION_REQUIRED,
                    "Save the second API key first.");
        }
        // getLoginURL declares throws NullPointerException for absent optional
        // arguments, so empty strings are passed rather than nulls.
        // The final argument is a Long, not a String -- the SDK's signature is
        // getLoginURL(String, String, String, Long).
        String url = new SharekhanConnect().getLoginURL(apiKey,
                vendorKey == null ? "" : vendorKey,
                versionId == null ? "" : String.valueOf(versionId),
                state);
        return Map.of("url", url);
    }

    @PostMapping("/connect")
    public Map<String, Object> connect(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestBody TokenRequest request) {
        auth.requireUsername(bearer(authorization));
        if (apiKey == null || secretKey == null) {
            throw new ResponseStatusException(HttpStatus.PRECONDITION_REQUIRED,
                    "Save the second API key and secret first.");
        }
        if (request == null || request.requestToken() == null || request.requestToken().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "requestToken must not be empty");
        }
        String token = SharekhanService.extractRequestToken(request.requestToken());
        SharekhanConnect connect = new SharekhanConnect();
        // Same alphabet split as the primary session: generateSession uses
        // URL-safe Base64, the no-versionId variant uses the standard alphabet.
        JSONObject response = versionId == null
                ? connect.generateSessionWithoutVersionId(apiKey, token, vendorKey, state, secretKey)
                : connect.generateSession(apiKey, token, vendorKey, state, secretKey, versionId);
        String issued = response == null ? "" : response.optString("accessToken",
                response.optString("access_token", ""));
        if (issued.isBlank() && response != null && response.opt("data") instanceof JSONObject data) {
            issued = data.optString("accessToken", data.optString("access_token", data.optString("token", "")));
        }
        if (issued.isBlank()) return Map.of("connected", false);
        accessToken = issued;
        feed.setSecondaryToken(issued);
        // Persist the token too, so a restart does not force a second login.
        boolean saved = false;
        try {
            credentials.storeSecondaryAccessToken(auth.requireUsername(bearer(authorization)), issued);
            saved = true;
        } catch (Exception ignored) {
            // Live either way; only survival across restart is affected.
        }
        return Map.of("connected", true, "tokenSaved", saved);
    }

    @GetMapping("/status")
    public Map<String, Object> status(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("configured", apiKey != null);
        out.put("connected", accessToken != null);
        return out;
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
