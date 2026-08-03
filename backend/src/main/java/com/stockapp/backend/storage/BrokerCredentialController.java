package com.stockapp.backend.storage;

import com.fasterxml.jackson.databind.JsonNode;
import com.stockapp.backend.auth.AuthService;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Per-user Sharekhan credentials, stored in Supabase with secrets encrypted.
 *
 * Every endpoint derives the owner from the caller's app session -- never from a
 * request parameter. That is what makes this per-user: there is no way to ask
 * for someone else's row, because the row key is not part of the input.
 *
 * The secret key and access token are encrypted by CredentialCipher before they
 * leave this process, so Supabase stores ciphertext. The API key is stored in
 * clear: it is not a secret on its own (it appears in the Sharekhan login URL),
 * and keeping it readable makes support and debugging far easier.
 */
@RestController
@RequestMapping("/api/broker")
public class BrokerCredentialController {

    private static final String TABLE = "user_broker_credentials";

    private final AuthService auth;
    private final SupabaseClient supabase;
    private final CredentialCipher cipher;

    public BrokerCredentialController(AuthService auth, SupabaseClient supabase, CredentialCipher cipher) {
        this.auth = auth;
        this.supabase = supabase;
        this.cipher = cipher;
    }

    /** Whether cloud storage is usable, so the UI can explain rather than fail on save. */
    @GetMapping("/storage-status")
    public StorageStatus storageStatus() {
        return new StorageStatus(supabase.isConfigured(), cipher.isConfigured());
    }

    /**
     * What is on file for the signed-in user.
     * Returns whether a secret exists, never the secret itself -- an endpoint
     * that hands back decrypted broker credentials would undo the point of
     * encrypting them.
     */
    @GetMapping("/credentials")
    public CredentialSummary get(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        String user = auth.requireUsername(bearer(authorization));
        JsonNode row = supabase.selectOne(TABLE, "clerk_user_id", user);
        if (row == null) return new CredentialSummary(false, null, false, false, null);
        return new CredentialSummary(
                true,
                text(row, "sharekhan_api_key"),
                !isBlank(row, "sharekhan_secret"),
                !isBlank(row, "access_token"),
                text(row, "token_issued_at"));
    }

    @PostMapping("/credentials")
    public CredentialSummary save(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
                                  @RequestBody SaveRequest request) {
        String user = auth.requireUsername(bearer(authorization));
        if (request == null || request.apiKey() == null || request.apiKey().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "apiKey is required");
        }
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("clerk_user_id", user);
        row.put("sharekhan_api_key", request.apiKey().trim());
        // Only overwrite the secret when one was supplied, so the UI can update
        // just the API key without forcing the user to retype the secret.
        if (request.secretKey() != null && !request.secretKey().isBlank()) {
            row.put("sharekhan_secret", cipher.encrypt(request.secretKey().trim()));
        }
        row.put("updated_at", Instant.now().toString());
        supabase.upsert(TABLE, row);
        return get(authorization);
    }

    /**
     * Persist the daily access token so a backend restart does not force a fresh
     * Sharekhan login -- previously the token lived only in memory.
     */
    @PostMapping("/access-token")
    public CredentialSummary saveAccessToken(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
                                             @RequestBody TokenRequest request) {
        String user = auth.requireUsername(bearer(authorization));
        if (request == null || request.accessToken() == null || request.accessToken().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "accessToken is required");
        }
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("clerk_user_id", user);
        row.put("access_token", cipher.encrypt(request.accessToken().trim()));
        row.put("token_issued_at", Instant.now().toString());
        row.put("updated_at", Instant.now().toString());
        supabase.upsert(TABLE, row);
        return get(authorization);
    }

    /**
     * Store an access token for a user, encrypted. Called in-process by the
     * Sharekhan controller right after a successful login, so the token is
     * persisted without a second round trip from the browser.
     */
    public void storeAccessToken(String username, String accessToken) {
        if (accessToken == null || accessToken.isBlank()) return;
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("clerk_user_id", username);
        row.put("access_token", cipher.encrypt(accessToken.trim()));
        row.put("token_issued_at", Instant.now().toString());
        row.put("updated_at", Instant.now().toString());
        supabase.upsert(TABLE, row);
    }

    /**
     * Decrypted credentials for internal use by the Sharekhan integration.
     * Not exposed over HTTP -- callers are other beans in this process.
     */
    public DecryptedCredentials load(String username) {
        JsonNode row = supabase.selectOne(TABLE, "clerk_user_id", username);
        if (row == null) return null;
        return new DecryptedCredentials(
                text(row, "sharekhan_api_key"),
                cipher.decrypt(text(row, "sharekhan_secret")),
                cipher.decrypt(text(row, "access_token")),
                text(row, "token_issued_at"));
    }

    @DeleteMapping("/credentials")
    public Map<String, Boolean> delete(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        String user = auth.requireUsername(bearer(authorization));
        supabase.deleteOne(TABLE, "clerk_user_id", user);
        return Map.of("deleted", true);
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }

    private String text(JsonNode row, String field) {
        JsonNode value = row.get(field);
        return value == null || value.isNull() ? null : value.asText();
    }

    private boolean isBlank(JsonNode row, String field) {
        String value = text(row, field);
        return value == null || value.isBlank();
    }

    public record SaveRequest(String apiKey, String secretKey) { }
    public record TokenRequest(String accessToken) { }
    /** @param apiKey returned in clear on purpose; secret/token presence is reported as booleans only. */
    public record CredentialSummary(boolean stored, String apiKey, boolean hasSecret,
                                    boolean hasAccessToken, String tokenIssuedAt) { }
    public record StorageStatus(boolean supabaseConfigured, boolean encryptionConfigured) { }
    public record DecryptedCredentials(String apiKey, String secretKey, String accessToken, String tokenIssuedAt) { }
}
