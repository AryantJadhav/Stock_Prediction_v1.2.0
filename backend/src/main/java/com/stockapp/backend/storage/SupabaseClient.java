package com.stockapp.backend.storage;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Map;

/**
 * Minimal Supabase (PostgREST) client over the JDK HTTP client.
 *
 * Uses the service_role key, which bypasses row-level security. That is
 * appropriate here precisely because the browser never talks to Supabase: every
 * request originates in this backend, which has already verified the caller's
 * Clerk session and scopes the query to that user's id. The anon key is not used
 * at all, and RLS is left enabled with no policies so a leaked anon key reaches
 * nothing.
 *
 * Configuration is read from the environment rather than committed:
 *   SUPABASE_URL=https://xxxx.supabase.co
 *   SUPABASE_SERVICE_KEY=...
 */
@Service
public class SupabaseClient {

    private final ObjectMapper mapper = new ObjectMapper();
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10)).build();
    private final String url;
    private final String serviceKey;

    public SupabaseClient(@Value("${supabase.url:}") String url,
                          @Value("${supabase.service-key:}") String serviceKey) {
        this.url = url == null ? "" : url.replaceAll("/+$", "");
        this.serviceKey = serviceKey == null ? "" : serviceKey.trim();
    }

    public boolean isConfigured() { return !url.isBlank() && !serviceKey.isBlank(); }

    /**
     * Insert or update one row, matched on the primary key.
     * Prefer: resolution=merge-duplicates turns this into an upsert, so saving
     * credentials twice updates rather than failing on a duplicate key.
     */
    public void upsert(String table, Map<String, Object> row) {
        requireConfigured();
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(url + "/rest/v1/" + table))
                .header("apikey", serviceKey)
                .header("Authorization", "Bearer " + serviceKey)
                .header("Content-Type", "application/json")
                .header("Prefer", "resolution=merge-duplicates,return=minimal")
                .POST(HttpRequest.BodyPublishers.ofString(json(row))));
        if (response.statusCode() >= 300) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Supabase upsert failed (" + response.statusCode() + "): " + response.body());
        }
    }

    /** Single row by equality on one column, or null when absent. */
    public JsonNode selectOne(String table, String column, String value) {
        requireConfigured();
        String query = url + "/rest/v1/" + table
                + "?" + encode(column) + "=eq." + encode(value) + "&limit=1";
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(query))
                .header("apikey", serviceKey)
                .header("Authorization", "Bearer " + serviceKey)
                .GET());
        if (response.statusCode() >= 300) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Supabase select failed (" + response.statusCode() + "): " + response.body());
        }
        try {
            JsonNode rows = mapper.readTree(response.body());
            return rows.isArray() && rows.size() > 0 ? rows.get(0) : null;
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Unreadable Supabase response: " + error.getMessage());
        }
    }

    public void deleteOne(String table, String column, String value) {
        requireConfigured();
        String query = url + "/rest/v1/" + table + "?" + encode(column) + "=eq." + encode(value);
        HttpResponse<String> response = send(HttpRequest.newBuilder()
                .uri(URI.create(query))
                .header("apikey", serviceKey)
                .header("Authorization", "Bearer " + serviceKey)
                .header("Prefer", "return=minimal")
                .DELETE());
        if (response.statusCode() >= 300) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Supabase delete failed (" + response.statusCode() + "): " + response.body());
        }
    }

    private HttpResponse<String> send(HttpRequest.Builder builder) {
        try {
            return http.send(builder.timeout(Duration.ofSeconds(15)).build(),
                    HttpResponse.BodyHandlers.ofString());
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Could not reach Supabase: " + error.getMessage());
        }
    }

    private void requireConfigured() {
        if (!isConfigured()) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                    "Supabase is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_KEY "
                  + "in the backend environment.");
        }
    }

    private String encode(String value) {
        return URLEncoder.encode(value, StandardCharsets.UTF_8);
    }

    private String json(Object value) {
        try {
            return mapper.writeValueAsString(value);
        } catch (Exception error) {
            throw new IllegalStateException("Could not serialise Supabase payload", error);
        }
    }
}
