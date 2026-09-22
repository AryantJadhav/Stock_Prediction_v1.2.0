package com.stockapp.backend.prediction;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.stockapp.backend.auth.AuthService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Bridge from the browser to the Branch A model, which runs in Python.
 *
 * A proxy rather than letting the page call the Python service directly, for
 * three reasons:
 *
 *  - the page is served from :8081 and the model from :8100, so a direct call
 *    is cross-origin and needs CORS on a service that has no authentication
 *  - the prediction service binds to localhost and must stay unreachable from
 *    the network; only this backend should be able to talk to it
 *  - authentication already lives here, so the same session check that guards
 *    every other endpoint guards this one
 */
@RestController
@RequestMapping("/api/prediction")
public class PredictionController {

    private static final ObjectMapper JSON = new ObjectMapper();

    private final AuthService auth;
    private final String serviceUrl;
    private final HttpClient http;

    public PredictionController(AuthService auth,
                                @Value("${prediction.service-url:http://127.0.0.1:8100}") String serviceUrl) {
        this.auth = auth;
        this.serviceUrl = serviceUrl.endsWith("/")
                ? serviceUrl.substring(0, serviceUrl.length() - 1) : serviceUrl;
        this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(3)).build();
    }

    @GetMapping("/status")
    public Map<String, Object> status(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("serviceUrl", serviceUrl);
        try {
            HttpResponse<String> response = call("/health");
            out.put("available", response.statusCode() == 200);
            out.put("detail", response.body());
        } catch (Exception error) {
            // Reported, not thrown: "the model service is not running" is a
            // normal state the UI should display, not a backend failure.
            out.put("available", false);
            out.put("detail", "not reachable: " + error.getMessage()
                    + " — start it with: python -m app.predict_service");
        }
        return out;
    }

    @GetMapping
    public Map<String, Object> predict(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestParam String symbol,
            @RequestParam(defaultValue = "15m") String timeframe,
            @RequestParam(required = false) String asOf) {
        auth.requireUsername(bearer(authorization));

        String path = "/predict?symbol=" + encode(symbol) + "&timeframe=" + encode(timeframe)
                + (asOf == null || asOf.isBlank() ? "" : "&asOf=" + encode(asOf));
        HttpResponse<String> response;
        try {
            response = call(path);
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                    "Prediction service unreachable at " + serviceUrl
                  + ". Start it in WSL with: python -m app.predict_service");
        }

        try {
            JsonNode body = JSON.readTree(response.body());
            if (response.statusCode() != 200) {
                // Pass the model's own reason through unchanged. "Not enough
                // bars" is far more useful to the user than a generic failure,
                // and rewriting it here would lose that.
                throw new ResponseStatusException(
                        HttpStatus.valueOf(response.statusCode()),
                        body.path("error").asText(response.body()));
            }
            // The 128-d embedding is for the decision layer, not the browser.
            Map<String, Object> out = JSON.convertValue(body, LinkedHashMap.class);
            out.remove("embedding");
            return out;
        } catch (ResponseStatusException known) {
            throw known;
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Unreadable response from the prediction service: " + error.getMessage());
        }
    }

    private HttpResponse<String> call(String path) throws Exception {
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(serviceUrl + path))
                // Generous: the first prediction after startup pays for a Keras
                // model load, which can take several seconds.
                .timeout(Duration.ofSeconds(30))
                .GET().build();
        return http.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private String encode(String value) {
        return java.net.URLEncoder.encode(value, StandardCharsets.UTF_8);
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
