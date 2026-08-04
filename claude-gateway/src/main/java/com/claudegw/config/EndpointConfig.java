package com.claudegw.config;

import java.time.Duration;

/**
 * Immutable configuration for ONE API key.
 *
 * A record, so configuration cannot be mutated after construction. This is what
 * lets every endpoint share config across threads with no locking: the only
 * mutable state in the system is metrics and circuit-breaker state, both of
 * which are explicitly atomic.
 *
 * @param name            identifier used in logs and metrics, e.g. "api-1"
 * @param apiKey          the Anthropic API key
 * @param baseUrl         API base, normally https://api.anthropic.com
 * @param model           model id, e.g. claude-opus-5
 * @param maxConcurrent   in-flight requests allowed before queueing
 * @param queueCapacity   waiting requests allowed before rejecting outright
 * @param requestsPerMinute local rate limit; traffic shifts away as it nears
 * @param tokensPerMinute   local token budget, same behaviour
 * @param weight          relative share for weighted strategies
 */
public record EndpointConfig(
        String name,
        String apiKey,
        String baseUrl,
        String model,
        int maxConcurrent,
        int queueCapacity,
        int requestsPerMinute,
        long tokensPerMinute,
        int weight,
        Duration connectTimeout,
        Duration requestTimeout,
        int maxRetries,
        Duration retryBaseDelay,
        int circuitFailureThreshold,
        Duration circuitOpenDuration,
        int circuitHalfOpenProbes) {

    public EndpointConfig {
        if (name == null || name.isBlank()) throw new IllegalArgumentException("name is required");
        if (apiKey == null || apiKey.isBlank()) throw new IllegalArgumentException(name + ": apiKey is required");
        if (maxConcurrent < 1) throw new IllegalArgumentException(name + ": maxConcurrent must be >= 1");
        if (weight < 1) throw new IllegalArgumentException(name + ": weight must be >= 1");
    }

    /** Sensible defaults; override only what matters. */
    public static EndpointConfig of(String name, String apiKey, String model) {
        return new EndpointConfig(
                name, apiKey, "https://api.anthropic.com", model,
                32,      // maxConcurrent
                512,     // queueCapacity
                1000,    // requestsPerMinute
                400_000, // tokensPerMinute
                1,       // weight
                Duration.ofSeconds(10),
                Duration.ofMinutes(10),
                3,
                Duration.ofMillis(250),
                5,
                Duration.ofSeconds(30),
                2);
    }

    public EndpointConfig withBaseUrl(String url) {
        return new EndpointConfig(name, apiKey, url, model, maxConcurrent, queueCapacity,
                requestsPerMinute, tokensPerMinute, weight, connectTimeout, requestTimeout,
                maxRetries, retryBaseDelay, circuitFailureThreshold, circuitOpenDuration,
                circuitHalfOpenProbes);
    }

    public EndpointConfig withLimits(int requestsPerMinute, long tokensPerMinute) {
        return new EndpointConfig(name, apiKey, baseUrl, model, maxConcurrent, queueCapacity,
                requestsPerMinute, tokensPerMinute, weight, connectTimeout, requestTimeout,
                maxRetries, retryBaseDelay, circuitFailureThreshold, circuitOpenDuration,
                circuitHalfOpenProbes);
    }

    public EndpointConfig withWeight(int weight) {
        return new EndpointConfig(name, apiKey, baseUrl, model, maxConcurrent, queueCapacity,
                requestsPerMinute, tokensPerMinute, weight, connectTimeout, requestTimeout,
                maxRetries, retryBaseDelay, circuitFailureThreshold, circuitOpenDuration,
                circuitHalfOpenProbes);
    }
}
