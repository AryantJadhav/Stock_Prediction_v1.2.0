package com.claudegw;

import com.claudegw.balance.LoadBalancer;
import com.claudegw.config.EndpointConfig;
import com.claudegw.core.ApiEndpoint;
import com.claudegw.metrics.MetricsSnapshot;
import com.claudegw.model.Messages;
import com.claudegw.util.StructuredLog;

import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.LongAdder;

/**
 * The gateway. Construct once, share everywhere, close on shutdown.
 *
 * Deliberately the ONLY public entry point: endpoints, strategies, breakers and
 * trackers are implementation detail. Callers hand over a request and get a
 * response, and every routing decision happens behind this class.
 *
 * <pre>
 * ClaudeGateway gateway = ClaudeGateway.builder()
 *         .endpoint(EndpointConfig.of("api-1", key1, "claude-opus-5"))
 *         .endpoint(EndpointConfig.of("api-2", key2, "claude-opus-5"))
 *         .strategy(LoadBalancer.Strategy.ADAPTIVE)
 *         .build();
 *
 * String answer = gateway.complete("Summarise this.").join().text();
 * </pre>
 */
public final class ClaudeGateway implements AutoCloseable {

    private final List<ApiEndpoint> endpoints;
    private final LoadBalancer balancer;
    private final int maxAttempts;
    private final Duration retryBaseDelay;
    private final StructuredLog log;
    private final ScheduledExecutorService scheduler;

    private final LongAdder totalRequests = new LongAdder();
    private final LongAdder totalFailures = new LongAdder();
    private final LongAdder totalRetries = new LongAdder();
    private final long startedAtMillis = System.currentTimeMillis();

    private ClaudeGateway(Builder builder) {
        if (builder.configs.isEmpty()) throw new IllegalArgumentException("At least one endpoint is required");
        List<ApiEndpoint> built = new ArrayList<>();
        for (EndpointConfig config : builder.configs) built.add(new ApiEndpoint(config));
        this.endpoints = List.copyOf(built);
        this.balancer = LoadBalancer.of(builder.strategy);
        this.maxAttempts = builder.maxAttempts;
        this.retryBaseDelay = builder.retryBaseDelay;
        this.log = builder.log;
        // One daemon thread, only ever used to schedule backoff delays. Sleeping
        // a virtual thread would work too, but a timer avoids holding a task
        // parked for the whole delay.
        this.scheduler = java.util.concurrent.Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "claude-gateway-retry");
            thread.setDaemon(true);
            return thread;
        });
    }

    // ------------------------------------------------------------------- api

    public CompletableFuture<Messages.Response> complete(String prompt) {
        return send(Messages.Request.of(prompt));
    }

    /**
     * Route, send, and fail over as needed.
     *
     * Each attempt picks the best endpoint NOT already tried. Retrying the same
     * endpoint that just failed is nearly always wasted time -- the value of two
     * keys is that the second attempt goes somewhere else.
     */
    public CompletableFuture<Messages.Response> send(Messages.Request request) {
        totalRequests.increment();
        Set<String> tried = new LinkedHashSet<>();
        String requestId = endpoints.get(0).tokens().nextRequestId();
        long estimated = endpoints.get(0).tokens()
                .estimateTokens(request.flattenedText(), request.maxTokens());
        return attempt(request, requestId, estimated, tried, 1, System.nanoTime());
    }

    private CompletableFuture<Messages.Response> attempt(Messages.Request request, String requestId,
                                                         long estimated, Set<String> tried,
                                                         int attemptNumber, long startNanos) {
        ApiEndpoint chosen = select(tried, estimated);

        // Nothing available: if some endpoints were merely busy rather than
        // permanently tried, allow a later attempt to revisit them.
        if (chosen == null && !tried.isEmpty() && attemptNumber <= maxAttempts) {
            tried.clear();
            chosen = select(tried, estimated);
        }
        if (chosen == null) {
            totalFailures.increment();
            return CompletableFuture.failedFuture(new Messages.GatewayException(
                    "No endpoint can serve this request: " + describeUnavailability(), 503, null));
        }

        final ApiEndpoint endpoint = chosen;
        tried.add(endpoint.name());
        final int attempt = attemptNumber;

        return endpoint.send(request, requestId)
                .thenApply(response -> {
                    log.request(requestId, endpoint.name(), response.statusCode(),
                            response.latencyMillis(), response.queueMillis(),
                            response.totalTokens(), attempt, null);
                    return new Messages.Response(response.requestId(), response.endpoint(),
                            response.text(), response.stopReason(), response.inputTokens(),
                            response.outputTokens(), response.statusCode(),
                            (System.nanoTime() - startNanos) / 1_000_000,
                            response.queueMillis(), attempt, response.rawJson());
                })
                .exceptionallyCompose(error -> {
                    Throwable cause = error instanceof java.util.concurrent.CompletionException
                            ? error.getCause() : error;
                    int status = cause instanceof Messages.GatewayException gatewayError
                            ? gatewayError.statusCode() : 0;
                    log.request(requestId, endpoint.name(), status, 0, 0, 0, attempt, cause.getMessage());

                    if (!isRetryable(status) || attempt >= maxAttempts) {
                        totalFailures.increment();
                        return CompletableFuture.failedFuture(cause);
                    }
                    totalRetries.increment();
                    return delayed(backoffMillis(attempt))
                            .thenCompose(ignored -> attempt(request, requestId, estimated,
                                    tried, attempt + 1, startNanos));
                });
    }

    private ApiEndpoint select(Set<String> tried, long estimatedTokens) {
        List<ApiEndpoint> candidates = new ArrayList<>();
        for (ApiEndpoint endpoint : endpoints) {
            if (tried.contains(endpoint.name())) continue;
            if (!endpoint.isAvailable(estimatedTokens)) continue;
            candidates.add(endpoint);
        }
        return balancer.choose(candidates, estimatedTokens);
    }

    /**
     * Only transient conditions are retried.
     *
     * 4xx other than 429 mean the request itself is wrong -- a malformed body or
     * an invalid key fails identically on the other endpoint, so retrying wastes
     * quota and delays the error the caller needs to see. Status 0 is a
     * transport failure (timeout, DNS, connection refused, TLS), which is worth
     * another try elsewhere.
     */
    private boolean isRetryable(int status) {
        if (status == 0) return true;
        if (status == 429) return true;
        return status >= 500 && status <= 599;
    }

    /**
     * Exponential backoff with full jitter.
     *
     * Jitter matters more than the exponent here: without it, every caller that
     * hit the same 429 retries at the same instant and recreates the overload
     * they were backing off from.
     */
    private long backoffMillis(int attempt) {
        long ceiling = Math.min(retryBaseDelay.toMillis() * (1L << Math.min(attempt, 10)), 10_000L);
        return ThreadLocalRandom.current().nextLong(retryBaseDelay.toMillis(), ceiling + 1);
    }

    private CompletableFuture<Void> delayed(long millis) {
        CompletableFuture<Void> future = new CompletableFuture<>();
        scheduler.schedule(() -> future.complete(null), millis, TimeUnit.MILLISECONDS);
        return future;
    }

    private String describeUnavailability() {
        StringBuilder detail = new StringBuilder();
        for (ApiEndpoint endpoint : endpoints) {
            if (detail.length() > 0) detail.append("; ");
            detail.append(endpoint.name()).append(" breaker=").append(endpoint.breaker().state())
                  .append(" queue=").append(endpoint.queueLength())
                  .append(" headroom=").append(String.format("%.2f", endpoint.rateLimit().headroom()));
        }
        return detail.toString();
    }

    // --------------------------------------------------------------- metrics

    public MetricsSnapshot metrics() {
        return MetricsSnapshot.capture(endpoints, balancer.name(), totalRequests.sum(),
                totalFailures.sum(), totalRetries.sum(), startedAtMillis);
    }

    public List<ApiEndpoint> endpoints() { return endpoints; }

    @Override public void close() { scheduler.shutdownNow(); }

    // --------------------------------------------------------------- builder

    public static Builder builder() { return new Builder(); }

    public static final class Builder {
        private final List<EndpointConfig> configs = new ArrayList<>();
        private LoadBalancer.Strategy strategy = LoadBalancer.Strategy.ADAPTIVE;
        private int maxAttempts = 3;
        private Duration retryBaseDelay = Duration.ofMillis(250);
        private StructuredLog log = StructuredLog.toStdout();

        public Builder endpoint(EndpointConfig config) { configs.add(config); return this; }
        public Builder strategy(LoadBalancer.Strategy value) { strategy = value; return this; }
        public Builder maxAttempts(int value) { maxAttempts = Math.max(1, value); return this; }
        public Builder retryBaseDelay(Duration value) { retryBaseDelay = value; return this; }
        public Builder log(StructuredLog value) { log = value; return this; }
        public ClaudeGateway build() { return new ClaudeGateway(this); }
    }
}
