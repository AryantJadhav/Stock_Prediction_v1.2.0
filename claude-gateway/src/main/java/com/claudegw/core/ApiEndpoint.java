package com.claudegw.core;

import com.claudegw.config.EndpointConfig;
import com.claudegw.model.Messages;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.time.Instant;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.LongAdder;

/**
 * One API key and everything that belongs to it.
 *
 * Nothing mutable is shared with any other endpoint: its own HttpClient (and so
 * its own connection pool), token generator, rate tracker, circuit breaker,
 * health monitor and concurrency permit. That isolation is what makes failover
 * meaningful -- a saturated or broken key cannot degrade the other.
 */
public final class ApiEndpoint {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final String API_VERSION = "2023-06-01";

    private final EndpointConfig config;
    private final HttpClient http;
    private final TokenGenerator tokens;
    private final RateLimitTracker rateLimit;
    private final CircuitBreaker breaker;
    private final HealthMonitor health;

    /**
     * Concurrency limit. A semaphore rather than a bounded executor because
     * requests run on virtual threads -- the constraint we care about is
     * in-flight calls to the provider, not threads, and a permit models that
     * directly.
     */
    private final Semaphore permits;
    private final AtomicInteger queued = new AtomicInteger();
    private final AtomicInteger active = new AtomicInteger();
    private final LongAdder completed = new LongAdder();
    private final LongAdder failed = new LongAdder();
    private final LongAdder rejected = new LongAdder();

    public ApiEndpoint(EndpointConfig config) {
        this.config = config;
        this.tokens = new TokenGenerator(config.name());
        this.rateLimit = new RateLimitTracker(config.requestsPerMinute(), config.tokensPerMinute());
        this.breaker = new CircuitBreaker(config.circuitFailureThreshold(),
                config.circuitOpenDuration(), config.circuitHalfOpenProbes());
        this.health = new HealthMonitor();
        this.permits = new Semaphore(config.maxConcurrent(), true);

        // HTTP/2 with connection reuse, on virtual threads. The JDK client
        // multiplexes concurrent requests over a single HTTP/2 connection, so
        // no separate pooling layer is needed.
        this.http = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_2)
                .connectTimeout(config.connectTimeout())
                .executor(java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor())
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build();
    }

    public EndpointConfig config()      { return config; }
    public String name()                { return config.name(); }
    public TokenGenerator tokens()      { return tokens; }
    public RateLimitTracker rateLimit() { return rateLimit; }
    public CircuitBreaker breaker()     { return breaker; }
    public HealthMonitor health()       { return health; }

    public int activeRequests()   { return active.get(); }
    public int queueLength()      { return queued.get(); }
    public long completedCount()  { return completed.sum(); }
    public long failedCount()     { return failed.sum(); }
    public long rejectedCount()   { return rejected.sum(); }

    /** Available to take work: breaker closed, queue not full, rate limit has room. */
    public boolean isAvailable(long estimatedTokens) {
        if (breaker.state() == CircuitBreaker.State.OPEN) return false;
        if (queued.get() >= config.queueCapacity()) return false;
        if (rateLimit.isBlocked()) return false;
        return rateLimit.headroom() > 0d;
    }

    /** Load from 0 upward; used to pick the least busy endpoint. */
    public double loadFactor() {
        double concurrency = (double) active.get() / config.maxConcurrent();
        double queue = (double) queued.get() / Math.max(1, config.queueCapacity());
        return concurrency + queue;
    }

    /**
     * Send one request. Retries and failover live above this: an endpoint
     * reports what happened and does not decide policy.
     */
    public CompletableFuture<Messages.Response> send(Messages.Request request, String requestId) {
        long estimated = tokens.estimateTokens(request.flattenedText(), request.maxTokens());

        if (!breaker.allowRequest()) {
            rejected.increment();
            return CompletableFuture.failedFuture(new Messages.GatewayException(
                    config.name() + ": circuit is open, retry in " + breaker.secondsUntilRetry() + "s",
                    503, null));
        }
        if (!rateLimit.tryAcquire(estimated)) {
            rejected.increment();
            return CompletableFuture.failedFuture(new Messages.GatewayException(
                    config.name() + ": local rate limit reached", 429, null));
        }

        queued.incrementAndGet();
        Instant queuedAt = Instant.now();

        // Acquire the permit on a virtual thread so waiting costs no platform
        // thread: blocking here is nearly free and keeps the code linear.
        return CompletableFuture
                .supplyAsync(() -> {
                    try {
                        permits.acquire();
                        return true;
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                        throw new Messages.GatewayException(config.name() + ": interrupted while queued", 503, interrupted);
                    }
                }, java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor())
                .thenCompose(ignored -> {
                    queued.decrementAndGet();
                    active.incrementAndGet();
                    long queueMillis = Duration.between(queuedAt, Instant.now()).toMillis();
                    long startNanos = System.nanoTime();

                    return http.sendAsync(build(request), HttpResponse.BodyHandlers.ofString())
                            .handle((response, error) -> {
                                long micros = (System.nanoTime() - startNanos) / 1000;
                                active.decrementAndGet();
                                permits.release();

                                if (error != null) {
                                    failed.increment();
                                    health.recordFailure(micros);
                                    breaker.recordFailure();
                                    throw new Messages.GatewayException(
                                            config.name() + ": " + error.getClass().getSimpleName()
                                                    + ": " + error.getMessage(), 0, error);
                                }
                                return finish(response, requestId, estimated, micros, queueMillis);
                            });
                });
    }

    private HttpRequest build(Messages.Request request) {
        ObjectNode body = JSON.createObjectNode();
        body.put("model", config.model());
        body.put("max_tokens", request.maxTokens());
        if (request.system() != null) body.put("system", request.system());
        if (request.temperature() != null) body.put("temperature", request.temperature());

        ArrayNode messages = body.putArray("messages");
        for (Messages.Message message : request.messages()) {
            ObjectNode node = messages.addObject();
            node.put("role", message.role());
            node.put("content", message.content());
        }
        request.extra().forEach((key, value) -> body.putPOJO(key, value));

        return HttpRequest.newBuilder()
                .uri(URI.create(config.baseUrl() + "/v1/messages"))
                .timeout(config.requestTimeout())
                .header("x-api-key", config.apiKey())
                .header("anthropic-version", API_VERSION)
                .header("content-type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build();
    }

    private Messages.Response finish(HttpResponse<String> response, String requestId,
                                     long estimated, long micros, long queueMillis) {
        readRateLimitHeaders(response);
        int status = response.statusCode();

        if (status >= 200 && status < 300) {
            try {
                JsonNode root = JSON.readTree(response.body());
                JsonNode usage = root.path("usage");
                long input = usage.path("input_tokens").asLong(0);
                long output = usage.path("output_tokens").asLong(0);

                StringBuilder text = new StringBuilder();
                for (JsonNode block : root.path("content")) {
                    if ("text".equals(block.path("type").asText())) text.append(block.path("text").asText());
                }

                tokens.record(input, output);
                rateLimit.settle(estimated, input + output);
                health.recordSuccess(micros);
                breaker.recordSuccess();
                completed.increment();

                return new Messages.Response(requestId, config.name(), text.toString(),
                        root.path("stop_reason").asText(null), input, output, status,
                        micros / 1000, queueMillis, 1, response.body());
            } catch (Exception parseError) {
                failed.increment();
                health.recordFailure(micros);
                breaker.recordFailure();
                throw new Messages.GatewayException(
                        config.name() + ": unreadable success response: " + parseError.getMessage(),
                        status, parseError);
            }
        }

        // 429 carries Retry-After. Honouring it exactly matters: guessing a
        // shorter wait produces another 429 and burns the retry budget.
        if (status == 429) {
            response.headers().firstValue("retry-after").ifPresent(value -> {
                try { rateLimit.blockFor(Duration.ofSeconds(Long.parseLong(value.trim()))); }
                catch (NumberFormatException ignored) { rateLimit.blockFor(Duration.ofSeconds(5)); }
            });
        }

        failed.increment();
        health.recordFailure(micros);
        // 4xx other than 429 are the caller's fault -- a bad request will fail
        // identically on the other key, so it must not count against this
        // endpoint's health or trip its breaker.
        if (status == 429 || status >= 500) breaker.recordFailure();

        throw new Messages.GatewayException(
                config.name() + ": HTTP " + status + " " + truncate(response.body()), status, null);
    }

    private void readRateLimitHeaders(HttpResponse<String> response) {
        Long requests = header(response, "anthropic-ratelimit-requests-remaining");
        Long tokensLeft = header(response, "anthropic-ratelimit-tokens-remaining");
        Instant resets = response.headers().firstValue("anthropic-ratelimit-tokens-reset")
                .map(value -> { try { return Instant.parse(value); } catch (Exception e) { return null; } })
                .orElse(null);
        rateLimit.updateFromHeaders(requests, tokensLeft, resets);
    }

    private Long header(HttpResponse<String> response, String name) {
        return response.headers().firstValue(name)
                .map(value -> { try { return Long.parseLong(value.trim()); } catch (Exception e) { return null; } })
                .orElse(null);
    }

    private String truncate(String body) {
        if (body == null) return "";
        return body.length() <= 300 ? body : body.substring(0, 300) + "…";
    }
}
