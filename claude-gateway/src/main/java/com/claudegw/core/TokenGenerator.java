package com.claudegw.core;

import java.time.Instant;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Per-endpoint request identity and token accounting.
 *
 * One instance per API key, never shared. That isolation is the point: token
 * budgets are enforced per key by the provider, so a shared counter would let
 * one key's usage suppress traffic to the other.
 *
 * Counters are LongAdder rather than AtomicLong because they are written on
 * every request and read rarely. Under contention LongAdder spreads writes
 * across cells instead of hammering one cache line, which is exactly the
 * hot-write, cold-read pattern here.
 */
public final class TokenGenerator {

    /** How many recent requests to keep for the rolling average. */
    private static final int HISTORY = 256;

    /**
     * Characters per token, used for the pre-flight estimate.
     *
     * A deliberate approximation: real tokenisation needs the model's
     * vocabulary, which is not available client-side. ~3.5 chars/token is close
     * for English prose and errs slightly high, which is the safe direction --
     * over-estimating reserves more budget than needed and cannot cause an
     * unexpected 429.
     */
    private static final double CHARS_PER_TOKEN = 3.5;

    private final String endpointName;
    private final AtomicLong sequence = new AtomicLong();

    private final LongAdder inputTokens = new LongAdder();
    private final LongAdder outputTokens = new LongAdder();
    private final LongAdder requests = new LongAdder();

    /** Recent per-request totals, newest first. Bounded, so it cannot grow. */
    private final ConcurrentLinkedDeque<Long> recent = new ConcurrentLinkedDeque<>();

    public TokenGenerator(String endpointName) {
        this.endpointName = endpointName;
    }

    /**
     * Request id: endpoint name, timestamp and a monotonic counter.
     *
     * Includes the endpoint so a log line identifies which key served it
     * without a join, and a counter rather than a UUID because ids are
     * generated on every request and UUID.randomUUID() draws on the shared
     * secure random, which becomes a contention point under load.
     */
    public String nextRequestId() {
        return endpointName + "-" + Instant.now().toEpochMilli() + "-" + sequence.incrementAndGet();
    }

    /** Pre-flight estimate, used to decide whether the token budget allows a call. */
    public long estimateTokens(String prompt, int maxOutputTokens) {
        long input = prompt == null ? 0 : (long) Math.ceil(prompt.length() / CHARS_PER_TOKEN);
        return input + Math.max(0, maxOutputTokens);
    }

    /** Record actual usage reported by the API. */
    public void record(long input, long output) {
        inputTokens.add(input);
        outputTokens.add(output);
        requests.increment();
        recent.addFirst(input + output);
        // Trim from the tail; a bounded deque keeps the average rolling without
        // unbounded memory growth over a long-running process.
        while (recent.size() > HISTORY) recent.pollLast();
    }

    public long inputTokens()  { return inputTokens.sum(); }
    public long outputTokens() { return outputTokens.sum(); }
    public long totalTokens()  { return inputTokens.sum() + outputTokens.sum(); }
    public long requestCount() { return requests.sum(); }

    /** Mean tokens per request over the recent window; 0 when nothing recorded. */
    public double averageTokens() {
        long sum = 0;
        int count = 0;
        for (Long value : recent) { sum += value; count++; }
        return count == 0 ? 0d : (double) sum / count;
    }

    public Snapshot snapshot(long budgetPerMinute, long usedThisMinute) {
        return new Snapshot(endpointName, totalTokens(), inputTokens(), outputTokens(),
                averageTokens(), Math.max(0, budgetPerMinute - usedThisMinute),
                requestCount(), Instant.now());
    }

    public record Snapshot(String endpoint, long totalTokens, long inputTokens, long outputTokens,
                           double averageTokens, long remainingThisMinute, long requests,
                           Instant at) { }
}
