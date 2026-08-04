package com.claudegw.core;

import java.time.Instant;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Per-endpoint rate-limit accounting, from two sources.
 *
 * LOCAL: a sliding one-minute count of requests and tokens, so traffic can be
 * steered away BEFORE the provider starts rejecting. Reacting only to 429s
 * means every shift of traffic costs a failed request first.
 *
 * REMOTE: the provider's own anthropic-ratelimit-* headers and Retry-After,
 * which are authoritative and override the local estimate whenever present.
 *
 * The window is a simple two-bucket rotation rather than a precise sliding
 * window: exact accounting would need a timestamp per request, and the cost of
 * that on every call outweighs the benefit for a signal used to bias routing.
 */
public final class RateLimitTracker {

    private static final long WINDOW_NANOS = 60_000_000_000L;   // one minute

    private final int requestLimit;
    private final long tokenLimit;

    private final AtomicLong windowStartNanos = new AtomicLong(System.nanoTime());
    private final AtomicLong requestsInWindow = new AtomicLong();
    private final AtomicLong tokensInWindow = new AtomicLong();

    /** Authoritative values from response headers, when the provider sends them. */
    private final AtomicReference<Remote> remote = new AtomicReference<>(null);
    /** Set when a 429 carries Retry-After; requests are refused until it passes. */
    private final AtomicLong blockedUntilNanos = new AtomicLong();

    public record Remote(Long requestsRemaining, Long tokensRemaining, Instant resetsAt) { }

    public RateLimitTracker(int requestsPerMinute, long tokensPerMinute) {
        this.requestLimit = Math.max(1, requestsPerMinute);
        this.tokenLimit = Math.max(1, tokensPerMinute);
    }

    private void rollIfNeeded() {
        long start = windowStartNanos.get();
        long now = System.nanoTime();
        if (now - start < WINDOW_NANOS) return;
        // One thread rolls the window; the others simply proceed against the
        // new counts. A lost race costs at most a few misattributed requests.
        if (windowStartNanos.compareAndSet(start, now)) {
            requestsInWindow.set(0);
            tokensInWindow.set(0);
        }
    }

    /** Reserve capacity for a request. False means this endpoint should be skipped. */
    public boolean tryAcquire(long estimatedTokens) {
        if (System.nanoTime() < blockedUntilNanos.get()) return false;
        rollIfNeeded();

        Remote snapshot = remote.get();
        if (snapshot != null) {
            if (snapshot.requestsRemaining() != null && snapshot.requestsRemaining() <= 0) return false;
            if (snapshot.tokensRemaining() != null && snapshot.tokensRemaining() < estimatedTokens) return false;
        }
        if (requestsInWindow.get() >= requestLimit) return false;
        if (tokensInWindow.get() + estimatedTokens > tokenLimit) return false;

        requestsInWindow.incrementAndGet();
        tokensInWindow.addAndGet(estimatedTokens);
        return true;
    }

    /** Correct the reservation once real usage is known. */
    public void settle(long estimatedTokens, long actualTokens) {
        tokensInWindow.addAndGet(actualTokens - estimatedTokens);
    }

    public void updateFromHeaders(Long requestsRemaining, Long tokensRemaining, Instant resetsAt) {
        if (requestsRemaining == null && tokensRemaining == null) return;
        remote.set(new Remote(requestsRemaining, tokensRemaining, resetsAt));
    }

    /** Honour Retry-After from a 429 exactly; guessing would risk another 429. */
    public void blockFor(java.time.Duration duration) {
        blockedUntilNanos.set(System.nanoTime() + duration.toNanos());
    }

    /**
     * Headroom from 0.0 (exhausted) to 1.0 (untouched).
     * Used by the adaptive strategy to prefer the endpoint with more room.
     */
    public double headroom() {
        if (System.nanoTime() < blockedUntilNanos.get()) return 0d;
        rollIfNeeded();
        double byRequests = 1d - Math.min(1d, (double) requestsInWindow.get() / requestLimit);
        double byTokens = 1d - Math.min(1d, (double) tokensInWindow.get() / tokenLimit);
        Remote snapshot = remote.get();
        if (snapshot != null && snapshot.tokensRemaining() != null) {
            byTokens = Math.min(byTokens, Math.min(1d, (double) snapshot.tokensRemaining() / tokenLimit));
        }
        return Math.min(byRequests, byTokens);
    }

    public long requestsUsedThisMinute() { rollIfNeeded(); return requestsInWindow.get(); }
    public long tokensUsedThisMinute()   { rollIfNeeded(); return tokensInWindow.get(); }
    public long requestLimit()           { return requestLimit; }
    public long tokenLimit()             { return tokenLimit; }
    public boolean isBlocked()           { return System.nanoTime() < blockedUntilNanos.get(); }
}
