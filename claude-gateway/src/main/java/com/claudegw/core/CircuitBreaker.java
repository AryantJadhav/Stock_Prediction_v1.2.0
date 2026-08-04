package com.claudegw.core;

import java.time.Duration;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Per-endpoint circuit breaker: CLOSED, OPEN, HALF_OPEN.
 *
 * Stops sending requests to an endpoint that is already failing. Without one, a
 * dead API absorbs the full retry budget of every caller before failing over,
 * which turns one broken key into system-wide latency.
 *
 * Entirely lock-free. State transitions use compareAndSet, so a burst of
 * concurrent failures produces exactly one transition to OPEN rather than a
 * thundering herd of them.
 */
public final class CircuitBreaker {

    public enum State { CLOSED, OPEN, HALF_OPEN }

    private final int failureThreshold;
    private final long openNanos;
    private final int halfOpenProbes;

    private final AtomicReference<State> state = new AtomicReference<>(State.CLOSED);
    private final AtomicInteger consecutiveFailures = new AtomicInteger();
    private final AtomicLong openedAtNanos = new AtomicLong();
    /** Probes still allowed through while HALF_OPEN. */
    private final AtomicInteger probesLeft = new AtomicInteger();
    private final AtomicInteger probeSuccesses = new AtomicInteger();

    public CircuitBreaker(int failureThreshold, Duration openDuration, int halfOpenProbes) {
        this.failureThreshold = Math.max(1, failureThreshold);
        this.openNanos = openDuration.toNanos();
        this.halfOpenProbes = Math.max(1, halfOpenProbes);
    }

    /**
     * Whether a request may proceed.
     *
     * Also performs the OPEN -> HALF_OPEN transition when the cooldown has
     * elapsed. Doing it here rather than on a timer means no background thread
     * is needed and recovery is driven by actual demand.
     */
    public boolean allowRequest() {
        State current = state.get();
        if (current == State.CLOSED) return true;

        if (current == State.OPEN) {
            if (System.nanoTime() - openedAtNanos.get() < openNanos) return false;
            // Cooldown elapsed. Exactly one thread wins the transition; the rest
            // fall through to the HALF_OPEN branch below.
            if (state.compareAndSet(State.OPEN, State.HALF_OPEN)) {
                probesLeft.set(halfOpenProbes);
                probeSuccesses.set(0);
                return true;
            }
            current = state.get();
        }

        if (current == State.HALF_OPEN) {
            // Admit a limited number of probes. Everything else is rejected, so
            // a still-broken endpoint is not flooded the moment it half-opens.
            return probesLeft.getAndDecrement() > 0;
        }
        return true;
    }

    public void recordSuccess() {
        consecutiveFailures.set(0);
        if (state.get() == State.HALF_OPEN) {
            // Close only after enough probes succeed. A single success can be
            // luck; requiring several avoids flapping between states.
            if (probeSuccesses.incrementAndGet() >= halfOpenProbes) {
                state.compareAndSet(State.HALF_OPEN, State.CLOSED);
            }
        }
    }

    public void recordFailure() {
        if (state.get() == State.HALF_OPEN) {
            trip();   // a failure during probing means it is still broken
            return;
        }
        if (consecutiveFailures.incrementAndGet() >= failureThreshold) trip();
    }

    private void trip() {
        openedAtNanos.set(System.nanoTime());
        state.set(State.OPEN);
        consecutiveFailures.set(0);
    }

    public State state() { return state.get(); }
    public int consecutiveFailures() { return consecutiveFailures.get(); }

    /** Seconds until a probe is admitted; 0 when requests are flowing. */
    public long secondsUntilRetry() {
        if (state.get() != State.OPEN) return 0;
        long remaining = openNanos - (System.nanoTime() - openedAtNanos.get());
        return remaining <= 0 ? 0 : Duration.ofNanos(remaining).toSeconds();
    }
}
