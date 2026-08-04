package com.claudegw.core;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Rolling health signal for one endpoint.
 *
 * Latency is tracked as an exponentially weighted moving average rather than a
 * plain mean. A plain mean over the process lifetime stops responding to change
 * within minutes -- an endpoint that degrades badly would keep a healthy-looking
 * average for a long time, which is exactly when routing needs to react.
 *
 * Health here is a MEASUREMENT, not a decision: it reports latency and success
 * rate. Whether to stop sending traffic is the circuit breaker's job. Keeping
 * those separate means a slow-but-working endpoint can be de-prioritised without
 * being taken out of service.
 */
public final class HealthMonitor {

    /** Weight of the newest sample in the EWMA. Higher reacts faster, noisier. */
    private static final double ALPHA = 0.2;

    private final LongAdder successes = new LongAdder();
    private final LongAdder failures = new LongAdder();
    /** EWMA latency in micros, as a long so it can be updated atomically. */
    private final AtomicLong ewmaMicros = new AtomicLong();
    private final AtomicLong lastLatencyMicros = new AtomicLong();

    public void recordSuccess(long latencyMicros) {
        successes.increment();
        updateLatency(latencyMicros);
    }

    public void recordFailure(long latencyMicros) {
        failures.increment();
        // Failures still inform latency: a timeout is a very slow response, and
        // ignoring it would make a hanging endpoint look fast.
        if (latencyMicros > 0) updateLatency(latencyMicros);
    }

    private void updateLatency(long sampleMicros) {
        lastLatencyMicros.set(sampleMicros);
        // CAS loop rather than a lock: contention is brief and the update is
        // arithmetic, so retrying is cheaper than blocking.
        while (true) {
            long previous = ewmaMicros.get();
            long next = previous == 0
                    ? sampleMicros
                    : (long) (ALPHA * sampleMicros + (1 - ALPHA) * previous);
            if (ewmaMicros.compareAndSet(previous, next)) return;
        }
    }

    public double averageLatencyMillis() { return ewmaMicros.get() / 1000d; }
    public double lastLatencyMillis()    { return lastLatencyMicros.get() / 1000d; }
    public long successCount()           { return successes.sum(); }
    public long failureCount()           { return failures.sum(); }

    public double successRate() {
        long ok = successes.sum(), bad = failures.sum(), total = ok + bad;
        // Unproven endpoints are treated as healthy so a fresh process spreads
        // load instead of piling onto whichever endpoint answered first.
        return total == 0 ? 1d : (double) ok / total;
    }

    public double failureRate() { return 1d - successRate(); }
}
