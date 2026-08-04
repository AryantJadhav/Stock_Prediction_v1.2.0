package com.claudegw.balance;

import com.claudegw.core.ApiEndpoint;

import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Chooses which endpoint serves a request.
 *
 * An interface with small implementations rather than one method full of
 * branches: strategies are the thing most likely to be tuned or replaced, and
 * separating them keeps that change away from the request path.
 *
 * Every strategy sees only endpoints that already passed availability checks,
 * so none of them needs to reason about health, breakers or rate limits.
 */
public interface LoadBalancer {

    /** @return the endpoint to use, or null when the candidate list is empty. */
    ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens);

    String name();

    static LoadBalancer of(Strategy strategy) {
        return switch (strategy) {
            case ROUND_ROBIN -> new RoundRobin();
            case WEIGHTED_ROUND_ROBIN -> new WeightedRoundRobin();
            case LEAST_CONNECTIONS -> new LeastConnections();
            case LEAST_LATENCY -> new LeastLatency();
            case ADAPTIVE -> new Adaptive();
        };
    }

    enum Strategy { ROUND_ROBIN, WEIGHTED_ROUND_ROBIN, LEAST_CONNECTIONS, LEAST_LATENCY, ADAPTIVE }

    /** Even rotation. Predictable, and the right default when keys are identical. */
    final class RoundRobin implements LoadBalancer {
        private final AtomicInteger cursor = new AtomicInteger();
        public ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens) {
            if (candidates.isEmpty()) return null;
            // Math.floorMod, not %: the counter eventually overflows to negative
            // and a plain modulo would throw on the resulting index.
            return candidates.get(Math.floorMod(cursor.getAndIncrement(), candidates.size()));
        }
        public String name() { return "round-robin"; }
    }

    /** Rotation biased by configured weight, for keys with different quotas. */
    final class WeightedRoundRobin implements LoadBalancer {
        private final AtomicInteger cursor = new AtomicInteger();
        public ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens) {
            if (candidates.isEmpty()) return null;
            int total = candidates.stream().mapToInt(e -> e.config().weight()).sum();
            int position = Math.floorMod(cursor.getAndIncrement(), Math.max(1, total));
            for (ApiEndpoint endpoint : candidates) {
                position -= endpoint.config().weight();
                if (position < 0) return endpoint;
            }
            return candidates.get(0);
        }
        public String name() { return "weighted-round-robin"; }
    }

    /** Fewest in-flight plus queued requests. Best when latency varies per call. */
    final class LeastConnections implements LoadBalancer {
        public ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens) {
            return candidates.stream().min(Comparator.comparingDouble(ApiEndpoint::loadFactor)).orElse(null);
        }
        public String name() { return "least-connections"; }
    }

    /** Lowest recent latency. Favours the faster key when one is degraded. */
    final class LeastLatency implements LoadBalancer {
        public ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens) {
            return candidates.stream()
                    .min(Comparator.comparingDouble(e -> e.health().averageLatencyMillis()))
                    .orElse(null);
        }
        public String name() { return "least-latency"; }
    }

    /**
     * Composite score over load, latency, success rate and remaining quota.
     *
     * The default. Single-signal strategies each have a failure mode: least
     * latency piles onto a fast endpoint until it saturates, least connections
     * ignores that one key is nearly rate-limited. Combining them means no
     * single signal can dominate.
     */
    final class Adaptive implements LoadBalancer {
        public ApiEndpoint choose(List<ApiEndpoint> candidates, long estimatedTokens) {
            return candidates.stream().max(Comparator.comparingDouble(Adaptive::score)).orElse(null);
        }

        private static double score(ApiEndpoint endpoint) {
            double load = 1d / (1d + endpoint.loadFactor());              // less load, better
            double latency = 1d / (1d + endpoint.health().averageLatencyMillis() / 1000d);
            double success = endpoint.health().successRate();
            double headroom = endpoint.rateLimit().headroom();
            // Weights: headroom and success dominate because running out of
            // quota or hitting a failing key costs a whole request, whereas
            // extra latency costs only milliseconds.
            return 0.25 * load + 0.20 * latency + 0.25 * success + 0.30 * headroom;
        }

        public String name() { return "adaptive"; }
    }
}
