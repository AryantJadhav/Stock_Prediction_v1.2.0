package com.claudegw.metrics;

import com.claudegw.core.ApiEndpoint;

import java.util.ArrayList;
import java.util.List;

/**
 * An immutable point-in-time view of the whole gateway.
 *
 * A snapshot rather than live accessors: a dashboard reading counters one by
 * one across a mutating system produces figures that never existed together --
 * a success rate above 100%, or totals that do not sum. Capturing once gives an
 * internally consistent picture.
 */
public record MetricsSnapshot(
        String strategy,
        long totalRequests,
        long totalFailures,
        long totalRetries,
        double successRate,
        double requestsPerSecond,
        double averageLatencyMillis,
        long uptimeSeconds,
        List<EndpointMetrics> endpoints) {

    public record EndpointMetrics(
            String name,
            String circuitState,
            int activeRequests,
            int queueLength,
            long completed,
            long failed,
            long rejected,
            double successRate,
            double averageLatencyMillis,
            long totalTokens,
            double averageTokensPerRequest,
            long requestsUsedThisMinute,
            long requestLimit,
            long tokensUsedThisMinute,
            long tokenLimit,
            double rateLimitHeadroom,
            boolean available) { }

    public static MetricsSnapshot capture(List<ApiEndpoint> endpoints, String strategy,
                                          long totalRequests, long totalFailures,
                                          long totalRetries, long startedAtMillis) {
        List<EndpointMetrics> perEndpoint = new ArrayList<>(endpoints.size());
        double latencySum = 0;
        long completedSum = 0;

        for (ApiEndpoint endpoint : endpoints) {
            perEndpoint.add(new EndpointMetrics(
                    endpoint.name(),
                    endpoint.breaker().state().name(),
                    endpoint.activeRequests(),
                    endpoint.queueLength(),
                    endpoint.completedCount(),
                    endpoint.failedCount(),
                    endpoint.rejectedCount(),
                    endpoint.health().successRate(),
                    endpoint.health().averageLatencyMillis(),
                    endpoint.tokens().totalTokens(),
                    endpoint.tokens().averageTokens(),
                    endpoint.rateLimit().requestsUsedThisMinute(),
                    endpoint.rateLimit().requestLimit(),
                    endpoint.rateLimit().tokensUsedThisMinute(),
                    endpoint.rateLimit().tokenLimit(),
                    endpoint.rateLimit().headroom(),
                    endpoint.isAvailable(0)));
            // Latency weighted by completions, so a rarely used endpoint cannot
            // skew the system average.
            latencySum += endpoint.health().averageLatencyMillis() * endpoint.completedCount();
            completedSum += endpoint.completedCount();
        }

        long uptimeSeconds = Math.max(1, (System.currentTimeMillis() - startedAtMillis) / 1000);
        double successRate = totalRequests == 0 ? 1d
                : (double) (totalRequests - totalFailures) / totalRequests;

        return new MetricsSnapshot(strategy, totalRequests, totalFailures, totalRetries,
                successRate, (double) totalRequests / uptimeSeconds,
                completedSum == 0 ? 0d : latencySum / completedSum,
                uptimeSeconds, List.copyOf(perEndpoint));
    }

    /** Share of completed work per endpoint, for spotting an unbalanced split. */
    public String loadDistribution() {
        long total = endpoints.stream().mapToLong(EndpointMetrics::completed).sum();
        if (total == 0) return "no traffic yet";
        StringBuilder out = new StringBuilder();
        for (EndpointMetrics endpoint : endpoints) {
            if (out.length() > 0) out.append("  ");
            out.append(endpoint.name()).append(' ')
               .append(Math.round(100d * endpoint.completed() / total)).append('%');
        }
        return out.toString();
    }
}
