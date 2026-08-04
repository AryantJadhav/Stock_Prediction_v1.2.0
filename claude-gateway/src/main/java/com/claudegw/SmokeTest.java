package com.claudegw;

import com.claudegw.balance.LoadBalancer;
import com.claudegw.config.EndpointConfig;
import com.claudegw.metrics.MetricsSnapshot;
import com.claudegw.model.Messages;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/**
 * First real call through the gateway, plus a small concurrent burst.
 *
 * Exists because nothing here has ever touched the live API. Compiling proves
 * the types line up; it proves nothing about auth headers, the response shape,
 * or whether load actually splits. This answers all three in about ten seconds.
 *
 * Run:
 *   set CLAUDE_KEY_1=sk-ant-...
 *   set CLAUDE_KEY_2=sk-ant-...
 *   mvn -q exec:java -Dexec.mainClass=com.claudegw.SmokeTest
 */
public final class SmokeTest {

    public static void main(String[] args) throws Exception {
        String key1 = System.getenv("CLAUDE_KEY_1");
        String key2 = System.getenv("CLAUDE_KEY_2");
        if (key1 == null || key1.isBlank()) {
            System.err.println("CLAUDE_KEY_1 is not set.");
            return;
        }
        // A second key is optional: with one key the gateway still works, it
        // simply has nothing to fail over to. Better to run the test than to
        // refuse because only one key is configured.
        if (key2 == null || key2.isBlank()) {
            System.out.println("CLAUDE_KEY_2 not set - running with one endpoint, no failover.");
            key2 = null;
        }

        String model = System.getenv().getOrDefault("CLAUDE_MODEL", "claude-opus-5");

        ClaudeGateway.Builder builder = ClaudeGateway.builder()
                .endpoint(EndpointConfig.of("api-1", key1, model))
                .strategy(LoadBalancer.Strategy.ADAPTIVE);
        if (key2 != null) builder.endpoint(EndpointConfig.of("api-2", key2, model));

        try (ClaudeGateway gateway = builder.build()) {

            // ---- 1. one request, to prove the basics -----------------------
            System.out.println("\n[1] Single request");
            try {
                Messages.Response response = gateway.complete("Reply with exactly: OK").join();
                System.out.println("    served by : " + response.endpoint());
                System.out.println("    text      : " + response.text().strip());
                System.out.println("    tokens    : " + response.inputTokens() + " in / "
                        + response.outputTokens() + " out");
                System.out.println("    latency   : " + response.latencyMillis() + " ms");
            } catch (Exception error) {
                // Printed rather than thrown: the cause is the whole point of
                // running this, and a stack trace buries it.
                System.out.println("    FAILED: " + rootCause(error));
                System.out.println("    (auth, model name, and network are the usual causes)");
                return;
            }

            // ---- 2. concurrent burst, to prove load actually splits --------
            int burst = 8;
            System.out.println("\n[2] " + burst + " concurrent requests");
            List<CompletableFuture<Messages.Response>> futures = new ArrayList<>();
            long startedAt = System.currentTimeMillis();
            for (int index = 0; index < burst; index++) {
                futures.add(gateway.complete("Reply with exactly: " + index));
            }
            int ok = 0, bad = 0;
            for (CompletableFuture<Messages.Response> future : futures) {
                try { future.join(); ok++; } catch (Exception error) { bad++; }
            }
            System.out.println("    succeeded : " + ok + " / " + burst
                    + (bad > 0 ? "  (" + bad + " failed)" : ""));
            System.out.println("    wall time : " + (System.currentTimeMillis() - startedAt) + " ms");

            // ---- 3. metrics ------------------------------------------------
            System.out.println("\n[3] Metrics");
            MetricsSnapshot metrics = gateway.metrics();
            System.out.println("    strategy    : " + metrics.strategy());
            System.out.println("    requests    : " + metrics.totalRequests()
                    + "  failures " + metrics.totalFailures()
                    + "  retries " + metrics.totalRetries());
            System.out.printf ("    success     : %.1f%%%n", metrics.successRate() * 100);
            System.out.printf ("    avg latency : %.0f ms%n", metrics.averageLatencyMillis());
            System.out.println("    split       : " + metrics.loadDistribution());
            for (MetricsSnapshot.EndpointMetrics endpoint : metrics.endpoints()) {
                System.out.printf("      %-6s circuit=%-9s done=%-4d failed=%-3d tokens=%-7d headroom=%.2f%n",
                        endpoint.name(), endpoint.circuitState(), endpoint.completed(),
                        endpoint.failed(), endpoint.totalTokens(), endpoint.rateLimitHeadroom());
            }

            if (key2 != null && metrics.endpoints().size() == 2) {
                long served1 = metrics.endpoints().get(0).completed();
                long served2 = metrics.endpoints().get(1).completed();
                System.out.println(served1 > 0 && served2 > 0
                        ? "\n    Both keys served traffic - load balancing works."
                        : "\n    WARNING: only one key served traffic. With a burst this small that "
                        + "can be normal, but check the other key's circuit state above.");
            }
        }
    }

    private static String rootCause(Throwable error) {
        Throwable cause = error;
        while (cause.getCause() != null && cause.getCause() != cause) cause = cause.getCause();
        return cause.getMessage() == null ? cause.toString() : cause.getMessage();
    }
}
