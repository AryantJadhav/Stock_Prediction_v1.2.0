package com.claudegw.util;

import java.io.PrintStream;
import java.time.Instant;
import java.util.function.Consumer;

/**
 * One JSON object per request, on one line.
 *
 * A library must not impose a logging framework on its host, so this writes
 * plain JSON and lets the caller redirect it anywhere -- including into SLF4J,
 * by passing a consumer. Single-line JSON is what makes the output ingestible
 * by log tooling without a multi-line parser.
 */
public final class StructuredLog {

    private final Consumer<String> sink;
    private final boolean enabled;

    private StructuredLog(Consumer<String> sink, boolean enabled) {
        this.sink = sink;
        this.enabled = enabled;
    }

    public static StructuredLog toStdout() { return new StructuredLog(System.out::println, true); }
    public static StructuredLog to(PrintStream stream) { return new StructuredLog(stream::println, true); }
    public static StructuredLog to(Consumer<String> consumer) { return new StructuredLog(consumer, true); }
    /** For tests and latency-critical paths where logging is not wanted. */
    public static StructuredLog disabled() { return new StructuredLog(line -> { }, false); }

    public void request(String requestId, String endpoint, int status, long latencyMillis,
                        long queueMillis, long tokens, int attempt, String error) {
        if (!enabled) return;
        StringBuilder line = new StringBuilder(192);
        line.append('{')
            .append("\"ts\":\"").append(Instant.now()).append("\",")
            .append("\"requestId\":\"").append(escape(requestId)).append("\",")
            .append("\"endpoint\":\"").append(escape(endpoint)).append("\",")
            .append("\"status\":").append(status).append(',')
            .append("\"latencyMs\":").append(latencyMillis).append(',')
            .append("\"queueMs\":").append(queueMillis).append(',')
            .append("\"tokens\":").append(tokens).append(',')
            .append("\"attempt\":").append(attempt).append(',')
            .append("\"ok\":").append(error == null);
        if (error != null) line.append(",\"error\":\"").append(escape(error)).append('"');
        line.append('}');
        sink.accept(line.toString());
    }

    /**
     * Minimal JSON string escaping.
     *
     * Hand-rolled rather than pulling in a serialiser: this runs on every
     * request, and error messages are the only field likely to contain quotes
     * or newlines. Control characters are dropped rather than \\u-escaped, which
     * is enough for log text and avoids the cost of a full encoder.
     */
    private String escape(String value) {
        if (value == null) return "";
        StringBuilder out = new StringBuilder(value.length() + 8);
        for (int index = 0; index < value.length(); index++) {
            char character = value.charAt(index);
            switch (character) {
                case '"'  -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default   -> { if (character >= 0x20) out.append(character); }
            }
        }
        return out.toString();
    }
}
