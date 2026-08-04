package com.claudegw.model;

import java.util.List;
import java.util.Map;

/** Request and response models for the Messages API. */
public final class Messages {

    private Messages() { }

    public record Message(String role, String content) {
        public static Message user(String text)      { return new Message("user", text); }
        public static Message assistant(String text) { return new Message("assistant", text); }
    }

    /**
     * A request, independent of which endpoint serves it.
     *
     * The model is deliberately NOT part of this: it belongs to the endpoint
     * config, so the same request can be served by either key even if they are
     * pinned to different model versions.
     */
    public record Request(List<Message> messages, String system, int maxTokens,
                          Double temperature, Map<String, Object> extra) {

        public static Request of(String prompt) {
            return new Request(List.of(Message.user(prompt)), null, 1024, null, Map.of());
        }

        public Request withSystem(String system) {
            return new Request(messages, system, maxTokens, temperature, extra);
        }

        public Request withMaxTokens(int maxTokens) {
            return new Request(messages, system, maxTokens, temperature, extra);
        }

        public Request withTemperature(double temperature) {
            return new Request(messages, system, maxTokens, temperature, extra);
        }

        /** Rough character count, for the pre-flight token estimate. */
        public String flattenedText() {
            StringBuilder text = new StringBuilder();
            if (system != null) text.append(system);
            for (Message message : messages) text.append(message.content());
            return text.toString();
        }
    }

    /**
     * @param endpoint which key served it -- returned so callers can attribute
     *                 cost and latency without consulting the metrics snapshot
     * @param attempts total tries including the successful one
     */
    public record Response(String requestId, String endpoint, String text, String stopReason,
                           long inputTokens, long outputTokens, int statusCode,
                           long latencyMillis, long queueMillis, int attempts,
                           String rawJson) {

        public long totalTokens() { return inputTokens + outputTokens; }
    }

    /** Thrown when every endpoint has been tried and none could serve the request. */
    public static final class GatewayException extends RuntimeException {
        private final int statusCode;

        public GatewayException(String message, int statusCode, Throwable cause) {
            super(message, cause);
            this.statusCode = statusCode;
        }

        public int statusCode() { return statusCode; }
    }
}
