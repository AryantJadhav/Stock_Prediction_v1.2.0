# Claude Gateway

Embedded Java library that load-balances across two or more Claude API keys.
No server, no Spring, no reactive stack — one JAR your code calls directly.

## Usage

```java
ClaudeGateway gateway = ClaudeGateway.builder()
        .endpoint(EndpointConfig.of("api-1", System.getenv("CLAUDE_KEY_1"), "claude-opus-5"))
        .endpoint(EndpointConfig.of("api-2", System.getenv("CLAUDE_KEY_2"), "claude-opus-5"))
        .strategy(LoadBalancer.Strategy.ADAPTIVE)
        .maxAttempts(3)
        .build();

Messages.Response answer = gateway.complete("Summarise this filing.").join();
System.out.println(answer.text() + "  [" + answer.endpoint() + ", " + answer.latencyMillis() + "ms]");

gateway.close();   // on shutdown
```

Build and install:

```bash
cd claude-gateway
mvn clean install
```

Then depend on it:

```xml
<dependency>
    <groupId>com.claudegw</groupId>
    <artifactId>claude-gateway</artifactId>
    <version>1.0.0</version>
</dependency>
```

## Structure

```
com.claudegw
├── ClaudeGateway            facade: routing, failover, retry — the only entry point
├── config/EndpointConfig    immutable per-key configuration
├── core/
│   ├── ApiEndpoint          one API key: HTTP client, pool, permits, metrics
│   ├── TokenGenerator       request ids, token accounting, rolling average
│   ├── RateLimitTracker     local sliding window + provider headers
│   ├── CircuitBreaker       CLOSED / OPEN / HALF_OPEN, lock-free
│   └── HealthMonitor        EWMA latency, success rate
├── balance/LoadBalancer     5 strategies behind one interface
├── metrics/MetricsSnapshot  consistent point-in-time view
├── model/Messages           request/response records
└── util/StructuredLog       one JSON line per request
```

## Design decisions worth knowing

**Nothing mutable is shared between endpoints.** Each has its own `HttpClient`
(and therefore its own connection pool), token generator, rate tracker, breaker
and semaphore. That isolation is what makes failover meaningful — a saturated or
broken key cannot degrade the other.

**Virtual threads instead of a reactive stack.** Java 21 makes blocking cheap, so
the code reads linearly while still scaling to thousands of concurrent requests.
`HttpClient` gives HTTP/2 multiplexing and connection reuse without a pooling
layer.

**Failover before retry.** A retry goes to an endpoint that has *not* been tried.
Retrying the key that just failed is nearly always wasted time — the whole value
of two keys is that the second attempt goes somewhere else.

**Only transient failures retry.** 429, 5xx and transport errors retry; other 4xx
do not. A malformed request or invalid key fails identically on the other key, so
retrying burns quota and delays the error the caller needs to see.

**Backoff has full jitter.** More important than the exponent: without jitter,
every caller that hit the same 429 retries at the same instant and recreates the
overload they were backing off from.

**Rate limits are tracked locally *and* from headers.** Reacting only to 429s
means every shift of traffic costs a failed request first. The local sliding
window steers traffic away before the provider starts rejecting; provider
headers override it whenever present.

**Latency is an EWMA, not a mean.** A lifetime mean stops responding to change
within minutes — an endpoint that degrades would keep a healthy-looking average
exactly when routing needs to react.

**Health and circuit breaking are separate.** Health measures; the breaker
decides. A slow-but-working endpoint gets de-prioritised without being taken out
of service.

## Strategies

| Strategy | Use when |
|---|---|
| `ROUND_ROBIN` | keys are identical; predictable and cheapest |
| `WEIGHTED_ROUND_ROBIN` | keys have different quotas — set `weight` |
| `LEAST_CONNECTIONS` | request latency varies a lot |
| `LEAST_LATENCY` | one key is consistently faster |
| `ADAPTIVE` (default) | general use — combines load, latency, success rate, quota headroom |

`ADAPTIVE` is the default because every single-signal strategy has a failure
mode: least-latency piles onto a fast endpoint until it saturates; least-
connections ignores that one key is nearly rate-limited.

## Not yet built

Stated plainly rather than left to be discovered:

- **No streaming.** `/v1/messages` non-streaming only; SSE would need a different
  body handler and a chunk-aware token counter.
- **Token estimates are approximate.** ~3.5 chars/token, biased high. Real
  tokenisation needs the model vocabulary. Actual usage from the response
  corrects the running totals, so only the pre-flight reservation is affected.
- **No persistence.** Metrics and breaker state are in memory and reset on
  restart.
- **Untested against the live API.** The code compiles and the logic is
  unit-testable, but no request has been sent through it. Treat the first run as
  a smoke test.

## Testing strategy

**Unit** — `CircuitBreaker` transitions (closed→open→half-open→closed, and
half-open failure reopening); `RateLimitTracker` window rollover and header
override; `LoadBalancer` selection given fabricated endpoint states;
`TokenGenerator` concurrent accounting.

**Integration** — point `baseUrl` at a local stub returning scripted 200/429/500
sequences, then assert: failover moves traffic on 429, a 400 is *not* retried,
the breaker opens after the configured failures and closes after cooldown, and
load distribution matches the strategy under concurrent load.
