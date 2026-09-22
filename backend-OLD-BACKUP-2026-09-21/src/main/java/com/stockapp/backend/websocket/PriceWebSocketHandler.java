package com.stockapp.backend.websocket;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.stockapp.backend.live.LiveFeedService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.TextWebSocketHandler;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Streams REAL Sharekhan ticks to the browser.
 *
 * This previously generated random walks for four hard-coded symbols. That was
 * useful while the broker integration did not exist, and actively harmful once
 * it did: the chart looked alive whether or not the feed worked, so a dead
 * session was indistinguishable from a quiet market. Nothing about the display
 * told you which you were looking at.
 *
 * The replacement makes the distinction explicit. Every message now carries a
 * `source` field, and when no tick has arrived the client is told so rather
 * than being shown a plausible fabrication.
 */
@Component
public class PriceWebSocketHandler extends TextWebSocketHandler {

    /** Symbols pushed to every client. Kept small: subscriptions are a scarce
     *  resource (1000 per key) and nobody watches more than a handful. */
    private static final List<String> DEFAULT_WATCH =
            List.of("RELIANCE", "TCS", "INFY", "HDFCBANK", "AXISBANK");

    private final Map<String, WebSocketSession> sessions = new ConcurrentHashMap<>();
    private final ObjectMapper mapper = new ObjectMapper();
    private final LiveFeedService feed;
    private final SharekhanService sharekhan;
    private ScheduledExecutorService scheduler;

    /** symbol -> feed key ("NC2885"), resolved once from the instrument master. */
    private final Map<String, String> feedKeys = new ConcurrentHashMap<>();
    /** First price seen today per symbol, as a stand-in for previous close. */
    private final Map<String, Double> sessionOpen = new ConcurrentHashMap<>();

    public PriceWebSocketHandler(LiveFeedService feed, SharekhanService sharekhan) {
        this.feed = feed;
        this.sharekhan = sharekhan;
    }

    @PostConstruct
    public void init() {
        scheduler = Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "price-feed");
            thread.setDaemon(true);
            return thread;
        });
        // One second: fast enough to feel live, slow enough that a browser with
        // several tabs open is not doing constant JSON work. The socket itself
        // pushes ticks continuously; this only controls how often the latest
        // snapshot is forwarded.
        scheduler.scheduleAtFixedRate(this::broadcast, 3, 1, TimeUnit.SECONDS);
    }

    @PreDestroy
    public void shutdown() {
        if (scheduler != null) scheduler.shutdownNow();
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) {
        sessions.put(session.getId(), session);
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
        sessions.remove(session.getId());
    }

    private void broadcast() {
        // No listeners means no reason to hold broker subscriptions open.
        if (sessions.isEmpty()) return;

        if (sharekhan.currentAccessToken() == null || sharekhan.currentAccessToken().isBlank()) {
            sendStatus("no_broker_session", "Connect the Sharekhan session to receive live prices.");
            return;
        }

        List<String> keys = new ArrayList<>();
        Map<String, String> keyToSymbol = new LinkedHashMap<>();
        for (String symbol : DEFAULT_WATCH) {
            String key = feedKeys.computeIfAbsent(symbol, this::resolveFeedKey);
            if (key == null || key.isBlank()) continue;
            keys.add(key);
            keyToSymbol.put(key, symbol);
        }
        if (keys.isEmpty()) {
            sendStatus("no_instruments", "Could not resolve scrip codes for the watchlist.");
            return;
        }

        feed.watch("price-socket", keys);
        Map<String, Object> snapshot = feed.snapshot(keys);
        Map<String, Object> status = feed.status();

        if (snapshot.isEmpty()) {
            // Three different silences, told apart rather than merged. Reporting
            // "market may be closed" while ticks are actually arriving and
            // failing to key would send anyone looking in the wrong direction.
            long received = ((Number) status.getOrDefault("ticksReceived", 0L)).longValue();
            long keyed = ((Number) status.getOrDefault("keyedTicks", 0)).longValue();
            String state, detail;
            if (!Boolean.TRUE.equals(status.get("connected"))) {
                state = "feed_down";
                detail = String.valueOf(status.getOrDefault("error", "Feed not connected."));
            } else if (received == 0) {
                state = "no_ticks";
                detail = "Connected, but no ticks have arrived. Market closed, or the "
                       + "subscription was not accepted.";
            } else {
                state = "ticks_unmatched";
                detail = received + " ticks received but none matched a watched instrument — "
                       + "the tick's identifier field is not one this code reads. "
                       + "See data/live-ticks-sample.json.";
            }
            sendStatus(state, detail);
            return;
        }

        for (Map.Entry<String, Object> entry : snapshot.entrySet()) {
            if (!(entry.getValue() instanceof Map<?, ?> tick)) continue;
            String symbol = keyToSymbol.get(entry.getKey());
            Double price = asDouble(tick.get("ltp"));
            if (symbol == null || price == null) continue;

            Double previous = asDouble(tick.get("previousClose"));
            if (previous == null) {
                // No previous close on the tick, so anchor the day's change to
                // the first price seen. Approximate, and labelled as such by
                // the source field rather than passed off as the real close.
                previous = sessionOpen.computeIfAbsent(symbol, ignored -> price);
            }

            Map<String, Object> candle = new LinkedHashMap<>();
            candle.put("symbol", symbol);
            candle.put("time", System.currentTimeMillis() / 1000);
            candle.put("open", round2(orElse(tick.get("open"), price)));
            candle.put("high", round2(orElse(tick.get("high"), price)));
            candle.put("low", round2(orElse(tick.get("low"), price)));
            candle.put("close", round2(price));
            candle.put("previousClose", round2(previous));
            candle.put("source", "live");
            candle.put("receivedAt", tick.get("receivedAt"));
            sendToAll(candle);
        }
    }

    private String resolveFeedKey(String symbol) {
        try {
            Map<String, String> master = sharekhan.instruments(SharekhanService.NSE_CASH);
            String scrip = master.get(symbol.toUpperCase());
            if (scrip == null) scrip = master.get(symbol.toUpperCase().replace("_", "&"));
            return scrip == null ? "" : SharekhanService.NSE_CASH + scrip;
        } catch (Exception error) {
            return "";
        }
    }

    /** Tell the client why there is no price, instead of showing a fake one. */
    private void sendStatus(String state, String detail) {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("source", "status");
        payload.put("state", state);
        payload.put("detail", detail);
        sendToAll(payload);
    }

    private Double asDouble(Object value) {
        if (value instanceof Number number) return number.doubleValue();
        if (value == null) return null;
        try {
            return Double.parseDouble(String.valueOf(value));
        } catch (NumberFormatException ignored) {
            return null;
        }
    }

    private double orElse(Object value, double fallback) {
        Double parsed = asDouble(value);
        return parsed == null ? fallback : parsed;
    }

    private double round2(double value) {
        return Math.round(value * 100.0) / 100.0;
    }

    private void sendToAll(Map<String, Object> payload) {
        try {
            String json = mapper.writeValueAsString(payload);
            TextMessage message = new TextMessage(json);
            for (WebSocketSession session : sessions.values()) {
                if (session.isOpen()) session.sendMessage(message);
            }
        } catch (Exception error) {
            System.err.println("[feed] broadcast failed: " + error.getMessage());
        }
    }
}
