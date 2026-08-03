package com.stockapp.backend.websocket;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.TextWebSocketHandler;

import jakarta.annotation.PostConstruct;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

@Component
public class PriceWebSocketHandler extends TextWebSocketHandler {

    private final Map<String, WebSocketSession> sessions = new ConcurrentHashMap<>();
    private final ObjectMapper mapper = new ObjectMapper();
    private final Random random = new Random();

    // Track last close price per symbol so ticks look continuous, not random noise
    private final Map<String, Double> lastPrice = new ConcurrentHashMap<>();
    private final String[] symbols = {"RELIANCE", "TCS", "INFY", "HDFCBANK"};

    @PostConstruct
    public void init() {
        lastPrice.put("RELIANCE", 2950.0);
        lastPrice.put("TCS", 3850.0);
        lastPrice.put("INFY", 1650.0);
        lastPrice.put("HDFCBANK", 1620.0);

        ScheduledExecutorService scheduler = Executors.newSingleThreadScheduledExecutor();
        scheduler.scheduleAtFixedRate(this::broadcastTick, 2, 1, TimeUnit.SECONDS);
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) {
        sessions.put(session.getId(), session);
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
        sessions.remove(session.getId());
    }

    private void broadcastTick() {
        for (String symbol : symbols) {
            double prevClose = lastPrice.get(symbol);
            double open = prevClose;
            double changePct = (random.nextDouble() - 0.5) * 0.01; // +/- 0.5%
            double close = open * (1 + changePct);
            double high = Math.max(open, close) * (1 + random.nextDouble() * 0.002);
            double low = Math.min(open, close) * (1 - random.nextDouble() * 0.002);
            lastPrice.put(symbol, close);

            Map<String, Object> candle = new LinkedHashMap<>();
            candle.put("symbol", symbol);
            candle.put("time", System.currentTimeMillis() / 1000);
            candle.put("open", round2(open));
            candle.put("high", round2(high));
            candle.put("low", round2(low));
            candle.put("close", round2(close));
            candle.put("previousClose", round2(prevClose));

            sendToAll(candle);
        }
    }

    private double round2(double val) {
        return Math.round(val * 100.0) / 100.0;
    }

    private void sendToAll(Map<String, Object> payload) {
        try {
            String json = mapper.writeValueAsString(payload);
            for (WebSocketSession session : sessions.values()) {
                if (session.isOpen()) {
                    session.sendMessage(new TextMessage(json));
                }
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}