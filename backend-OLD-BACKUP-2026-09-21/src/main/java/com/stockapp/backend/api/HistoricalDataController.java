package com.stockapp.backend.api;

import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.CrossOrigin;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

@RestController
@RequestMapping("/api/history")
@CrossOrigin(origins = "*")
public class HistoricalDataController {
    private static final Map<String, Double> BASE_PRICES = Map.of(
            "RELIANCE", 2950.0,
            "TCS", 3850.0,
            "INFY", 1650.0,
            "HDFCBANK", 1620.0
    );

    @GetMapping("/{symbol}")
    public HistoryResponse history(
            @PathVariable String symbol,
            @RequestParam(defaultValue = "1d") String interval,
            @RequestParam(defaultValue = "120") int limit) {
        String normalizedSymbol = symbol.toUpperCase(Locale.ROOT);
        if (!BASE_PRICES.containsKey(normalizedSymbol)) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "Unknown symbol: " + normalizedSymbol);
        }
        int safeLimit = Math.max(1, Math.min(limit, 500));
        long stepSeconds = intervalSeconds(interval);
        long end = Instant.now().getEpochSecond() / stepSeconds * stepSeconds;
        Random random = new Random(normalizedSymbol.hashCode() * 31L + interval.hashCode());
        double price = BASE_PRICES.get(normalizedSymbol) * (0.92 + random.nextDouble() * 0.08);
        List<Candle> candles = new ArrayList<>(safeLimit);
        for (int index = safeLimit - 1; index >= 0; index--) {
            double open = price;
            double close = open * (1 + (random.nextDouble() - 0.48) * 0.018);
            double high = Math.max(open, close) * (1 + random.nextDouble() * 0.006);
            double low = Math.min(open, close) * (1 - random.nextDouble() * 0.006);
            candles.add(new Candle(end - index * stepSeconds, round(open), round(high), round(low), round(close)));
            price = close;
        }
        return new HistoryResponse(normalizedSymbol, interval, candles);
    }

    private long intervalSeconds(String interval) {
        return switch (interval.toLowerCase(Locale.ROOT)) {
            case "1m" -> 60;
            case "5m" -> 300;
            case "15m" -> 900;
            case "1h" -> 3600;
            case "1d" -> 86400;
            default -> throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Unsupported interval: " + interval);
        };
    }

    private double round(double value) {
        return Math.round(value * 100.0) / 100.0;
    }

    public record HistoryResponse(String symbol, String interval, List<Candle> candles) { }
    public record Candle(long time, double open, double high, double low, double close) { }
}
