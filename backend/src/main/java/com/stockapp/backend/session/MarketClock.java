package com.stockapp.backend.session;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.ZoneId;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * The single authority on whether the market is open.
 *
 * Everything else asks this rather than checking the time itself. Session hours
 * appear in the aggregator, the scheduler, the price feed and the model input
 * path; four copies of "is it after 09:15" drift the first time a half-day or a
 * holiday appears, and the drift is silent -- data simply stops or starts at the
 * wrong moment.
 *
 * Holidays live in a table rather than in code because the NSE calendar changes
 * every year and is not derivable. An empty table means "no holidays", which
 * degrades to treating a holiday as a quiet day -- wrong, but harmless: the
 * aggregator records no ticks and the reconciliation reports an empty session.
 */
@Service
public class MarketClock {

    public static final ZoneId IST = ZoneId.of("Asia/Kolkata");

    /** NSE continuous trading. Pre-open (09:00-09:15) is deliberately excluded:
     *  it is an auction, its prints are not continuous trades, and bars built
     *  from them do not resemble anything in the training data. */
    public static final LocalTime OPEN = LocalTime.of(9, 15);
    public static final LocalTime CLOSE = LocalTime.of(15, 30);
    /** Post-close housekeeping window; the session is "settled" after this. */
    public static final LocalTime SETTLED = LocalTime.of(15, 40);

    public enum State {
        BEFORE_OPEN,   // trading day, not yet 09:15
        OPEN,          // 09:15 - 15:30
        CLOSING,       // 15:30 - 15:40, bars finalising
        CLOSED,        // after 15:40 on a trading day
        HOLIDAY        // weekend or listed holiday
    }

    private final JdbcTemplate jdbc;
    private final Set<LocalDate> holidays = ConcurrentHashMap.newKeySet();
    private volatile LocalDate holidaysLoadedFor;

    public MarketClock(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    public LocalDateTime now() {
        return LocalDateTime.now(IST);
    }

    public State state() {
        return stateAt(now());
    }

    public State stateAt(LocalDateTime moment) {
        LocalDate day = moment.toLocalDate();
        if (!isTradingDay(day)) return State.HOLIDAY;
        LocalTime time = moment.toLocalTime();
        if (time.isBefore(OPEN)) return State.BEFORE_OPEN;
        if (time.isBefore(CLOSE)) return State.OPEN;
        if (time.isBefore(SETTLED)) return State.CLOSING;
        return State.CLOSED;
    }

    public boolean isOpen() {
        return state() == State.OPEN;
    }

    /** True when live prices are the right source; false means use stored bars. */
    public boolean useLiveData() {
        State current = state();
        return current == State.OPEN || current == State.CLOSING;
    }

    public boolean isTradingDay(LocalDate day) {
        if (day.getDayOfWeek() == DayOfWeek.SATURDAY || day.getDayOfWeek() == DayOfWeek.SUNDAY) {
            return false;
        }
        ensureHolidays(day);
        return !holidays.contains(day);
    }

    /**
     * The last bar boundary that has definitely CLOSED.
     *
     * The distinction that matters everywhere downstream: at 10:07 the
     * 10:00-10:15 bar is still forming. The model trained on completed bars, so
     * feeding it a partial one means the final candle is a different kind of
     * object from anything it has seen -- and nothing raises an error.
     */
    public LocalDateTime lastCompletedBar(int minutes) {
        LocalDateTime moment = now();
        LocalDateTime sessionOpen = moment.toLocalDate().atTime(OPEN);
        LocalDateTime reference = moment.toLocalTime().isAfter(CLOSE)
                ? moment.toLocalDate().atTime(CLOSE)
                : moment;
        if (reference.isBefore(sessionOpen)) return sessionOpen;
        long elapsed = java.time.Duration.between(sessionOpen, reference).toMinutes();
        return sessionOpen.plusMinutes((elapsed / minutes) * minutes);
    }

    /** Minutes of trading remaining today; 0 when closed. */
    public long minutesRemaining() {
        if (!useLiveData()) return 0;
        return Math.max(0, java.time.Duration.between(now().toLocalTime(), CLOSE).toMinutes());
    }

    // ------------------------------------------------------------- holidays

    private void ensureHolidays(LocalDate day) {
        // Reloaded once a day rather than per call: the table is tiny but this
        // is on the path of every tick.
        if (day.equals(holidaysLoadedFor)) return;
        synchronized (this) {
            if (day.equals(holidaysLoadedFor)) return;
            try {
                jdbc.execute("CREATE TABLE IF NOT EXISTS market_holiday ("
                        + "holiday_date DATE PRIMARY KEY,"
                        + "description VARCHAR(128)"
                        + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
                holidays.clear();
                for (Map<String, Object> row : jdbc.queryForList(
                        "SELECT holiday_date FROM market_holiday")) {
                    Object value = row.get("holiday_date");
                    if (value instanceof java.sql.Date date) holidays.add(date.toLocalDate());
                }
            } catch (Exception error) {
                // A database problem must not make the market look permanently
                // shut. Weekends still apply; a missed holiday costs an empty
                // session, which the reconciliation report will show.
                System.err.println("[clock] could not load holidays: " + error.getMessage());
            }
            holidaysLoadedFor = day;
        }
    }

    public Map<String, Object> describe() {
        LocalDateTime moment = now();
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("now", moment.toString());
        out.put("state", state().name());
        out.put("tradingDay", isTradingDay(moment.toLocalDate()));
        out.put("useLiveData", useLiveData());
        out.put("minutesRemaining", minutesRemaining());
        out.put("holidaysLoaded", holidays.size());
        return out;
    }
}
