package com.stockapp.backend.ingest;

import com.stockapp.backend.sharekhan.SharekhanService;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * Works out which interval string Sharekhan actually accepts, and remembers it.
 *
 * Why this exists: Sharekhan's SDK documents exactly one interval value
 * ("daily") and says nothing about intraday. Rather than hard-code a guess that
 * silently returns nothing -- or make someone re-discover it by hand every time
 * the API changes -- the app probes a list of candidates against one known
 * instrument, keeps whichever returns usable minute bars, and stores it.
 *
 * The result is persisted in app_settings so it survives restarts and is only
 * re-probed when explicitly asked for, keeping the daily download a single
 * button press.
 */
@Service
public class IntervalProbe {

    /**
     * Candidate chart periods.
     *
     * Sharekhan publishes no list, and the endpoint rejects unknown values with
     * HTTP 400 "Invalid Chart Period" -- which at least makes probing cheap and
     * unambiguous. These cover the spellings used across Indian broker APIs
     * (Kite, Upstox, Angel One) plus the plain-word forms Sharekhan's own
     * "daily" example suggests it prefers.
     */
    private static final List<String> CANDIDATES = List.of(
            "1minute", "minute", "1min", "1m", "one_minute", "oneminute",
            "intraday", "1", "60", "1MIN", "1MINUTE", "MINUTE", "I1", "5minute", "5min");

    /**
     * Known-good value from Sharekhan's own SDK example. Probed first as a
     * control: if even this fails, the problem is the session or entitlement,
     * not the interval spelling, and reporting "no valid interval" would send
     * the user hunting in the wrong place entirely.
     */
    private static final String CONTROL = "daily";

    /** Reference instrument for probing: RELIANCE on NSE cash, always liquid. */
    private static final String PROBE_SCRIP = "2885";

    private static final String SETTING_KEY = "sharekhan.minute.interval";

    private final SharekhanService sharekhan;
    private final JdbcTemplate jdbc;

    public IntervalProbe(SharekhanService sharekhan, JdbcTemplate jdbc) {
        this.sharekhan = sharekhan;
        this.jdbc = jdbc;
    }

    private void ensureTable() {
        jdbc.execute("CREATE TABLE IF NOT EXISTS app_settings ("
                + "setting_key VARCHAR(64) PRIMARY KEY,"
                + "setting_value VARCHAR(255),"
                + "updated_at DATETIME"
                + ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4");
    }

    /** The remembered interval, if one has been established. */
    public Optional<String> stored() {
        try {
            ensureTable();
            List<String> found = jdbc.queryForList(
                    "SELECT setting_value FROM app_settings WHERE setting_key = ?",
                    String.class, SETTING_KEY);
            return found.isEmpty() || found.get(0) == null || found.get(0).isBlank()
                    ? Optional.empty() : Optional.of(found.get(0));
        } catch (Exception error) {
            return Optional.empty();
        }
    }

    private void remember(String interval) {
        ensureTable();
        jdbc.update("INSERT INTO app_settings (setting_key, setting_value, updated_at) VALUES (?, ?, ?) "
                  + "ON DUPLICATE KEY UPDATE setting_value = VALUES(setting_value), updated_at = VALUES(updated_at)",
                SETTING_KEY, interval, java.sql.Timestamp.from(Instant.now()));
    }

    /**
     * Try each candidate and keep the first that returns bars with a real time
     * of day.
     *
     * The test is intraday-ness, NOT bar count. An earlier version required a
     * candidate to return MORE bars than 'daily', reasoning that minute data
     * must be denser. That is backwards for this API: 'daily' serves the full
     * history since inception (thousands of bars) while intraday serves only a
     * trailing window (hundreds). The rule threw away '1minute' even though it
     * was returning perfectly good minute data. Timestamps are decisive
     * instead -- daily bars all carry 00:00:00, minute bars do not.
     */
    public ProbeResult probe() {
        List<Attempt> attempts = new ArrayList<>();

        // Control first: establishes whether the connection works at all.
        HistoricalIngestService.Sample control = new HistoricalIngestService.Sample(0, false, null, null);
        try {
            control = HistoricalIngestService.sample(
                    sharekhan.historical(SharekhanService.NSE_CASH, PROBE_SCRIP, CONTROL));
            attempts.add(Attempt.of(CONTROL, control, null));
        } catch (Exception error) {
            attempts.add(new Attempt(CONTROL, 0, false, null, null, error.getMessage()));
        }
        if (control.bars() == 0) {
            return new ProbeResult(null, attempts,
                    "Even 'daily' returned nothing, so this is not about the interval value. "
                  + "Check that the Sharekhan session is live and that the account has historical "
                  + "data access.");
        }

        String chosen = null;
        for (String candidate : CANDIDATES) {
            try {
                var payload = sharekhan.historical(SharekhanService.NSE_CASH, PROBE_SCRIP, candidate);
                HistoricalIngestService.Sample found = HistoricalIngestService.sample(payload);
                attempts.add(Attempt.of(candidate, found, null));
                if (chosen == null && found.bars() > 0 && found.intraday()) chosen = candidate;
            } catch (Exception error) {
                attempts.add(new Attempt(candidate, 0, false, null, null, error.getMessage()));
            }
            if (chosen != null) break;
        }
        if (chosen != null) {
            try {
                remember(chosen);
            } catch (Exception error) {
                return new ProbeResult(chosen, attempts,
                        "Found '" + chosen + "' but could not save it: " + error.getMessage());
            }
            return new ProbeResult(chosen, attempts, null);
        }
        return new ProbeResult(null, attempts,
                "'daily' works (" + control.bars() + " bars) but no candidate returned bars with a "
              + "time of day, so nothing here is truly intraday. Either this account has no intraday "
              + "entitlement, or Sharekhan uses a spelling not in the candidate list. The attempt "
              + "list shows exactly what each returned.");
    }

    /**
     * @param bars     parsable bars; 0 means the response was unusable
     * @param intraday bars carry a real time of day -- the deciding property
     * @param first    earliest stamp returned, so the covered window is visible
     */
    public record Attempt(String interval, int bars, boolean intraday,
                          String first, String last, String error) {
        static Attempt of(String interval, HistoricalIngestService.Sample sample, String error) {
            return new Attempt(interval, sample.bars(), sample.intraday(),
                    sample.first(), sample.last(), error);
        }
    }
    public record ProbeResult(String chosen, List<Attempt> attempts, String warning) { }
}
