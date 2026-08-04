package com.stockapp.backend.live;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Decides which Sharekhan session carries which instruments, and which serves
 * holdings versus positions.
 *
 * The constraint that shapes everything here: Sharekhan imposes no token or
 * call limit, but each API key allows only ~1000 live subscriptions. So the
 * scarce resource is SUBSCRIPTION SLOTS, not requests -- which is why this
 * splits by instrument count rather than by request rate.
 *
 * Intended split:
 *   key 1 -> NSE equities, indices, India VIX, MCX (oil, gold), currency
 *   key 2 -> BSE
 *   holdings -> key 1, positions -> key 2
 *
 * Every part of that is a PREFERENCE, not a rule. When one session is down or
 * full, the other takes its work. A split that cannot degrade is worse than no
 * split: it turns one broken key into a half-broken application.
 */
public final class FeedRouter {

    /** Sharekhan's documented per-key subscription ceiling. */
    public static final int SLOTS_PER_KEY = 1000;

    /**
     * Headroom kept free on each key.
     *
     * Filling to exactly 1000 leaves nothing for the instruments that arrive
     * when the user opens a new screen, and a rejected subscription is silent --
     * the price simply never updates. Reserving a margin makes that far less
     * likely than reclaiming the last 5% of capacity is worth.
     */
    private static final double SAFE_FILL = 0.95;

    public enum Session { PRIMARY, SECONDARY }

    /** Where a given exchange prefers to live. */
    public static Session preferredFor(String feedKey) {
        // Feed keys are exchange code + scrip code: "NC2885", "BC500325".
        return feedKey != null && feedKey.toUpperCase().startsWith("BC")
                ? Session.SECONDARY : Session.PRIMARY;
    }

    /**
     * Assign every requested instrument to a session.
     *
     * @param feedKeys          instruments wanted on screen
     * @param secondaryUsable   whether the second session is connected and healthy
     * @param primaryUsable     whether the first session is connected and healthy
     */
    public static Assignment assign(List<String> feedKeys, boolean primaryUsable, boolean secondaryUsable) {
        List<String> primary = new ArrayList<>();
        List<String> secondary = new ArrayList<>();
        List<String> dropped = new ArrayList<>();

        if (!primaryUsable && !secondaryUsable) {
            return new Assignment(List.of(), List.of(), List.copyOf(feedKeys),
                    "No session is connected.");
        }

        int cap = (int) (SLOTS_PER_KEY * SAFE_FILL);
        String note = null;

        for (String key : feedKeys) {
            if (key == null || key.isBlank()) continue;
            Session wanted = preferredFor(key);

            // Preferred session first, then the other, then drop. Order matters:
            // trying the preferred one first keeps the intended split whenever
            // it is possible, and only departs from it under pressure.
            boolean placed = false;
            for (Session candidate : order(wanted)) {
                if (candidate == Session.PRIMARY && primaryUsable && primary.size() < cap) {
                    primary.add(key); placed = true; break;
                }
                if (candidate == Session.SECONDARY && secondaryUsable && secondary.size() < cap) {
                    secondary.add(key); placed = true; break;
                }
            }
            if (!placed) dropped.add(key);
        }

        if (!dropped.isEmpty()) {
            note = dropped.size() + " instruments could not be subscribed: both sessions are at "
                 + "their subscription limit (" + SLOTS_PER_KEY + " per key). Watch fewer "
                 + "instruments, or add a third key.";
        } else if (!secondaryUsable && !secondary.isEmpty()) {
            note = "Second session unavailable; BSE instruments moved to the first key.";
        }
        return new Assignment(primary, secondary, dropped, note);
    }

    private static Session[] order(Session preferred) {
        return preferred == Session.PRIMARY
                ? new Session[]{Session.PRIMARY, Session.SECONDARY}
                : new Session[]{Session.SECONDARY, Session.PRIMARY};
    }

    /**
     * Which session should serve a REST call.
     *
     * Holdings and positions are split across the two keys so neither waits
     * behind the other. Unlike subscriptions this is not about capacity -- there
     * is no call limit -- it is about not serialising two independent screens
     * through one session.
     */
    public static Session forHoldings(boolean primaryUsable, boolean secondaryUsable) {
        if (primaryUsable) return Session.PRIMARY;
        if (secondaryUsable) return Session.SECONDARY;
        return null;
    }

    public static Session forPositions(boolean primaryUsable, boolean secondaryUsable) {
        if (secondaryUsable) return Session.SECONDARY;
        if (primaryUsable) return Session.PRIMARY;   // failover
        return null;
    }

    /**
     * @param note plain-language explanation when the assignment departed from
     *             the intended split, so a silent degradation is visible.
     */
    public record Assignment(List<String> primary, List<String> secondary,
                             List<String> dropped, String note) {

        public Map<String, Object> summary() {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("primary", primary.size());
            out.put("secondary", secondary.size());
            out.put("dropped", dropped.size());
            out.put("capacityPerKey", SLOTS_PER_KEY);
            if (note != null) out.put("note", note);
            return out;
        }
    }
}
