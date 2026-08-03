package com.stockapp.backend.storage;

import com.fasterxml.jackson.databind.JsonNode;
import org.springframework.stereotype.Service;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Mirrors Clerk users into Supabase.
 *
 * Clerk remains the authority on identity -- passwords, verification and the
 * user id all live there. This table exists so the application's own data
 * (broker credentials, and later watchlists or predictions) has something local
 * to join against, and so the operator can see who has used the app without
 * opening the Clerk dashboard.
 *
 * Only non-sensitive profile fields are copied. No password material exists on
 * this side to copy even if it were wanted.
 */
@Service
public class UserDirectory {

    private static final String TABLE = "app_users";

    private final SupabaseClient supabase;

    public UserDirectory(SupabaseClient supabase) { this.supabase = supabase; }

    /**
     * Record a sign-in. Never throws: a failure to write an analytics-grade row
     * must not prevent someone logging in, so problems are logged and swallowed.
     *
     * first_seen_at is deliberately omitted on update -- the column default
     * populates it on insert, and leaving it out of the upsert payload means a
     * later sign-in cannot overwrite the original value.
     */
    public void recordSignIn(String clerkUserId, String displayName, String email) {
        if (clerkUserId == null || clerkUserId.isBlank() || !supabase.isConfigured()) return;
        try {
            JsonNode existing = supabase.selectOne(TABLE, "clerk_user_id", clerkUserId);
            int count = existing == null ? 1 : existing.path("sign_in_count").asInt(0) + 1;

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("clerk_user_id", clerkUserId);
            if (displayName != null && !displayName.isBlank()) row.put("display_name", displayName.trim());
            if (email != null && !email.isBlank()) row.put("email", email.trim());
            row.put("last_seen_at", Instant.now().toString());
            row.put("sign_in_count", count);
            supabase.upsert(TABLE, row);
        } catch (Exception error) {
            System.err.println("[users] Could not record sign-in for " + clerkUserId
                    + ": " + error.getMessage());
        }
    }
}
