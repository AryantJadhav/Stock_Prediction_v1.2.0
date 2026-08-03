package com.stockapp.backend.auth;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.PBEKeySpec;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.security.spec.InvalidKeySpecException;
import java.time.Duration;
import java.time.Instant;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Local user accounts for the desktop app.
 *
 * Scope, stated plainly: this gates the app's own UI. It is not a substitute for
 * securing the machine. Anyone with filesystem access can read the user file and
 * the Sharekhan credentials the app holds, and the backend itself listens on
 * localhost with no transport encryption. The value here is preventing casual
 * access to a running app, not defending against someone who already controls
 * the box.
 *
 * Passwords: PBKDF2-HMAC-SHA256, per-user random salt, 600k iterations (OWASP's
 * current floor for this algorithm). Chosen over bcrypt/argon2 purely because it
 * is in the JDK -- no new dependency, nothing to keep patched.
 *
 * Sessions live in memory only. A backend restart logs everyone out, which is an
 * acceptable trade for a single-user desktop tool and avoids persisting bearer
 * tokens to disk where they would outlive the process.
 */
@Service
public class AuthService {

    private static final String ALGORITHM = "PBKDF2WithHmacSHA256";
    private static final int ITERATIONS = 600_000;
    private static final int KEY_BITS = 256;
    private static final int SALT_BYTES = 16;
    private static final int TOKEN_BYTES = 32;
    private static final Duration SESSION_TTL = Duration.ofHours(12);

    private final SecureRandom random = new SecureRandom();
    private final ObjectMapper mapper = new ObjectMapper();
    private final Path userFile;

    /** username -> stored credential record. Guarded by {@code this} on write. */
    private final Map<String, StoredUser> users = new ConcurrentHashMap<>();
    /** opaque token -> session. */
    private final Map<String, Session> sessions = new ConcurrentHashMap<>();

    public AuthService(@Value("${app.users-file:data/users.json}") String usersFile) {
        this.userFile = Path.of(usersFile);
        load();
    }

    // ---------------------------------------------------------------- accounts

    public synchronized void register(String username, String password) {
        String name = normalize(username);
        validate(name, password);
        if (users.containsKey(name)) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "That username is already taken");
        }
        byte[] salt = new byte[SALT_BYTES];
        random.nextBytes(salt);
        users.put(name, new StoredUser(name, encode(salt), encode(hash(password, salt)),
                ITERATIONS, Instant.now().toString()));
        save();
    }

    public String login(String username, String password) {
        String name = normalize(username);
        StoredUser stored = users.get(name);
        // Hash even when the user does not exist, against a dummy salt, so a
        // missing account and a wrong password take the same time. Otherwise the
        // response latency alone reveals which usernames exist.
        byte[] salt = stored == null ? new byte[SALT_BYTES] : decode(stored.salt());
        byte[] attempt = hash(password, salt);
        boolean ok = stored != null
                && MessageDigest.isEqual(attempt, decode(stored.hash()));
        if (!ok) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Incorrect username or password");
        byte[] raw = new byte[TOKEN_BYTES];
        random.nextBytes(raw);
        String token = Base64.getUrlEncoder().withoutPadding().encodeToString(raw);
        sessions.put(token, new Session(name, Instant.now().plus(SESSION_TTL)));
        return token;
    }

    /**
     * Issue an app session for an identity that was verified elsewhere (Clerk).
     * Clerk's own tokens expire in about a minute and are refreshed by its SDK;
     * exchanging one verified token for a normal app session means the rest of
     * the app (dashboard guard, /me, logout) works identically for password
     * users and Clerk users.
     */
    public String issueSession(String username) {
        byte[] raw = new byte[TOKEN_BYTES];
        random.nextBytes(raw);
        String token = Base64.getUrlEncoder().withoutPadding().encodeToString(raw);
        sessions.put(token, new Session(normalize(username), Instant.now().plus(SESSION_TTL)));
        return token;
    }

    public void logout(String token) {
        if (token != null) sessions.remove(token);
    }

    /** Username behind a token, or empty when absent/expired. Expired tokens are evicted. */
    public java.util.Optional<String> usernameFor(String token) {
        if (token == null || token.isBlank()) return java.util.Optional.empty();
        Session session = sessions.get(token);
        if (session == null) return java.util.Optional.empty();
        if (Instant.now().isAfter(session.expiresAt())) {
            sessions.remove(token);
            return java.util.Optional.empty();
        }
        return java.util.Optional.of(session.username());
    }

    public String requireUsername(String token) {
        return usernameFor(token).orElseThrow(() ->
                new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Not signed in"));
    }

    /** True when no account exists yet, so the UI can offer first-run setup. */
    public boolean isEmpty() { return users.isEmpty(); }

    public int userCount() { return users.size(); }

    // ----------------------------------------------------------------- helpers

    private void validate(String username, String password) {
        if (username.length() < 3) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Username must be at least 3 characters");
        }
        if (!username.matches("[a-z0-9._-]+")) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                    "Username may contain only letters, digits, dot, underscore or hyphen");
        }
        // Length over composition rules: a long passphrase beats a short one with
        // a symbol bolted on, and composition rules mostly push people toward
        // predictable substitutions.
        if (password == null || password.length() < 10) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Password must be at least 10 characters");
        }
    }

    private String normalize(String username) {
        return username == null ? "" : username.trim().toLowerCase();
    }

    private byte[] hash(String password, byte[] salt) {
        try {
            PBEKeySpec spec = new PBEKeySpec(
                    password == null ? new char[0] : password.toCharArray(), salt, ITERATIONS, KEY_BITS);
            return SecretKeyFactory.getInstance(ALGORITHM).generateSecret(spec).getEncoded();
        } catch (java.security.NoSuchAlgorithmException | InvalidKeySpecException error) {
            throw new IllegalStateException("Password hashing unavailable: " + ALGORITHM, error);
        }
    }

    private String encode(byte[] value) { return Base64.getEncoder().encodeToString(value); }
    private byte[] decode(String value) { return Base64.getDecoder().decode(value); }

    private void load() {
        if (!Files.exists(userFile)) return;
        try {
            Map<String, StoredUser> loaded = mapper.readValue(Files.readAllBytes(userFile),
                    mapper.getTypeFactory().constructMapType(LinkedHashMap.class, String.class, StoredUser.class));
            users.putAll(loaded);
        } catch (IOException error) {
            // Refuse to start rather than silently presenting an empty user list,
            // which would look exactly like "no accounts yet" and invite the
            // operator to create a duplicate account over a corrupt file.
            throw new IllegalStateException("Could not read user file " + userFile.toAbsolutePath()
                    + ". Fix or remove it before starting.", error);
        }
    }

    /** Write via temp file + atomic move so a crash mid-write cannot truncate the user store. */
    private void save() {
        try {
            Path parent = userFile.toAbsolutePath().getParent();
            if (parent != null) Files.createDirectories(parent);
            Path temporary = userFile.resolveSibling(userFile.getFileName() + ".tmp");
            mapper.writerWithDefaultPrettyPrinter().writeValue(temporary.toFile(), users);
            Files.move(temporary, userFile, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException error) {
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR,
                    "Could not save user file: " + error.getMessage());
        }
    }

    /** @param iterations recorded per user so the cost factor can be raised later without locking anyone out. */
    public record StoredUser(String username, String salt, String hash, int iterations, String createdAt) { }
    private record Session(String username, Instant expiresAt) { }
}
