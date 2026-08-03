package com.stockapp.backend.storage;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.Base64;

/**
 * Encrypts broker secrets before they are stored off-machine.
 *
 * Threat this addresses: Supabase holds the rows, so anyone who obtains the
 * database contents -- a leaked service key, a backup, a support incident --
 * would otherwise read a Sharekhan secret key capable of placing real trades.
 * Encrypting here means Supabase only ever sees ciphertext, and the key that
 * opens it never leaves this machine.
 *
 * What it does NOT address: someone who can read this process's environment can
 * also decrypt. That is the deliberate trade for unattended startup; the
 * alternative is prompting for a passphrase on every restart.
 *
 * AES-256-GCM: authenticated encryption, so tampering with stored ciphertext is
 * detected rather than silently decrypting to garbage. A fresh random IV per
 * encryption is prepended to the output -- reusing an IV under GCM is
 * catastrophic, so it is never derived or cached.
 */
@Service
public class CredentialCipher {

    private static final String TRANSFORMATION = "AES/GCM/NoPadding";
    private static final int IV_BYTES = 12;      // 96-bit IV, the GCM standard
    private static final int TAG_BITS = 128;
    private static final int KEY_BYTES = 32;     // AES-256

    private final SecureRandom random = new SecureRandom();
    private final SecretKeySpec key;

    public CredentialCipher(@Value("${app.encryption-key:}") String configuredKey) {
        this.key = parse(configuredKey);
    }

    /** False when no key is configured; endpoints use this to fail with advice rather than a stack trace. */
    public boolean isConfigured() { return key != null; }

    public String encrypt(String plaintext) {
        if (plaintext == null) return null;
        requireKey();
        try {
            byte[] iv = new byte[IV_BYTES];
            random.nextBytes(iv);
            Cipher cipher = Cipher.getInstance(TRANSFORMATION);
            cipher.init(Cipher.ENCRYPT_MODE, key, new GCMParameterSpec(TAG_BITS, iv));
            byte[] encrypted = cipher.doFinal(plaintext.getBytes(StandardCharsets.UTF_8));
            byte[] combined = new byte[iv.length + encrypted.length];
            System.arraycopy(iv, 0, combined, 0, iv.length);
            System.arraycopy(encrypted, 0, combined, iv.length, encrypted.length);
            return Base64.getEncoder().encodeToString(combined);
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR,
                    "Could not encrypt credential: " + error.getMessage());
        }
    }

    public String decrypt(String ciphertext) {
        if (ciphertext == null || ciphertext.isBlank()) return null;
        requireKey();
        try {
            byte[] combined = Base64.getDecoder().decode(ciphertext);
            if (combined.length <= IV_BYTES) throw new IllegalArgumentException("ciphertext too short");
            byte[] iv = new byte[IV_BYTES];
            System.arraycopy(combined, 0, iv, 0, IV_BYTES);
            Cipher cipher = Cipher.getInstance(TRANSFORMATION);
            cipher.init(Cipher.DECRYPT_MODE, key, new GCMParameterSpec(TAG_BITS, iv));
            return new String(cipher.doFinal(combined, IV_BYTES, combined.length - IV_BYTES),
                    StandardCharsets.UTF_8);
        } catch (Exception error) {
            // Most often a changed/rotated key, which is worth saying plainly --
            // the stored data is not corrupt, it just cannot be opened any more.
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR,
                    "Could not decrypt stored credential. If APP_ENCRYPTION_KEY changed, "
                  + "previously saved credentials must be re-entered.");
        }
    }

    private void requireKey() {
        if (key == null) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                    "APP_ENCRYPTION_KEY is not set, so broker credentials cannot be stored. "
                  + "Generate one with: " + generateKeyHint());
        }
    }

    /**
     * A bad key disables credential storage; it does not stop the application.
     *
     * Throwing here would abort bean creation and take the whole backend down,
     * which is a wildly disproportionate response to a mistyped optional setting
     * -- and it stops the user from even reaching the UI that would explain the
     * problem. The warning names the exact fix instead.
     */
    private SecretKeySpec parse(String configured) {
        if (configured == null || configured.isBlank()) return null;
        byte[] raw;
        try {
            raw = Base64.getDecoder().decode(configured.trim());
        } catch (IllegalArgumentException error) {
            System.err.println("[credentials] APP_ENCRYPTION_KEY is not valid base64, so saving broker "
                    + "credentials is disabled. Generate one with: " + generateKeyHint());
            return null;
        }
        if (raw.length != KEY_BYTES) {
            System.err.println("[credentials] APP_ENCRYPTION_KEY decodes to " + raw.length + " bytes, "
                    + "expected " + KEY_BYTES + ", so saving broker credentials is disabled. "
                    + "Generate one with: " + generateKeyHint());
            return null;
        }
        return new SecretKeySpec(raw, "AES");
    }

    /** A ready-to-run one-liner beats telling someone to "provide a 256-bit key". */
    public static String generateKeyHint() {
        return "powershell -Command \"[Convert]::ToBase64String((1..32|%{Get-Random -Max 256}))\"";
    }

    /** Convenience for generating a key programmatically (used by tests/tools, not the request path). */
    public static String newKey() {
        try {
            KeyGenerator generator = KeyGenerator.getInstance("AES");
            generator.init(KEY_BYTES * 8);
            return Base64.getEncoder().encodeToString(generator.generateKey().getEncoded());
        } catch (Exception error) {
            throw new IllegalStateException("AES key generation unavailable", error);
        }
    }
}
