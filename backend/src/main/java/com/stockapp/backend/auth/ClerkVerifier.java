package com.stockapp.backend.auth;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import java.math.BigInteger;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.security.KeyFactory;
import java.security.Signature;
import java.security.interfaces.RSAPublicKey;
import java.security.spec.RSAPublicKeySpec;
import java.time.Duration;
import java.time.Instant;
import java.util.Base64;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Verifies Clerk session JWTs without adding a JWT library.
 *
 * Clerk signs session tokens with RS256 and publishes its public keys at the
 * standard JWKS endpoint of the instance domain. Verification is therefore
 * plain JDK crypto: decode the JWK's modulus/exponent into an RSAPublicKey,
 * check the RS256 signature over "header.payload", then validate the exp/nbf
 * window and the issuer. Doing this by hand (~100 lines) was chosen over
 * pulling in Spring Security's resource-server stack, which would default to
 * locking down every existing endpoint (sharekhan, websocket) and need its own
 * configuration to unwind.
 *
 * Keys are cached by key id. An unknown kid triggers one JWKS refetch -- that is
 * how Clerk key rotation is picked up -- and a kid that is still unknown after
 * refetch is rejected.
 */
@Service
public class ClerkVerifier {

    private final ObjectMapper mapper = new ObjectMapper();
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10)).build();
    private final Map<String, RSAPublicKey> keys = new ConcurrentHashMap<>();
    private final String issuer;

    public ClerkVerifier(@Value("${clerk.issuer}") String issuer) {
        // Normalised without trailing slash so equals() on the iss claim works.
        this.issuer = issuer.endsWith("/") ? issuer.substring(0, issuer.length() - 1) : issuer;
    }

    /** Verifies signature, expiry and issuer; returns the claims on success. */
    public JsonNode verify(String jwt) {
        String[] parts = jwt == null ? new String[0] : jwt.split("\\.");
        if (parts.length != 3) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Malformed session token");
        }
        JsonNode header = json(decode(parts[0]));
        JsonNode claims = json(decode(parts[1]));

        if (!"RS256".equals(header.path("alg").asText())) {
            // Refusing other algs closes the classic alg-substitution attacks
            // ("none", or HS256 keyed with the public key).
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Unexpected token algorithm");
        }
        String kid = header.path("kid").asText("");
        RSAPublicKey key = keyFor(kid);
        if (!signatureValid(parts[0] + "." + parts[1], parts[2], key)) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid token signature");
        }

        long now = Instant.now().getEpochSecond();
        // Clerk session tokens are short-lived (about a minute) and refreshed by
        // the SDK; a 5s skew allowance covers clock drift without meaningfully
        // widening the window.
        if (claims.has("exp") && now > claims.get("exp").asLong() + 5) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Session token expired");
        }
        if (claims.has("nbf") && now < claims.get("nbf").asLong() - 5) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Session token not yet valid");
        }
        if (!issuer.equals(claims.path("iss").asText(""))) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,
                    "Token issued by a different Clerk instance");
        }
        return claims;
    }

    private RSAPublicKey keyFor(String kid) {
        RSAPublicKey key = keys.get(kid);
        if (key == null) {
            fetchKeys();
            key = keys.get(kid);
        }
        if (key == null) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,
                    "Unknown signing key; token may be from a different instance");
        }
        return key;
    }

    private synchronized void fetchKeys() {
        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(issuer + "/.well-known/jwks.json"))
                    .timeout(Duration.ofSeconds(10)).GET().build();
            HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() != 200) {
                throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                        "Clerk JWKS endpoint returned " + response.statusCode());
            }
            for (JsonNode jwk : mapper.readTree(response.body()).path("keys")) {
                if (!"RSA".equals(jwk.path("kty").asText())) continue;
                BigInteger modulus = new BigInteger(1, decode(jwk.path("n").asText()));
                BigInteger exponent = new BigInteger(1, decode(jwk.path("e").asText()));
                RSAPublicKey key = (RSAPublicKey) KeyFactory.getInstance("RSA")
                        .generatePublic(new RSAPublicKeySpec(modulus, exponent));
                keys.put(jwk.path("kid").asText(), key);
            }
        } catch (ResponseStatusException error) {
            throw error;
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    "Could not fetch Clerk signing keys: " + error.getMessage());
        }
    }

    private boolean signatureValid(String signedContent, String signaturePart, RSAPublicKey key) {
        try {
            Signature verifier = Signature.getInstance("SHA256withRSA");
            verifier.initVerify(key);
            verifier.update(signedContent.getBytes(StandardCharsets.US_ASCII));
            return verifier.verify(decode(signaturePart));
        } catch (Exception error) {
            return false;
        }
    }

    private byte[] decode(String base64Url) {
        return Base64.getUrlDecoder().decode(base64Url);
    }

    private JsonNode json(byte[] bytes) {
        try {
            return mapper.readTree(bytes);
        } catch (Exception error) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Malformed session token");
        }
    }
}
