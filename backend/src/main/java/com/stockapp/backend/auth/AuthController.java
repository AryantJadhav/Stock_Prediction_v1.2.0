package com.stockapp.backend.auth;

import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

/**
 * Sign-in endpoints for the desktop app.
 *
 * Credentials always travel in a JSON body, never a query string: query strings
 * end up in server access logs, browser history and process listings, which is
 * exactly where a password should not be.
 */
@RestController
@RequestMapping("/api/auth")
public class AuthController {

    private final AuthService service;
    private final ClerkVerifier clerk;
    private final com.stockapp.backend.storage.UserDirectory users;

    public AuthController(AuthService service, ClerkVerifier clerk,
                          com.stockapp.backend.storage.UserDirectory users) {
        this.service = service;
        this.clerk = clerk;
        this.users = users;
    }

    /**
     * Exchange a verified Clerk session token for an app session.
     *
     * Why exchange instead of sending the Clerk JWT on every request: Clerk
     * session tokens expire in about sixty seconds by design. Verifying once and
     * issuing the app's own 12-hour session keeps every other endpoint and the
     * dashboard guard exactly as they are for password users.
     *
     * The display name is taken from the client because Clerk's default session
     * token carries only the opaque user id -- fine for identity (the id is the
     * verified part), cosmetic only for display.
     */
    @PostMapping("/clerk")
    public SessionResponse clerk(@RequestBody ClerkExchangeRequest request) {
        if (request == null || request.token() == null || request.token().isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Clerk token is required");
        }
        var claims = clerk.verify(request.token());
        String subject = claims.path("sub").asText("");
        if (subject.isBlank()) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Token has no subject");
        }
        String display = request.displayName() == null || request.displayName().isBlank()
                ? subject : request.displayName().trim();
        // Mirror the user into Supabase so the app has its own record to join
        // against. Best effort -- recordSignIn never throws.
        users.recordSignIn(subject, display, request.email());
        return new SessionResponse(service.issueSession(subject), display);
    }

    /**
     * Whether any account exists. Lets the UI show "create your account" on first
     * run instead of a sign-in form nobody can satisfy. Deliberately exposes only
     * a count, never usernames.
     */
    @GetMapping("/status")
    public StatusResponse status() {
        return new StatusResponse(service.isEmpty(), service.userCount());
    }

    @PostMapping("/register")
    public SessionResponse register(@RequestBody CredentialsRequest request) {
        require(request);
        service.register(request.username(), request.password());
        // Sign in immediately: making someone re-type what they just chose adds
        // no security, only friction.
        return new SessionResponse(service.login(request.username(), request.password()),
                request.username().trim().toLowerCase());
    }

    @PostMapping("/login")
    public SessionResponse login(@RequestBody CredentialsRequest request) {
        require(request);
        return new SessionResponse(service.login(request.username(), request.password()),
                request.username().trim().toLowerCase());
    }

    @PostMapping("/logout")
    public LogoutResponse logout(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        service.logout(bearer(authorization));
        return new LogoutResponse(true);
    }

    /** Who the caller is. 401 when the token is missing, unknown or expired. */
    @GetMapping("/me")
    public MeResponse me(@RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        return new MeResponse(service.requireUsername(bearer(authorization)));
    }

    private void require(CredentialsRequest request) {
        if (request == null || request.username() == null || request.username().isBlank()
                || request.password() == null || request.password().isEmpty()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Username and password are required");
        }
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }

    public record ClerkExchangeRequest(String token, String displayName, String email) { }
    public record CredentialsRequest(String username, String password) { }
    public record SessionResponse(String token, String username) { }
    public record MeResponse(String username) { }
    public record LogoutResponse(boolean signedOut) { }
    public record StatusResponse(boolean firstRun, int userCount) { }
}
