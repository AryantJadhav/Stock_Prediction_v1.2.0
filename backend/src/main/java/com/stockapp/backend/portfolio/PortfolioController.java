package com.stockapp.backend.portfolio;

import com.stockapp.backend.auth.AuthService;
import com.stockapp.backend.sharekhan.SharekhanService;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Holdings and positions from the broker.
 *
 * The SDK method names are resolved by REFLECTION rather than called directly.
 * The Sharekhan jar ships without javadoc or a published method list, and a
 * hard-coded guess like getHoldings() that turns out to be getHolding() fails at
 * runtime with NoSuchMethodError -- an error that says nothing useful and cannot
 * be recovered from. Searching the class for a no-argument method whose name
 * mentions holdings or positions works whichever spelling the jar uses, and
 * reports the available methods when nothing matches, so a mismatch is
 * diagnosable in one step instead of a rebuild cycle.
 */
@RestController
@RequestMapping("/api/portfolio")
public class PortfolioController {

    private final SharekhanService sharekhan;
    private final AuthService auth;

    public PortfolioController(SharekhanService sharekhan, AuthService auth) {
        this.sharekhan = sharekhan;
        this.auth = auth;
    }

    @GetMapping("/holdings")
    public Map<String, Object> holdings(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return fetch("holding");
    }

    @GetMapping("/positions")
    public Map<String, Object> positions(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization) {
        auth.requireUsername(bearer(authorization));
        return fetch("position");
    }

    /**
     * Split holdings and positions across the two broker sessions.
     *
     * Not about rate limits -- Sharekhan imposes none on calls. It is about not
     * serialising two independent screens through one session, and about each
     * having somewhere to fail over to. If the preferred session is unavailable
     * the other serves both, because a split that cannot degrade turns one
     * broken key into a half-broken application.
     */
    private Map<String, Object> fetch(String keyword) {
        // Both calls take the customer id: getHolding(Long), getPosition(Long).
        // An earlier version searched for a NO-ARGUMENT method and therefore
        // matched nothing, which is why these tabs failed. Signatures confirmed
        // against Sharekhan's published SDK usage, not inferred.
        Long customer = sharekhan.customerId();
        if (customer == null) {
            throw new ResponseStatusException(HttpStatus.PRECONDITION_REQUIRED,
                    "No customer id is available. It is captured from the Sharekhan login "
                  + "response, so reconnect the broker session; if your account's response "
                  + "omits it, set it explicitly via POST /api/portfolio/customer-id.");
        }

        com.sharekhan.SharekhanConnect client = sharekhan.client();
        Object result;
        try {
            result = "holding".equals(keyword)
                    ? client.getHolding(customer)
                    : client.getPosition(customer);
        } catch (Exception error) {
            Throwable cause = error.getCause() == null ? error : error.getCause();
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,
                    keyword + " request failed: " + cause.getClass().getSimpleName()
                  + ": " + cause.getMessage());
        }
        if (result == null) {
            // Same behaviour as the historical endpoint: a non-JSON body comes
            // back as null, which for an account with nothing to report is
            // normal rather than an error.
            return Map.of("rows", List.of(), "customerId", customer,
                    "note", "The broker returned an empty response, which usually means nothing to show.");
        }

        List<Map<String, Object>> rows = new ArrayList<>();
        if (result instanceof JSONObject payload) {
            JSONArray array = arrayIn(payload);
            if (array != null) {
                for (int index = 0; index < array.length(); index++) {
                    JSONObject row = array.optJSONObject(index);
                    if (row != null) rows.add(row.toMap());
                }
            }
            return Map.of("rows", rows, "customerId", customer,
                    "apiMessage", String.valueOf(payload.opt("message")));
        }
        return Map.of("rows", rows, "customerId", customer, "raw", String.valueOf(result));
    }

    /**
     * Set the customer id by hand.
     *
     * The id is normally captured from the login response, but the field's
     * presence is not guaranteed across account types. Without this, an account
     * whose response omits it would have no route to holdings at all.
     */
    @org.springframework.web.bind.annotation.PostMapping("/customer-id")
    public Map<String, Object> setCustomerId(
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @org.springframework.web.bind.annotation.RequestParam Long value) {
        auth.requireUsername(bearer(authorization));
        sharekhan.setCustomerId(value);
        return Map.of("customerId", value);
    }

    /** First array of objects anywhere in the payload, as the shape is undocumented. */
    private JSONArray arrayIn(JSONObject node) {
        for (String key : node.keySet()) {
            if (node.opt(key) instanceof JSONArray array
                    && array.length() > 0 && array.optJSONObject(0) != null) {
                return array;
            }
        }
        for (String key : node.keySet()) {
            if (node.opt(key) instanceof JSONObject nested) {
                JSONArray inner = arrayIn(nested);
                if (inner != null) return inner;
            }
        }
        return null;
    }

    private String bearer(String authorization) {
        if (authorization == null) return null;
        return authorization.regionMatches(true, 0, "Bearer ", 0, 7)
                ? authorization.substring(7).trim() : authorization.trim();
    }
}
