package com.stockapp.backend.sharekhan;

import com.sharekhan.SharekhanConnect;
import org.json.JSONObject;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

@Service
public class SharekhanService {
    private volatile String apiKey, vendorKey, secretKey;
    private final Long state, versionId;
    private volatile String accessToken;

    public SharekhanService(@Value("${sharekhan.api-key:}") String apiKey, @Value("${sharekhan.vendor-key:}") String vendorKey, @Value("${sharekhan.version-id:}") String versionId, @Value("${sharekhan.state:12345}") Long state, @Value("${sharekhan.secret-key:}") String secretKey, @Value("${sharekhan.access-token:}") String accessToken) {
        this.apiKey = blank(apiKey); this.vendorKey = blank(vendorKey); this.secretKey = blank(secretKey); this.state = state; this.versionId = number(versionId); this.accessToken = blank(accessToken);
    }
    public void configure(String apiKey, String secretKey) { this.apiKey = blank(apiKey); this.secretKey = blank(secretKey); }
    public String loginUrl() { require(apiKey, "SHAREKHAN_API_KEY"); return new SharekhanConnect().getLoginURL(apiKey, vendorKey, versionId == null ? null : versionId.toString(), state); }
    public boolean connect(String requestToken) { require(apiKey, "SHAREKHAN_API_KEY"); require(secretKey, "SHAREKHAN_SECRET_KEY"); if (requestToken == null || requestToken.isBlank()) return false; JSONObject response = new SharekhanConnect().generateSession(apiKey, requestToken, vendorKey, state, secretKey, versionId); if (response == null) return false; String token = response.optString("accessToken", response.optString("access_token", "")); if (token.isBlank() && response.opt("data") instanceof JSONObject data) token = data.optString("accessToken", data.optString("access_token", "")); if (token.isBlank()) return false; accessToken = token; return true; }
    public JSONObject historical(String exchange, String scripCode, String interval) { require(apiKey, "SHAREKHAN_API_KEY"); require(accessToken, "SHAREKHAN_ACCESS_TOKEN"); return new SharekhanConnect(vendorKey, apiKey, accessToken).getHistorical(exchange, scripCode, interval); }
    private void require(String value, String name) { if (value == null) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Configure " + name + " before using Sharekhan API"); }
    private String blank(String value) { return value == null || value.isBlank() ? null : value; }
    private Long number(String value) { return value == null || value.isBlank() ? null : Long.valueOf(value); }
}