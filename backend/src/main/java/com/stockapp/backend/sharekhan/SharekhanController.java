package com.stockapp.backend.sharekhan;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/sharekhan")
public class SharekhanController {
    private final SharekhanService service;
    public SharekhanController(SharekhanService service) { this.service = service; }
    @PostMapping("/configure") public ConfigurationResponse configure(@RequestBody ConfigurationRequest request) { service.configure(request.apiKey(), request.secretKey()); return new ConfigurationResponse(true); }
    @GetMapping("/login-url") public LoginUrlResponse loginUrl() { return new LoginUrlResponse(service.loginUrl()); }
    @PostMapping("/connect") public ConnectionResponse connect(@RequestParam String requestToken) { return new ConnectionResponse(service.connect(requestToken)); }
    @GetMapping("/history") public Object history(@RequestParam String exchange, @RequestParam String scripCode, @RequestParam(defaultValue = "daily") String interval) { return service.historical(exchange, scripCode, interval).toMap(); }
    public record ConfigurationRequest(String apiKey, String secretKey) { }
    public record ConfigurationResponse(boolean configured) { }
    public record LoginUrlResponse(String url) { }
    public record ConnectionResponse(boolean connected) { }
}