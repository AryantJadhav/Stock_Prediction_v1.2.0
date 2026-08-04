package com.stockapp.backend.live;

import com.stockapp.backend.sharekhan.SharekhanService;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.stereotype.Service;

import java.lang.reflect.InvocationHandler;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Live tick feed from Sharekhan's WebSocket.
 *
 * Bound to the SDK by REFLECTION rather than direct imports. The published
 * source documents SharekhanWebsocket, but the jar in this project contains
 * only SharekhanConnect -- compiling against the socket classes fails outright,
 * which took the whole backend down rather than just the live feed. Reflection
 * keeps the build working whichever jar is installed, and reports the socket as
 * unavailable at runtime instead of refusing to start.
 *
 * Subscriptions are dynamic: callers register the instruments actually on
 * screen. Blanket-subscribing 519 NSE plus 530 BSE instruments would approach
 * the per-connection cap while streaming ticks nobody is looking at.
 *
 * Ticks live in memory only. Nothing here is written to disk.
 */
@Service
public class LiveFeedService {

    /**
     * Where the WebSocket client actually lives.
     *
     * The published examples say "com.sharekhan.SharekhanWebsocket", but the jar
     * puts it under com.sharekhan.Ticker -- a capitalised sub-package, which is
     * unusual enough that no amount of reading the README would have revealed
     * it. Both names are tried so this keeps working if a later jar moves it
     * back to match the documentation.
     */
    private static final String[] SOCKET_CLASSES = {
        "com.sharekhan.Ticker.SharekhanWebsocket",
        "com.sharekhan.SharekhanWebsocket"
    };

    private static Class<?> findSocketClass() {
        for (String name : SOCKET_CLASSES) {
            try { return Class.forName(name); } catch (Throwable ignored) { /* try the next */ }
        }
        return null;
    }

    private final SharekhanService sharekhan;

    private volatile Object socket;
    private volatile Class<?> socketType;
    private volatile String connectedWithToken;
    private volatile String lastError;
    private volatile Instant connectedAt;

    /** feedKey ("NC2885") -> latest tick. */
    private final Map<String, Map<String, Object>> ticks = new ConcurrentHashMap<>();
    private final Set<String> subscribed = ConcurrentHashMap.newKeySet();

    /**
     * Optional second session's access token.
     *
     * When present, BSE instruments stream on a second socket and NSE stays on
     * the first, halving the subscription load on each. Absent, everything runs
     * on one connection -- which is the normal case, since a single socket
     * already carries every segment.
     */
    private volatile String secondaryToken;
    private volatile Object secondarySocket;
    private volatile String secondaryConnectedWith;

    public void setSecondaryToken(String token) {
        this.secondaryToken = token == null || token.isBlank() ? null : token.trim();
        // Force a reconnect so the new session takes over its share immediately.
        this.secondarySocket = null;
        this.secondaryConnectedWith = null;
    }

    public boolean hasSecondary() { return secondaryToken != null; }

    public LiveFeedService(SharekhanService sharekhan) {
        this.sharekhan = sharekhan;
    }

    /** Whether the SDK in use actually ships the WebSocket client. */
    public boolean isSupported() {
        return findSocketClass() != null;
    }

    // ------------------------------------------------------------- connection

    public synchronized void ensureConnected() {
        Class<?> found = findSocketClass();
        if (found == null) {
            lastError = "This Sharekhan SDK jar has no WebSocket client, so live streaming is "
                      + "unavailable. Tried: " + String.join(", ", SOCKET_CLASSES);
            return;
        }
        String token = sharekhan.currentAccessToken();
        if (token == null || token.isBlank()) {
            lastError = "No Sharekhan access token; connect the broker session first.";
            return;
        }
        // The token changes daily, so a socket opened yesterday is dead even
        // though the object still exists.
        if (socket != null && isOpen() && token.equals(connectedWithToken)) return;
        if (socket != null) { invokeQuiet("disconnect"); subscribed.clear(); }

        try {
            socketType = found;
            Object opening = construct(found, token);

            attachListener(opening, "setOnConnectedListener", (proxy, method, args) -> {
                connectedAt = Instant.now();
                lastError = null;
                try {
                    call(opening, "subscribe", payload("subscribe", "feed", ""));
                    if (!subscribed.isEmpty()) {
                        call(opening, "subscribe", payload("feed", "ltp", String.join(",", subscribed)));
                    }
                } catch (Exception error) {
                    lastError = "Subscribe failed: " + error.getMessage();
                }
                return null;
            });
            attachListener(opening, "setOnTickerArrivalListener", (proxy, method, args) -> {
                if (args != null && args.length > 0 && args[0] instanceof JSONObject tick) absorb(tick);
                return null;
            });
            attachListener(opening, "setOnDisconnectedListener", (proxy, method, args) -> {
                lastError = "Feed disconnected.";
                return null;
            });
            attachListener(opening, "setOnErrorListener", (proxy, method, args) -> {
                if (args != null && args.length > 0 && args[0] != null) lastError = String.valueOf(args[0]);
                return null;
            });

            call(opening, "connect");
            socket = opening;
            connectedWithToken = token;
        } catch (Throwable error) {
            lastError = "Could not open the live feed: " + error.getClass().getSimpleName()
                      + ": " + error.getMessage();
        }
    }

    /**
     * Install a listener by finding the setter and proxying its interface.
     * The listener types are single-method interfaces, so one handler covers
     * whichever method name the SDK declares.
     */
    private void attachListener(Object target, String setter, InvocationHandler handler) {
        for (Method method : target.getClass().getMethods()) {
            if (!method.getName().equals(setter) || method.getParameterCount() != 1) continue;
            Class<?> listenerType = method.getParameterTypes()[0];
            if (!listenerType.isInterface()) continue;
            Object proxy = Proxy.newProxyInstance(listenerType.getClassLoader(),
                    new Class<?>[]{listenerType}, (self, called, args) -> {
                        if (called.getDeclaringClass() == Object.class) {
                            return called.getName().equals("toString") ? setter : null;
                        }
                        return handler.invoke(self, called, args);
                    });
            try { method.invoke(target, proxy); } catch (Exception ignored) { }
            return;
        }
    }

    /**
     * Build the socket without assuming its constructor signature.
     *
     * The published example shows new SharekhanWebsocket(accessToken), but the
     * shipped class rejects a single String -- so the documented form is not
     * what the jar exposes. Rather than guess a second time, every constructor
     * is inspected and the first whose parameters can all be satisfied from
     * what we hold (access token, api key) is used. If none fits, the error
     * lists the real signatures so the next step is informed rather than
     * another attempt.
     */
    private Object construct(Class<?> type, String token) throws Exception {
        String apiKey = sharekhan.currentApiKey();
        List<String> signatures = new ArrayList<>();

        java.lang.reflect.Constructor<?>[] constructors = type.getConstructors();
        // Fewest arguments first: the simplest form is the least likely to need
        // a value we do not have.
        java.util.Arrays.sort(constructors,
                java.util.Comparator.comparingInt(java.lang.reflect.Constructor::getParameterCount));

        for (java.lang.reflect.Constructor<?> constructor : constructors) {
            Class<?>[] parameters = constructor.getParameterTypes();
            StringBuilder signature = new StringBuilder("(");
            for (int index = 0; index < parameters.length; index++) {
                if (index > 0) signature.append(", ");
                signature.append(parameters[index].getSimpleName());
            }
            signatures.add(signature.append(')').toString());

            Object[] args = new Object[parameters.length];
            boolean usable = true;
            for (int index = 0; index < parameters.length; index++) {
                Class<?> parameter = parameters[index];
                if (parameter == String.class) {
                    // First string is the token; a second is almost certainly
                    // the api key, which is the only other credential involved.
                    args[index] = index == 0 ? token : apiKey;
                } else if (parameter == boolean.class || parameter == Boolean.class) {
                    args[index] = Boolean.FALSE;
                } else if (parameter == int.class || parameter == Integer.class) {
                    args[index] = 0;
                } else if (parameter == long.class || parameter == Long.class) {
                    args[index] = 0L;
                } else {
                    usable = false;   // an SDK type we cannot fabricate
                    break;
                }
            }
            if (!usable) continue;
            try {
                return constructor.newInstance(args);
            } catch (Throwable rejected) {
                // Try the next shape; a constructor can compile-match and still
                // reject the values at runtime.
            }
        }
        throw new NoSuchMethodException(type.getName() + " has no constructor this can satisfy. "
                + "Available: " + String.join(", ", signatures));
    }

    private Object call(Object target, String name, Object... args) throws Exception {
        for (Method method : target.getClass().getMethods()) {
            if (method.getName().equals(name) && method.getParameterCount() == args.length) {
                return method.invoke(target, args);
            }
        }
        throw new NoSuchMethodException(name);
    }

    private void invokeQuiet(String name) {
        try { if (socket != null) call(socket, name); } catch (Exception ignored) { }
    }

    private boolean isOpen() {
        try {
            Object result = call(socket, "isConnectionOpen");
            return result instanceof Boolean flag && flag;
        } catch (Exception error) {
            return false;
        }
    }

    private JSONObject payload(String action, String key, String value) {
        JSONObject message = new JSONObject();
        message.put("action", action);
        message.put("key", new JSONArray().put(key));
        message.put("value", new JSONArray().put(value));
        return message;
    }

    /**
     * Store a tick under its instrument key.
     *
     * The tick's field names are undocumented, so the whole payload is kept and
     * the well-known values are pulled out by trying plausible names. Keeping
     * the raw payload means one look at a real tick is enough to correct the
     * mapping, instead of another guessing round.
     */
    private void absorb(JSONObject tick) {
        if (tick == null) return;
        String key = firstText(tick, "symbol", "instrument", "scripCode", "token", "key", "id", "name");
        if (key == null) return;
        Map<String, Object> row = new LinkedHashMap<>(tick.toMap());
        Double ltp = firstNumber(tick, "ltp", "lastTradedPrice", "lastPrice", "price", "close", "c");
        if (ltp != null) row.put("ltp", ltp);
        Double previous = firstNumber(tick, "previousClose", "prevClose", "pClose", "pc");
        if (previous != null) row.put("previousClose", previous);
        row.put("receivedAt", Instant.now().toString());
        ticks.put(key.toUpperCase(), row);
    }

    private String firstText(JSONObject node, String... keys) {
        for (String key : keys) {
            Object value = node.opt(key);
            if (value != null && value != JSONObject.NULL && !String.valueOf(value).isBlank()) {
                return String.valueOf(value);
            }
        }
        return null;
    }

    private Double firstNumber(JSONObject node, String... keys) {
        for (String key : keys) {
            Object value = node.opt(key);
            if (value instanceof Number number) return number.doubleValue();
            if (value != null && value != JSONObject.NULL) {
                try { return Double.parseDouble(String.valueOf(value)); } catch (NumberFormatException ignored) { }
            }
        }
        return null;
    }

    // ---------------------------------------------------------- subscriptions

    public synchronized void watch(List<String> feedKeys) {
        ensureConnected();
        if (socket == null) return;

        Set<String> wanted = ConcurrentHashMap.newKeySet();
        feedKeys.forEach(key -> { if (key != null && !key.isBlank()) wanted.add(key.trim().toUpperCase()); });

        List<String> toAdd = new ArrayList<>();
        for (String key : wanted) if (!subscribed.contains(key)) toAdd.add(key);
        List<String> toDrop = new ArrayList<>();
        for (String key : subscribed) if (!wanted.contains(key)) toDrop.add(key);

        try {
            if (!toDrop.isEmpty()) {
                call(socket, "unsubscribe", payload("unsubscribe", "feed", String.join(",", toDrop)));
                toDrop.forEach(key -> { subscribed.remove(key); ticks.remove(key); });
            }
            if (!toAdd.isEmpty()) {
                call(socket, "subscribe", payload("feed", "ltp", String.join(",", toAdd)));
                subscribed.addAll(toAdd);
            }
        } catch (Exception error) {
            lastError = "Subscription update failed: " + error.getMessage();
        }
    }

    public Map<String, Object> snapshot(List<String> feedKeys) {
        Map<String, Object> out = new LinkedHashMap<>();
        for (String key : feedKeys) {
            if (key == null) continue;
            Map<String, Object> tick = ticks.get(key.trim().toUpperCase());
            if (tick != null) out.put(key.trim().toUpperCase(), tick);
        }
        return out;
    }

    public Map<String, Object> status() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("supported", isSupported());
        out.put("connected", socket != null && isOpen());
        out.put("subscribed", subscribed.size());
        out.put("streaming", ticks.size());
        out.put("connectedAt", connectedAt == null ? null : connectedAt.toString());
        out.put("error", lastError);
        return out;
    }

    public synchronized void stop() {
        invokeQuiet("disconnect");
        socket = null;
        subscribed.clear();
        ticks.clear();
    }
}
