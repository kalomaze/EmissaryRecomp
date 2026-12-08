package net.brawlonline.emissary;

import android.util.Base64;

import org.json.JSONObject;

import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The launcher page's requests to Brawl Online's servers (launcher/src/android/electron_shim.ts's fetch): the
 * accounts server sends no CORS headers, as the desktop's requests come from Electron's main process, so the page's
 * go through here. Only https://*.brawlonline.net.
 */
final class LauncherHttp {
    private LauncherHttp() {}

    private static final Map<Integer, HttpURLConnection> open = new ConcurrentHashMap<>();
    private static final AtomicInteger nextId = new AtomicInteger(1);

    /**
     * Sends the request and answers {id, status, headers} once the answer's headers are in; its body follows as
     * `__androidStream` events {id, chunk} (base64), then {id, end: true} or {id, error}, so a streaming answer
     * (the social and spectate streams) is read as it comes.
     */
    static JSONObject stream(LauncherBridge bridge, JSONObject req) throws Exception {
        final HttpURLConnection conn = connect(req);
        final int id = nextId.getAndIncrement();
        open.put(id, conn);
        final int status;
        try {
            status = conn.getResponseCode();
        } catch (Exception e) {
            open.remove(id);
            conn.disconnect();
            throw e;
        }
        final JSONObject answer = new JSONObject();
        answer.put("id", id);
        answer.put("status", status);
        answer.put("headers", headers(conn));
        final Thread reader = new Thread(() -> {
            try {
                final InputStream in = status >= 400 ? conn.getErrorStream() : conn.getInputStream();
                if (in != null) {
                    try (InputStream s = in) {
                        final byte[] buf = new byte[65536];
                        for (int n; (n = s.read(buf)) > 0; ) {
                            bridge.emit("__androidStream", new JSONObject().put("id", id)
                                    .put("chunk", Base64.encodeToString(buf, 0, n, Base64.NO_WRAP)));
                        }
                    }
                }
                bridge.emit("__androidStream", new JSONObject().put("id", id).put("end", true));
            } catch (Exception e) {
                try {
                    bridge.emit("__androidStream", new JSONObject().put("id", id).put("error", String.valueOf(e.getMessage())));
                } catch (Exception ignored) {
                }
            } finally {
                open.remove(id);
                conn.disconnect();
            }
        }, "launcher-http-" + id);
        reader.setDaemon(true);
        // The page asks for the body's chunks only once it has the answer: a tick later.
        reader.start();
        return answer;
    }

    /** fetch's AbortSignal: the request or its body's stream stops. */
    static JSONObject abort(JSONObject req) throws Exception {
        final HttpURLConnection conn = open.remove(req.getInt("id"));
        if (conn != null) conn.disconnect();
        return new JSONObject().put("success", true);
    }

    private static HttpURLConnection connect(JSONObject req) throws Exception {
        final URL url = new URL(req.getString("url"));
        final String host = url.getHost().toLowerCase();
        if (!"https".equals(url.getProtocol()) || !(host.equals("brawlonline.net") || host.endsWith(".brawlonline.net"))) {
            throw new SecurityException("not a Brawl Online server: " + url);
        }
        final HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setConnectTimeout(15000);
        // No read timeout: the streams stay open while nothing happens (the page's AbortSignal ends them).
        conn.setReadTimeout(0);
        conn.setInstanceFollowRedirects(true);
        conn.setRequestMethod(req.optString("method", "GET").toUpperCase());
        final JSONObject headers = req.optJSONObject("headers");
        if (headers != null) {
            for (Iterator<String> it = headers.keys(); it.hasNext(); ) {
                final String k = it.next();
                conn.setRequestProperty(k, headers.getString(k));
            }
        }
        byte[] body = null;
        if (req.has("bodyBase64") && !req.isNull("bodyBase64")) body = Base64.decode(req.getString("bodyBase64"), Base64.DEFAULT);
        else if (req.has("body") && !req.isNull("body")) body = req.getString("body").getBytes(StandardCharsets.UTF_8);
        if (body != null) {
            conn.setDoOutput(true);
            conn.setFixedLengthStreamingMode(body.length);
            try (OutputStream out = conn.getOutputStream()) {
                out.write(body);
            }
        }
        return conn;
    }

    private static JSONObject headers(HttpURLConnection conn) throws Exception {
        final JSONObject resHeaders = new JSONObject();
        for (Map.Entry<String, List<String>> e : conn.getHeaderFields().entrySet()) {
            if (e.getKey() == null || e.getValue() == null || e.getValue().isEmpty()) continue;
            final String k = e.getKey().toLowerCase();
            if (k.equals("content-encoding") || k.equals("transfer-encoding") || k.equals("content-length")) continue;
            resHeaders.put(k, String.join(", ", e.getValue()));
        }
        return resHeaders;
    }
}
