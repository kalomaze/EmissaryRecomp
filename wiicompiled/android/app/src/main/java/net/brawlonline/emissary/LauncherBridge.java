package net.brawlonline.emissary;

import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.util.Log;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * The launcher's main process on Android (brawlonline.net launcher/ANDROID.md): what the page's preload asks through
 * `AndroidLauncherBridge` (launcher/src/android/electron_shim.ts). IPC main endpoints (launcher/src/utils/ipc.ts) are
 * handlers keyed by name, each answering the endpoint's result; an endpoint with no handler is rejected and logged
 * (tag BrawlOnlineLauncher, and files/launcher-unhandled.txt), so the ones a screen needs show up as it is used.
 */
final class LauncherBridge {
    interface Handler {
        /** The endpoint's result (a JSONObject, JSONArray, String, Number, Boolean or JSONObject.NULL). */
        Object handle(JSONObject payload) throws Exception;
    }

    private final LauncherActivity activity;
    private final WebView webView;
    private final ExecutorService pool = Executors.newCachedThreadPool();
    private final Map<String, Handler> handlers = new HashMap<>();
    final LauncherSettings settings;

    LauncherBridge(LauncherActivity activity, WebView webView) {
        this.activity = activity;
        this.webView = webView;
        this.settings = new LauncherSettings(activity);
        LauncherEndpoints.register(this);
    }

    Context context() { return activity; }

    LauncherActivity activity() { return activity; }

    void handle(String name, Handler handler) { handlers.put(name, handler); }

    /** The launcher came to the front (started, or back from the game). */
    void onLauncherShown() {
        LauncherGame.onLauncherShown(this);
    }

    // --- what the page calls ------------------------------------------------------------------------------------

    @JavascriptInterface
    public void invoke(final int callId, final String name, final String payloadJson) {
        pool.execute(() -> {
            final Handler handler = handlers.get(name);
            if (handler == null) {
                unhandled(name, payloadJson);
                reject(callId, "Not available on Android yet (" + name + ")");
                return;
            }
            try {
                final Object result = handler.handle(parse(payloadJson));
                final JSONObject response = new JSONObject();
                response.put("result", result == null ? JSONObject.NULL : result);
                response.put("payloadHash", "");
                resolve(callId, response.toString());
            } catch (Exception e) {
                Log.w(LauncherActivity.TAG, name + " failed", e);
                reject(callId, e.getMessage() != null ? e.getMessage() : e.toString());
            }
        });
    }

    @JavascriptInterface
    public void send(String name, String payloadJson) {
        final Handler handler = handlers.get(name);
        if (handler == null) {
            unhandled(name, payloadJson);
            return;
        }
        pool.execute(() -> {
            try {
                handler.handle(parse(payloadJson));
            } catch (Exception e) {
                Log.w(LauncherActivity.TAG, name + " failed", e);
            }
        });
    }

    @JavascriptInterface
    public String sendSync(String name, String payloadJson) {
        try {
            switch (name) {
                case "getAppBootstrapSync":
                    return bootstrap().toString();
                case "takeLegacyLocalStorage":
                    return "null";
                case "getAppSettingsSync":
                    return settings.get().toString();
                case "android:paths": {
                    final JSONObject paths = new JSONObject();
                    paths.put("data", GameActivity.dataDir(activity).getAbsolutePath());
                    paths.put("replays", new File(GameActivity.dataDir(activity), "User/Replays").getAbsolutePath());
                    paths.put("launcher", new File(activity.getFilesDir(), "launcher").getAbsolutePath());
                    paths.put("cache", activity.getCacheDir().getAbsolutePath());
                    paths.put("online", new File(Online.userDir(activity), "Online").getAbsolutePath());
                    final File disc = GameActivity.gameDir(activity);
                    paths.put("disc", new File(disc, "sys/main.dol").isFile() ? disc.getAbsolutePath() : "");
                    return paths.toString();
                }
                case "android:gameRunning":
                    return String.valueOf(LauncherGame.gameRunning(activity));
                case "android:fs":
                    return LauncherFiles.handle(activity, parse(payloadJson)).toString();
                case "android:pathExists": {
                    final String path = parse(payloadJson).optString("path", "");
                    return path.isEmpty() ? "false" : String.valueOf(new File(path).exists());
                }
                default:
                    unhandled(name, payloadJson);
                    return "null";
            }
        } catch (Exception e) {
            Log.w(LauncherActivity.TAG, name + " failed", e);
            return "null";
        }
    }

    @JavascriptInterface
    public void shell(String action, String argument) {
        if ("openExternal".equals(action)) {
            activity.runOnUiThread(() -> {
                try {
                    activity.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(argument)));
                } catch (Exception e) {
                    Log.w(LauncherActivity.TAG, "cannot open " + argument, e);
                }
            });
        } else {
            Log.i(LauncherActivity.TAG, "shell." + action + " has no Android counterpart: " + argument);
        }
    }

    // --- answering it -----------------------------------------------------------------------------------------------

    private void resolve(int callId, String resultJson) {
        js("window.__androidBridge.resolve(" + callId + "," + JSONObject.quote(resultJson) + ")");
    }

    private void reject(int callId, String message) {
        js("window.__androidBridge.reject(" + callId + "," + JSONObject.quote(message) + ")");
    }

    /** A main-to-renderer event (Electron's webContents.send). */
    void emit(String name, Object payload) {
        js("window.__androidBridge&&window.__androidBridge.emit(" + JSONObject.quote(name) + ","
                + JSONObject.quote(String.valueOf(payload)) + ")");
    }

    private void js(String script) {
        activity.runOnUiThread(() -> webView.evaluateJavascript(script, null));
    }

    private static JSONObject parse(String json) throws JSONException {
        if (json == null || json.isEmpty() || json.equals("null")) return new JSONObject();
        final Object value = new org.json.JSONTokener(json).nextValue();
        if (value instanceof JSONObject) return (JSONObject) value;
        final JSONObject wrapped = new JSONObject();
        wrapped.put("value", value);
        return wrapped;
    }

    private void unhandled(String name, String payloadJson) {
        final String payload = payloadJson == null ? "" : payloadJson.length() > 300 ? payloadJson.substring(0, 300) + "..." : payloadJson;
        Log.w(LauncherActivity.TAG, "UNHANDLED " + name + " " + payload);
        try (FileOutputStream out = new FileOutputStream(new File(activity.getFilesDir(), "launcher-unhandled.txt"), true)) {
            out.write((name + "\n").getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {
        }
    }

    /** launcher/src/main/bootstrap.ts AppBootstrap. */
    private JSONObject bootstrap() throws JSONException {
        final JSONObject flags = new JSONObject();
        flags.put("enableI18n", true);
        final JSONObject b = new JSONObject();
        b.put("operatingSystem", "Android " + Build.VERSION.RELEASE + " (" + Build.MANUFACTURER + " " + Build.MODEL + ")");
        b.put("flags", flags);
        b.put("isDevelopment", false);
        b.put("isMac", false);
        b.put("isLinux", false);
        b.put("isWindows", false);
        b.put("arch", "arm64");
        b.put("locale", Locale.getDefault().toLanguageTag());
        b.put("launcherUpdateMode", "download");
        b.put("testMode", false);
        return b;
    }
}
