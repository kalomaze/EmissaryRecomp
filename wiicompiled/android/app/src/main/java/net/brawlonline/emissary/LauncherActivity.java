package net.brawlonline.emissary;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.util.Log;
import android.webkit.ConsoleMessage;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.view.WindowInsets;
import android.view.WindowInsetsController;

import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * Brawl Online's launcher, the desktop one's own UI (brawlonline.net launcher/, built with `npm run build:android`
 * into this APK's assets/launcher by tools/android/build.ps1), in a WebView. The desktop's Electron main process is
 * LauncherBridge; the game runs in its own process (GameActivity, android:process=":game"), so quitting it shows
 * this activity again. Without the launcher's files in the APK, or without the game's disc, it opens the setup screen.
 */
public final class LauncherActivity extends Activity {
    static final String TAG = "BrawlOnlineLauncher";
    /** The page's origin: an https one, so the page has localStorage and a secure context. */
    static final String ORIGIN = "https://launcher.emissary.android";

    private WebView webView;
    private LauncherBridge bridge;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (!new java.io.File(GameActivity.gameDir(this), "sys/main.dol").isFile()) {
            startActivity(new Intent(this, SetupActivity.class).putExtra("setup", true));
            finish();
            return;
        }
        if (!hasLauncher()) {  // a build without the launcher's files: the game, as before there was a launcher
            startActivity(new Intent(this, GameActivity.class));
            finish();
            return;
        }
        // A debuggable build's page can be inspected (chrome://inspect; tools/android/launcher_eval.mjs).
        if ((getApplicationInfo().flags & android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            WebView.setWebContentsDebuggingEnabled(true);
        }
        webView = new WebView(this);
        webView.setBackgroundColor(Color.BLACK);
        final WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        // The page sets its viewport's width (launcher/src/android/viewport.ts: the desktop's size, scaled to fit).
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setSupportZoom(false);
        bridge = new LauncherBridge(this, webView);
        webView.addJavascriptInterface(bridge, "AndroidLauncherBridge");
        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onConsoleMessage(ConsoleMessage message) {
                final String line = message.message() + " (" + message.sourceId() + ":" + message.lineNumber() + ")";
                switch (message.messageLevel()) {
                    case ERROR: Log.e(TAG, line); break;
                    case WARNING: Log.w(TAG, line); break;
                    default: Log.i(TAG, line); break;
                }
                return true;
            }
        });
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                return serveAsset(request.getUrl());
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                final Uri url = request.getUrl();
                if (url.toString().startsWith(ORIGIN)) return false;
                // Links out of the launcher open in the phone's browser, as the desktop's open in the system's.
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, url));
                } catch (Exception e) {
                    Log.w(TAG, "cannot open " + url, e);
                }
                return true;
            }
        });
        setContentView(webView);
        if (savedInstanceState == null) {
            webView.loadUrl(ORIGIN + "/index.html");
        } else {
            webView.restoreState(savedInstanceState);
        }
    }

    private boolean hasLauncher() {
        return hasLauncher(this);
    }

    /** Whether this APK has the launcher's files (build.ps1 copies them in when it finds a launcher build). */
    static boolean hasLauncher(android.content.Context context) {
        try (InputStream in = context.getAssets().open("launcher/index.html")) {
            return in != null;
        } catch (IOException e) {
            return false;
        }
    }

    private static final Map<String, String> TYPES = new HashMap<>();
    static {
        TYPES.put("html", "text/html");
        TYPES.put("js", "application/javascript");
        TYPES.put("css", "text/css");
        TYPES.put("json", "application/json");
        TYPES.put("svg", "image/svg+xml");
        TYPES.put("png", "image/png");
        TYPES.put("jpg", "image/jpeg");
        TYPES.put("webp", "image/webp");
        TYPES.put("gif", "image/gif");
        TYPES.put("woff", "font/woff");
        TYPES.put("woff2", "font/woff2");
        TYPES.put("ttf", "font/ttf");
        TYPES.put("mp4", "video/mp4");
        TYPES.put("webm", "video/webm");
        TYPES.put("ogg", "audio/ogg");
        TYPES.put("mp3", "audio/mpeg");
        TYPES.put("wav", "audio/wav");
    }

    /** The launcher's files from assets/launcher, at ORIGIN; anything else goes to the network as usual. */
    private WebResourceResponse serveAsset(Uri url) {
        if (!url.toString().startsWith(ORIGIN)) return null;
        String path = url.getPath();
        if (path == null || path.isEmpty() || path.equals("/")) path = "/index.html";
        final String ext = path.contains(".") ? path.substring(path.lastIndexOf('.') + 1).toLowerCase() : "";
        final String type = TYPES.containsKey(ext) ? TYPES.get(ext) : "application/octet-stream";
        try {
            final InputStream in = getAssets().open("launcher" + path);
            final WebResourceResponse response = new WebResourceResponse(type, "utf-8", in);
            final Map<String, String> headers = new HashMap<>();
            headers.put("Access-Control-Allow-Origin", ORIGIN);
            response.setResponseHeaders(headers);
            return response;
        } catch (IOException e) {
            Log.w(TAG, "no launcher file " + path);
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found", null, null);
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (webView != null) webView.saveState(outState);
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) webView.goBack();
        else super.onBackPressed();
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
        if (bridge != null) bridge.onLauncherShown();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) hideSystemBars();
    }

    /** Full screen, as the desktop launcher's window has the whole of it (a swipe shows the bars). */
    private void hideSystemBars() {
        getWindow().setDecorFitsSystemWindows(false);
        final WindowInsetsController controller = getWindow().getInsetsController();
        if (controller != null) {
            controller.hide(WindowInsets.Type.systemBars());
            controller.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
    }

    @Override
    protected void onDestroy() {
        if (webView != null) webView.destroy();
        super.onDestroy();
    }
}
