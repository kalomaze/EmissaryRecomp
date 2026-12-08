package net.brawlonline.emissary;

import android.content.Context;
import android.content.pm.ActivityInfo;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Process;
import android.system.Os;
import android.util.Log;
import android.view.KeyEvent;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.RelativeLayout;
import android.widget.Toast;
import android.window.OnBackInvokedDispatcher;

import org.libsdl.app.SDLActivity;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

/**
 * Brawl on Android: SDL's activity running libmain.so (the translated game, its runtime and SDL in
 * one library).
 *
 * <ul>
 * <li>Runtime files (DSP coefficients, Wii bootstrap NAND, CA bundle) travel in the APK's
 * assets/runtime and are unpacked to internal storage once per install or update; the runtime
 * finds them through WIICOMPILED_RUNTIME_DIR.</li>
 * <li>User data (Config.toml, NAND, caches, logs) and the extracted disc (game/sys, game/files)
 * live in Android/data/net.brawlonline.emissary/files, reachable over USB and adb;
 * WIICOMPILED_DATA_DIR.</li>
 * </ul>
 */
public final class GameActivity extends SDLActivity {
    private static final String TAG = "Emissary";
    /** A playback (the launcher's spectate or replays): the comm file the core plays (BRAWL_ONLINE_REPLAY_COMM). */
    static final String EXTRA_REPLAY_COMM = "replayComm";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        try {
            prepareRuntime(this);
            writeConfig(this);
            // Read by runtime/src/platform/host_platform.cpp before anything else starts.
            Os.setenv("WIICOMPILED_RUNTIME_DIR", runtimeDir(this).getAbsolutePath(), true);
            Os.setenv("WIICOMPILED_DATA_DIR", dataDir(this).getAbsolutePath(), true);
            // Brawl Online: the online card's codes, the netplay save, the core's User folder (or none, offline).
            Online.prepareLaunch(this, getIntent().getStringExtra(EXTRA_REPLAY_COMM));
        } catch (Exception e) {
            Log.e(TAG, "could not prepare the game's files", e);
            Toast.makeText(this, "Could not prepare the game's files: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
        if (!new File(gameDir(this), "sys/main.dol").isFile()) {
            Toast.makeText(this, "No extracted Brawl disc in " + gameDir(this), Toast.LENGTH_LONG).show();
        }
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        // The on-screen GameCube controller (TouchControls: shown while the settings' control device is Touch; its
        // own setting): over the game in landscape, under it in portrait, where the game takes the top third.
        if (!mBrokenLibraries && mLayout != null && mSurface != null) {
            mLayout.addView(new TouchControls(this, mSurface), new ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
            mLayout.addOnLayoutChangeListener((v, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom) ->
                    fitSurface(right - left, bottom - top));
        }
        // The system Back (button or gesture) opens and works the game's options menu (settings_overlay.cpp takes SDL's
        // AC_BACK as Escape). From Android 13, with predictive back, the system hands Back to a callback instead of
        // sending the activity a key (Android 17 calls it a key gesture), so SDL never saw it: the callback sends one.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && !mBrokenLibraries) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, () -> {
                // As Escape: a KEYCODE_BACK sent this way never reached the game (Galaxy S24 Ultra, Android 16), and
                // Escape is the same thing to the menu (open, back, cancel the mapping wizard).
                Log.i(TAG, "system Back: sent to the game as Escape");
                SDLActivity.onNativeKeyDown(KeyEvent.KEYCODE_ESCAPE);
                SDLActivity.onNativeKeyUp(KeyEvent.KEYCODE_ESCAPE);
            });
        }
    }

    /** SDL is linked into libmain.so, so that one library is all there is to load. */
    @Override
    protected String[] getLibraries() {
        return new String[] {"main"};
    }

    /**
     * Landscape or portrait, as the phone is held (within its rotation lock). SDL would pick from the window's
     * size (always landscape); the manifest's fullUser is what this keeps.
     */
    @Override
    public void setOrientationBis(int w, int h, boolean resizable, String hint) {
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_FULL_USER);
    }

    /** Portrait: the game's surface is the screen's top third (the touch controls take the rest); landscape, all. */
    private void fitSurface(int width, int height) {
        if (width <= 0 || height <= 0) return;
        final int surfaceHeight = TouchControls.isPortrait(width, height)
                ? TouchControls.portraitGameHeight(height) : ViewGroup.LayoutParams.MATCH_PARENT;
        final ViewGroup.LayoutParams current = mSurface.getLayoutParams();
        if (current != null && current.width == ViewGroup.LayoutParams.MATCH_PARENT && current.height == surfaceHeight) {
            return;
        }
        // Not inside this layout pass: the next one.
        mLayout.post(() -> {
            final RelativeLayout.LayoutParams params =
                    new RelativeLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, surfaceHeight);
            params.addRule(RelativeLayout.ALIGN_PARENT_TOP);
            mSurface.setLayoutParams(params);
            Log.i(TAG, "game surface: " + (surfaceHeight > 0 ? "top " + surfaceHeight + " of " + height : "full screen"));
        });
    }

    @Override
    protected void onResume() {
        super.onResume();
        hideSystemBars();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) hideSystemBars();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (isFinishing()) {
            // The runtime starts once per process; the next start must get a fresh one.
            Process.killProcess(Process.myPid());
        }
    }

    private void hideSystemBars() {
        getWindow().setDecorFitsSystemWindows(false);
        final WindowInsetsController controller = getWindow().getInsetsController();
        if (controller != null) {
            controller.hide(WindowInsets.Type.systemBars());
            controller.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
    }

    // --- files ---------------------------------------------------------------------------------

    /**
     * Where the disc, the cards, saves, settings and logs live: the external files folder (a PC can
     * reach it over USB), or internal storage's files/data once that folder exists. tools/android/
     * device.ps1 fills that one over `adb exec-in run-as` on a phone without root, where files adb
     * pushes to the external folder stay the shell's and the game can't read them. The runtime's
     * fallback (host_platform.cpp AndroidAppDirectory) follows the same rule.
     */
    static File dataDir(Context context) {
        final File internal = new File(context.getFilesDir(), "data");
        final File external = context.getExternalFilesDir(null);
        final File dir = internal.isDirectory() || external == null ? internal : external;
        //noinspection ResultOfMethodCallIgnored
        dir.mkdirs();
        return dir;
    }

    static File gameDir(Context context) { return new File(dataDir(context), "game"); }

    static File runtimeDir(Context context) { return new File(context.getFilesDir(), "runtime"); }

    /** Points the game at the extracted disc; keeps every other setting of an existing Config.toml. */
    static void writeConfig(Context context) throws IOException {
        final File config = new File(dataDir(context), "Config.toml");
        final String setting = "dvd_root = '" + gameDir(context).getAbsolutePath() + "'";
        String text = readText(config, 1 << 20);
        if (text.matches("(?s).*(^|\\n)dvd_root\\s*=.*")) {
            text = text.replaceAll("(?m)^dvd_root\\s*=.*$", java.util.regex.Matcher.quoteReplacement(setting));
        } else if (text.matches("(?s).*(^|\\n)\\[paths\\]\\s*(\\n.*|$)")) {
            text = text.replaceFirst("(?m)^\\[paths\\]\\s*$", java.util.regex.Matcher.quoteReplacement("[paths]\n" + setting));
        } else {
            text = text + "\n[paths]\n" + setting + "\n";
        }
        writeText(config, text);
    }

    /** Unpacks assets/runtime when this APK has not done it yet. */
    static void prepareRuntime(Context context) throws IOException {
        final File dir = runtimeDir(context);
        final File stampFile = new File(dir, ".apk-stamp");
        final String stamp = apkStamp(context);
        if (stamp.equals(readText(stampFile, 4096))) {
            return;
        }
        deleteRecursively(dir);
        if (!dir.mkdirs() && !dir.isDirectory()) {
            throw new IOException("cannot create " + dir);
        }
        copyAssetTree(context.getAssets(), "runtime", dir);
        writeText(stampFile, stamp);
    }

    private static String apkStamp(Context context) {
        try {
            final PackageInfo info = context.getPackageManager().getPackageInfo(context.getPackageName(), 0);
            return info.getLongVersionCode() + ":" + info.lastUpdateTime;
        } catch (PackageManager.NameNotFoundException e) {
            return "unknown";
        }
    }

    /** Copies an asset directory recursively. AssetManager.list() is empty for a file. */
    private static void copyAssetTree(AssetManager assets, String path, File target) throws IOException {
        final String[] children = assets.list(path);
        if (children == null || children.length == 0) {
            try (InputStream in = assets.open(path); OutputStream out = new FileOutputStream(target)) {
                final byte[] buffer = new byte[1 << 16];
                int read;
                while ((read = in.read(buffer)) > 0) out.write(buffer, 0, read);
            }
            return;
        }
        if (!target.mkdirs() && !target.isDirectory()) {
            throw new IOException("cannot create " + target);
        }
        for (String child : children) {
            copyAssetTree(assets, path + "/" + child, new File(target, child));
        }
    }

    private static void deleteRecursively(File file) {
        final File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) deleteRecursively(child);
        }
        //noinspection ResultOfMethodCallIgnored
        file.delete();
    }

    private static String readText(File file, int limit) {
        if (!file.isFile()) return "";
        try (InputStream in = new FileInputStream(file)) {
            final byte[] bytes = new byte[(int) Math.min(file.length(), limit)];
            int total = 0, read;
            while (total < bytes.length && (read = in.read(bytes, total, bytes.length - total)) > 0) total += read;
            return new String(bytes, 0, total, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "";
        }
    }

    private static void writeText(File file, String text) throws IOException {
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }
}
