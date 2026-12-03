package net.brawlonline.emissary;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.os.Build;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * The launcher's game side on Android (brawlonline.net launcher/src/dolphin, main/ipc.ts): on the desktop it installs
 * and starts Dolphin or EmissaryRecomp; here the game is this app (GameActivity, in its own process), already set up
 * by SetupActivity (the disc, the online card). Play starts it; quitting it brings the launcher back
 * (LauncherActivity.onResume -> {@link #onLauncherShown}), which the launcher hears as the game closing.
 */
final class LauncherGame {
    private LauncherGame() {}

    private static volatile boolean gameStarted;
    /** What the last start was: "netplay" (Play) or "playback" (a spectated game, a replay). */
    private static volatile String gameKind = "netplay";

    static void register(LauncherBridge bridge) {
        final Context c = bridge.context();

        // --- the "Dolphin" the launcher installs: here, always installed --------------------------------------------
        bridge.handle("downloadDolphin", p -> {
            final JSONObject event = new JSONObject();
            event.put("type", "DOWNLOAD_COMPLETE");
            event.put("dolphinType", p.optString("dolphinType", "netplay"));
            event.put("dolphinVersion", versionName(c));
            bridge.emit("dolphin_dolphinEvent", event);
            return success();
        });
        bridge.handle("getDolphinPaths", p -> new JSONObject()
                .put("executable", "")
                .put("userFolder", Online.userDir(c).getAbsolutePath())
                .put("playKeyFile", Online.userJson(c).getAbsolutePath())
                .put("gameFilesFolder", GameActivity.dataDir(c).getAbsolutePath()));
        bridge.handle("getPPlusVersions", p -> new JSONObject().put("current", "").put("states", new JSONArray()));
        bridge.handle("emissary_getState", p -> emissaryState(c));
        bridge.handle("gameAssets_getState", p -> new JSONObject().put("status", "NONE").put("manifest", JSONObject.NULL));
        bridge.handle("checkForUpdate", p -> new JSONObject().put("updateAvailable", false));
        bridge.handle("requiredLauncherUpdate", p -> new JSONObject().put("version", JSONObject.NULL));
        bridge.handle("checkValidIso", p -> new JSONObject().put("path", p.optString("path")).put("valid", "VALID"));
        bridge.handle("takeBrawlLinks", p -> new JSONObject().put("links", new JSONArray()));
        bridge.handle("listNetplayNetworks", p -> new JSONObject().put("networks", new JSONArray()));
        bridge.handle("getChatKey", p -> new JSONObject().put("chatKey", JSONObject.NULL));
        bridge.handle("setChatKey", p -> new JSONObject().put("chatKey", JSONObject.NULL));
        // Configure Dolphin: the app's own settings (the setup screen: disc, card, driver).
        bridge.handle("configureDolphin", p -> {
            bridge.activity().runOnUiThread(() -> bridge.activity().startActivity(
                    new Intent(c, SetupActivity.class).putExtra("setup", true)));
            return success();
        });

        // --- the account's play key: the game's Online/user.json -------------------------------------------------
        bridge.handle("storePlayKeyFile", p -> {
            final File f = Online.userJson(c);
            //noinspection ResultOfMethodCallIgnored
            f.getParentFile().mkdirs();
            writeText(f, p.getJSONObject("key").toString(2));
            return success();
        });
        bridge.handle("checkPlayKeyExists", p -> {
            final File f = Online.userJson(c);
            boolean same = false;
            if (f.isFile()) {
                try {
                    same = new JSONObject(readText(f)).toString().equals(p.getJSONObject("key").toString());
                } catch (JSONException ignored) {
                }
            }
            return new JSONObject().put("exists", same);
        });
        bridge.handle("removePlayKeyFile", p -> {
            //noinspection ResultOfMethodCallIgnored
            Online.userJson(c).delete();
            return success();
        });

        // --- Play ------------------------------------------------------------------------------------------------
        bridge.handle("launchNetplayDolphin", p -> {
            // Without Brawl Online's card (a new phone) the game would only play offline: the setup screen gets it.
            if (!Online.hasOnlineCard(c) || !Online.hasNetplaySave(c)) {
                bridge.activity().runOnUiThread(() -> bridge.activity().startActivity(
                        new Intent(c, SetupActivity.class).putExtra("setup", true)));
                throw new IOException("Project+ is not set up on this phone yet: the setup screen can download it.");
            }
            gameStarted = true;
            gameKind = "netplay";
            bridge.activity().runOnUiThread(() -> bridge.activity().startActivity(new Intent(c, GameActivity.class)));
            return new JSONObject().put("status", "started");
        });
        // A playback (launcher/src/android/game.ts): the game plays what the comm file says (BRAWL_ONLINE_REPLAY_COMM).
        bridge.handle("android:playback", p -> {
            final File comm = new File(p.getString("comm")).getCanonicalFile();
            if (!comm.getPath().startsWith(c.getFilesDir().getCanonicalPath() + File.separator)) {
                throw new SecurityException("the comm file is outside the app's files");
            }
            gameStarted = true;
            gameKind = "playback";
            bridge.activity().runOnUiThread(() -> bridge.activity().startActivity(
                    new Intent(c, GameActivity.class).putExtra(GameActivity.EXTRA_REPLAY_COMM, comm.getPath())));
            return success();
        });
        bridge.handle("android:closeGame", p -> {
            closeGame(c);
            return success();
        });
        // The launcher is behind the game while it runs, so nothing reaches a running one.
        bridge.handle("joinRoomInGame", p -> new JSONObject().put("outcome", "not-running"));
        bridge.handle("closeNetplayIfIdle", p -> new JSONObject().put("closed", false));

        // --- logs and bug reports (main.ts sends the report itself) ------------------------------------------------
        bridge.handle("android:systemInfo", p -> new JSONObject()
                .put("appVersion", versionName(c))
                .put("platform", platform()));
        bridge.handle("android:logsZip", p -> new JSONObject()
                .put("zipBase64", Base64.encodeToString(logsZip(c), Base64.NO_WRAP)));
        bridge.handle("downloadLogs", p -> {
            final File dir = new File(c.getExternalFilesDir(null), "logs");
            //noinspection ResultOfMethodCallIgnored
            dir.mkdirs();
            final File zip = new File(dir, "brawl-online-logs-"
                    + new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date()) + ".zip");
            try (FileOutputStream out = new FileOutputStream(zip)) {
                out.write(logsZip(c));
            }
            return new JSONObject().put("path", zip.getAbsolutePath());
        });

        // --- desktop-only features: answered as "not here" so their screens stay quiet ----------------------------
        // Video renders (the desktop's render Dolphin) and Other Games (Dolphin's Brawl Mods rooms).
        bridge.handle("getRenderJobs", p -> new JSONObject().put("jobs", new JSONArray()));
        bridge.handle("mods_getState", p -> new JSONObject()
                .put("builds", new JSONArray()).put("running", false).put("status", JSONObject.NULL)
                .put("lastError", JSONObject.NULL).put("controller", "gc")
                .put("controllers", new JSONObject().put("gc", new JSONArray()).put("wiimote", new JSONArray()))
                .put("hashing", new JSONObject()));
        bridge.handle("mods_refreshControllers", p -> success());
        bridge.handle("discord_setActivity", p -> success());
        bridge.handle("discord_gameState", p -> success());
        bridge.handle("projectPunch_getState", p -> new JSONObject()
                .put("folder", "").put("cardPath", "").put("installed", JSONObject.NULL)
                .put("latest", JSONObject.NULL).put("latestError", "Project Punch is not on Android yet.")
                .put("needsCard", true).put("upToDate", false).put("downloadBytes", 0)
                .put("job", JSONObject.NULL).put("running", false).put("error", JSONObject.NULL));

    }

    /** The launcher came back: after Play, the game closed (the desktop's netplay Dolphin CLOSED event). */
    static void onLauncherShown(LauncherBridge bridge) {
        if (!gameStarted || gameRunning(bridge.context())) return;
        gameStarted = false;
        try {
            final JSONObject event = new JSONObject();
            event.put("type", "CLOSED");
            event.put("dolphinType", gameKind);
            if (gameKind.equals("playback")) event.put("instanceId", "playback");
            event.put("exitCode", 0);
            bridge.emit("dolphin_dolphinEvent", event);
        } catch (JSONException ignored) {
        }
    }

    /** Ends the game's process (Close after spectating, a playback stopped from the launcher). */
    static void closeGame(Context c) {
        final ActivityManager am = (ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null || am.getRunningAppProcesses() == null) return;
        for (ActivityManager.RunningAppProcessInfo info : am.getRunningAppProcesses()) {
            if (info.processName.endsWith(":game")) android.os.Process.killProcess(info.pid);
        }
    }

    static boolean gameRunning(Context c) {
        final ActivityManager am = (ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null || am.getRunningAppProcesses() == null) return false;
        for (ActivityManager.RunningAppProcessInfo info : am.getRunningAppProcesses()) {
            if (info.processName.endsWith(":game")) return true;
        }
        return false;
    }

    /** dolphin/emissary/types.ts EmissaryState: the game is this app, installed with it. */
    private static JSONObject emissaryState(Context c) throws JSONException {
        final boolean disc = new File(GameActivity.gameDir(c), "sys/main.dol").isFile();
        final JSONObject installed = new JSONObject()
                .put("version", versionName(c))
                .put("programBytes", 0)
                .put("installedAt", "")
                .put("playsOnline", Online.hasOnlineCard(c))
                .put("brawlOnline", JSONObject.NULL);
        return new JSONObject()
                .put("status", gameRunning(c) ? "running" : disc ? "ready" : "needsDisc")
                .put("folder", GameActivity.dataDir(c).getAbsolutePath())
                .put("supported", true)
                .put("installed", installed)
                .put("gameFiles", disc ? new JSONObject().put("bytes", 0) : JSONObject.NULL)
                .put("gameFilesCurrent", disc)
                .put("discReady", disc)
                .put("latest", JSONObject.NULL)
                .put("latestError", JSONObject.NULL)
                .put("upToDate", true)
                .put("downloadBytes", 0)
                .put("diskBytes", 0)
                .put("staged", JSONObject.NULL)
                .put("job", JSONObject.NULL)
                .put("running", gameRunning(c))
                .put("error", JSONObject.NULL);
    }

    static String platform() {
        return "Android " + Build.VERSION.RELEASE + " (" + Build.MANUFACTURER + " " + Build.MODEL + ", "
                + Build.SOC_MODEL + ") arm64";
    }

    static String versionName(Context c) {
        try {
            final PackageInfo info = c.getPackageManager().getPackageInfo(c.getPackageName(), 0);
            return info.versionName != null ? info.versionName : "android";
        } catch (Exception e) {
            return "android";
        }
    }

    // --- the logs zip -------------------------------------------------------------------------------------------

    private static final int MAX_FILE_BYTES = 8 << 20;

    /**
     * What a desktop report carries, from the phone (main/logs_archive.ts): system.txt, the core's logs
     * (User/Logs), its config with the account's secrets left out, the app's logcat.
     */
    static byte[] logsZip(Context c) throws IOException {
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ZipOutputStream zip = new ZipOutputStream(bytes)) {
            add(zip, "system.txt", systemText(c).getBytes(StandardCharsets.UTF_8));
            final File logs = new File(Online.userDir(c), "Logs");
            final File[] files = logs.listFiles();
            if (files != null) {
                for (File f : files) {
                    if (f.isFile()) add(zip, "emissary-recomp/Logs/" + f.getName(), tail(f));
                }
            }
            final File ini = new File(Online.userDir(c), "Config/Dolphin.ini");
            if (ini.isFile()) add(zip, "emissary-recomp/Config/Dolphin.ini", redactIni(readText(ini)).getBytes(StandardCharsets.UTF_8));
            final File config = new File(GameActivity.dataDir(c), "Config.toml");
            if (config.isFile()) add(zip, "emissary-recomp/Config.toml", tail(config));
            add(zip, "logcat.txt", logcat());
        }
        return bytes.toByteArray();
    }

    private static String systemText(Context c) {
        final ActivityManager.MemoryInfo mem = new ActivityManager.MemoryInfo();
        final ActivityManager am = (ActivityManager) c.getSystemService(Context.ACTIVITY_SERVICE);
        if (am != null) am.getMemoryInfo(mem);
        return "App: " + versionName(c) + "\n"
                + "Platform: " + platform() + "\n"
                + "Device: " + Build.MANUFACTURER + " " + Build.MODEL + " (" + Build.DEVICE + ")\n"
                + "Hardware: " + Build.HARDWARE + " / " + Build.SOC_MANUFACTURER + " " + Build.SOC_MODEL + "\n"
                + "Android: " + Build.VERSION.RELEASE + " (SDK " + Build.VERSION.SDK_INT + ")\n"
                + "Memory: " + (mem.totalMem >> 20) + " MB total, " + (mem.availMem >> 20) + " MB available\n"
                + "Online card: " + Online.hasOnlineCard(c) + "\n"
                + "Signed in: " + Online.signedIn(c) + "\n";
    }

    /** Dolphin.ini without anything secret-looking (keys, tokens, passwords). */
    static String redactIni(String text) {
        final StringBuilder out = new StringBuilder();
        for (String line : text.split("\n", -1)) {
            final String key = line.contains("=") ? line.substring(0, line.indexOf('=')).trim().toLowerCase(Locale.US) : "";
            if (key.contains("key") || key.contains("token") || key.contains("password") || key.contains("secret")) {
                out.append(line, 0, line.indexOf('=') + 1).append(" <redacted>");
            } else {
                out.append(line);
            }
            out.append('\n');
        }
        return out.toString();
    }

    private static byte[] logcat() {
        try {
            final Process proc = new ProcessBuilder("logcat", "-d", "-t", "4000").redirectErrorStream(true).start();
            try (InputStream in = proc.getInputStream()) {
                return readAll(in, MAX_FILE_BYTES);
            }
        } catch (IOException e) {
            return ("logcat failed: " + e).getBytes(StandardCharsets.UTF_8);
        }
    }

    private static byte[] tail(File f) throws IOException {
        try (FileInputStream in = new FileInputStream(f)) {
            final long skip = f.length() - MAX_FILE_BYTES;
            if (skip > 0) //noinspection ResultOfMethodCallIgnored
                in.skip(skip);
            return readAll(in, MAX_FILE_BYTES);
        }
    }

    private static byte[] readAll(InputStream in, int limit) throws IOException {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();
        final byte[] buf = new byte[16384];
        for (int n; (n = in.read(buf)) > 0 && out.size() < limit; ) out.write(buf, 0, n);
        return out.toByteArray();
    }

    private static void add(ZipOutputStream zip, String name, byte[] data) throws IOException {
        zip.putNextEntry(new ZipEntry(name));
        zip.write(data);
        zip.closeEntry();
    }

    private static JSONObject success() throws JSONException {
        return new JSONObject().put("success", true);
    }

    static String readText(File f) throws IOException {
        return new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
    }

    static void writeText(File f, String text) throws IOException {
        try (FileOutputStream out = new FileOutputStream(f)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }
}
