package net.brawlonline.emissary;

import android.content.Context;
import android.content.SharedPreferences;
import android.system.ErrnoException;
import android.system.Os;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Brawl Online on Android: what the desktop launcher does before it starts EmissaryRecomp for Play
 * (brawlonline.net launcher/src/dolphin/emissary/launch.ts, docs/design/brawl-recompiled.md §8.2),
 * done by the app itself, since there is no launcher on a phone.
 *
 * <ul>
 * <li>The online SD card: P+'s card with Brawl Online's game plugin on it (the launcher's
 * <code>netplay/pponline-sd/sd.raw</code>, which has <code>/Project+/pf/plugins/PPOnline.rel</code>),
 * imported as files/sd.raw and opened read-only (BRAWL_SD_VOLATILE_WRITES=1, as Dolphin's
 * WiiSDCardAllowWrites=False).</li>
 * <li>Its netplay codeset, <code>/Project+/NETPLAY.GCT</code> + <code>gc.txt</code>, as files/Codes: the
 * runtime installs codes itself; offline, P+'s own <code>RSBE01.GCT</code> goes there instead.</li>
 * <li>The Brawl save template (P+'s <code>Sys/NetplaySave</code>, the launcher's
 * <code>netplay/User/NetplaySave</code>) copied fresh into files/NAND at each online start: unlocks and rules
 * are part of the match setup both players' games compare. The player's own offline saves are moved
 * aside (files/NAND.offline) meanwhile and back for an offline start.</li>
 * <li>The core's User folder, files/User (BRAWL_ONLINE_CORE): Config/Dolphin.ini's [Online] settings,
 * Online/user.json (the account: uid, playKey, connect code), Logs/, the replays. The account comes from
 * signing in here ({@link #signIn}) or from the PC's launcher (tools/android/online.ps1).</li>
 * </ul>
 *
 * The version the servers hold the game to is the core's (brawl_online.lock's appVersion, built in), sent
 * with platform "android"; signing in needs no version.
 */
final class Online {
    private static final String TAG = "Emissary";
    static final String NETPLAY_CODESET = "/Project+/NETPLAY.GCT";
    static final String GECKO_CONFIG = "/Project+/gc.txt";
    static final String OFFLINE_CODESET = "/Project+/RSBE01.GCT";
    static final String PLUGIN = "/Project+/pf/plugins/PPOnline.rel";
    static final String DEFAULT_ACCOUNTS_URL = "https://brawlonline.net";
    private static final String PREFS = "online", PREF_ENABLED = "enabled";

    private Online() {}

    static File userDir(Context c) { return new File(GameActivity.dataDir(c), "User"); }

    static File userJson(Context c) { return new File(userDir(c), "Online/user.json"); }

    static File sysDir(Context c) { return new File(GameActivity.runtimeDir(c), "Sys"); }

    static File netplaySave(Context c) { return new File(GameActivity.dataDir(c), "NetplaySave"); }

    static File card(Context c) { return new File(GameActivity.dataDir(c), "sd.raw"); }

    /** Written when an imported card has the plugin and the netplay codeset (the card's check is slow to repeat). */
    static File onlineCardMarker(Context c) { return new File(GameActivity.dataDir(c), "sd.raw.online"); }

    static boolean hasOnlineCard(Context c) { return card(c).isFile() && onlineCardMarker(c).isFile(); }

    /** The template holds title/00010000/52534245 (Brawl's save) under NetplaySave. */
    static boolean hasNetplaySave(Context c) {
        return new File(netplaySave(c), "title/00010000/52534245").isDirectory();
    }

    static boolean signedIn(Context c) { return account(c) != null; }

    /** user.json's {displayName, connectCode}, or null when there is no readable account. */
    static String[] account(Context c) {
        try {
            final JSONObject o = new JSONObject(readText(userJson(c)));
            if (o.optString("uid").isEmpty() || o.optString("playKey").isEmpty()) return null;
            return new String[] {o.optString("displayName"), o.optString("connectCode")};
        } catch (JSONException | IOException e) {
            return null;
        }
    }

    /** What online play still needs, or "" when it can start. */
    static String missing(Context c) {
        final StringBuilder s = new StringBuilder();
        if (!hasOnlineCard(c)) s.append("the Brawl Online SD card");
        if (!hasNetplaySave(c)) s.append(s.length() > 0 ? ", " : "").append("the netplay save (NetplaySave)");
        if (!signedIn(c)) s.append(s.length() > 0 ? ", " : "").append("a signed-in account");
        return s.toString();
    }

    static boolean enabled(Context c) {
        return c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(PREF_ENABLED, true);
    }

    static void setEnabled(Context c, boolean on) {
        c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(PREF_ENABLED, on).apply();
    }

    /** Whether this start plays online: chosen, and everything is there. */
    static boolean active(Context c) { return enabled(c) && missing(c).isEmpty(); }

    // --- the card --------------------------------------------------------------------------------

    /**
     * After a card is imported: whether it is Brawl Online's (the plugin and the netplay codeset on it).
     * Remembered in {@link #onlineCardMarker}.
     */
    static boolean checkCard(Context c) throws IOException {
        final File marker = onlineCardMarker(c);
        //noinspection ResultOfMethodCallIgnored
        marker.delete();
        if (!card(c).isFile()) return false;
        try (Fat32Image image = new Fat32Image(card(c))) {
            final byte[] plugin = image.readFile(PLUGIN);
            final byte[] codes = image.readFile(NETPLAY_CODESET);
            if (plugin == null || codes == null) return false;
            writeText(marker, "plugin " + plugin.length + " bytes\n");
            return true;
        }
    }

    // --- each start ------------------------------------------------------------------------------

    /**
     * Sets up files/ for this start, online or not, and the launch environment (Os.setenv, and launch.env for
     * a runtime under a native bridge, which Os.setenv does not reach: runtime/src/main.cpp).
     */
    static void prepareLaunch(Context c, String replayComm) throws IOException {
        final boolean online = active(c);
        final boolean playback = online && replayComm != null && !replayComm.isEmpty();
        final File data = GameActivity.dataDir(c);
        installCodes(c, online);
        swapNand(c, online);
        final StringBuilder env = new StringBuilder("# written by the app at each start (Online.java)\n");
        if (online) {
            prepareUserFolder(c);
            setGameConfig(c);
            env.append("BRAWL_ONLINE_CORE=").append(userDir(c).getAbsolutePath()).append('\n');
            env.append("BRAWL_SD_VOLATILE_WRITES=1\n");
            // Dolphin's Common needs Sys/ named on Android (core/compat/src/Compat.cpp): the APK's, unpacked.
            env.append("BRAWL_ONLINE_SYS_DIR=").append(sysDir(c).getAbsolutePath()).append('\n');
            // The launcher's playback (a spectated game, a replay), as the desktop's starts EmissaryRecomp.
            if (playback) env.append("BRAWL_ONLINE_REPLAY_COMM=").append(replayComm).append('\n');
        }
        // A developer's own variables (AURORA_GFX_FLAGS, NSMBW_LOG_FPS, ...): files/data/debug.env, NAME=value lines, kept
        // across starts (adb: run-as ... to write it). launch.env is rewritten each start; SDL_main reads it.
        final File debugEnv = new File(data, "debug.env");
        if (debugEnv.isFile()) {
            env.append("# from debug.env\n").append(readText(debugEnv)).append('\n');
            Log.i(TAG, "debug.env added to the launch environment");
        }
        writeText(new File(data, "launch.env"), env.toString());
        try {
            if (online) {
                Os.setenv("BRAWL_ONLINE_CORE", userDir(c).getAbsolutePath(), true);
                Os.setenv("BRAWL_SD_VOLATILE_WRITES", "1", true);
                Os.setenv("BRAWL_ONLINE_SYS_DIR", sysDir(c).getAbsolutePath(), true);
                if (playback) Os.setenv("BRAWL_ONLINE_REPLAY_COMM", replayComm, true);
                else Os.unsetenv("BRAWL_ONLINE_REPLAY_COMM");
            } else {
                Os.unsetenv("BRAWL_ONLINE_REPLAY_COMM");
                Os.unsetenv("BRAWL_ONLINE_CORE");
                Os.unsetenv("BRAWL_SD_VOLATILE_WRITES");
                Os.unsetenv("BRAWL_ONLINE_SYS_DIR");
            }
        } catch (ErrnoException e) {
            throw new IOException("cannot set the launch environment: " + e.getMessage());
        }
        Log.i(TAG, playback ? "starting a playback of " + replayComm
                 : online ? "starting online (Brawl Online core, " + userDir(c) + ")"
                          : "starting offline" + (enabled(c) ? " (online needs " + missing(c) + ")" : ""));
    }

    /** files/Codes from the card: the netplay codeset online, P+'s own offline. */
    private static void installCodes(Context c, boolean online) throws IOException {
        if (!card(c).isFile()) return;
        final File codes = new File(GameActivity.dataDir(c), "Codes");
        final byte[] gct, gc;
        try (Fat32Image image = new Fat32Image(card(c))) {
            gct = image.readFile(online ? NETPLAY_CODESET : OFFLINE_CODESET);
            gc = image.readFile(GECKO_CONFIG);
        }
        if (gct == null) return;  // a card without that codeset: leave what is there
        //noinspection ResultOfMethodCallIgnored
        codes.mkdirs();
        write(new File(codes, "RSBE01.gct"), gct);
        final File gcTxt = new File(codes, "gc.txt");
        if (gc != null) write(gcTxt, gc);
        else //noinspection ResultOfMethodCallIgnored
            gcTxt.delete();
    }

    /**
     * Online: the player's NAND moves to NAND.offline (once) and the template is copied in fresh, as the
     * launcher replaces UserData/NAND before each start. Offline: the online copy goes, the player's comes back.
     */
    private static void swapNand(Context c, boolean online) throws IOException {
        final File data = GameActivity.dataDir(c);
        final File nand = new File(data, "NAND"), aside = new File(data, "NAND.offline");
        final File marker = new File(nand, ".netplay-save");
        if (online) {
            if (nand.exists() && !marker.exists()) {
                if (aside.exists()) throw new IOException(aside + " is in the way of the player's saves");
                if (!nand.renameTo(aside)) throw new IOException("cannot move " + nand + " aside");
            }
            deleteRecursively(nand);
            copyTree(netplaySave(c), nand);
            writeText(marker, "a copy of NetplaySave, replaced at every online start\n");
        } else if (marker.exists()) {
            deleteRecursively(nand);
            if (aside.exists() && !aside.renameTo(nand)) throw new IOException("cannot move " + aside + " back");
        }
    }

    /** files/User: the folders the core uses, and Dolphin.ini's [Online] (kept when there is one). */
    private static void prepareUserFolder(Context c) throws IOException {
        final File user = userDir(c);
        for (String sub : new String[] {"Config", "Online", "Logs", "Replays"}) {
            //noinspection ResultOfMethodCallIgnored
            new File(user, sub).mkdirs();
        }
        // Logs/dolphin.log, as the launcher's LOGGING_CONFIG_ARGS give every Play (netplay_args.ts).
        writeText(new File(user, "Config/Logger.ini"), "[Options]\n"
                + "WriteToFile = True\nWriteToConsole = False\nVerbosity = 4\n"
                + "[Logs]\n"
                + "Brawlback = True\nNETPLAY = True\nMASTER = True\nBOOT = True\nCORE = True\nOSREPORT = True\n");
        final File ini = new File(user, "Config/Dolphin.ini");
        if (!ini.isFile()) {
            writeText(ini, "[Online]\n"
                    + "ReplayDir = " + new File(user, "Replays").getAbsolutePath() + "\n"
                    + "SaveReplays = True\n"
                    // A phone adds frames of its own (touch, Bluetooth, a slower CPU): 3 frames of delay keeps
                    // rollbacks rare against a PC; the player can still change it.
                    + "InputDelay = 3\n"
                    + "Music = True\n"
                    + "StreamGames = True\n"
                    + "DisableChat = False\n"
                    + "PotatoMode = False\n");
        }
    }

    /** Config.toml: the game's own 16:9 mode, as the launcher sets for online play (emissaryConfig in launch.ts). */
    private static void setGameConfig(Context c) throws IOException {
        final File config = new File(GameActivity.dataDir(c), "Config.toml");
        String text = readTextOrEmpty(config);
        text = setTomlValue(text, "video", "widescreen", "true");
        if (Pattern.compile("(?m)^\\s*aspect_mode\\s*=\\s*0\\s*$").matcher(text).find()) {
            text = setTomlValue(text, "video", "aspect_mode", "1");
        }
        writeText(config, text.endsWith("\n") ? text : text + "\n");
    }

    /** `key = value` in [section] of a TOML text (adding either), every other line as it was (launch.ts setTomlValue). */
    static String setTomlValue(String text, String section, String key, String value) {
        final String entry = key + " = " + value;
        final java.util.List<String> lines = new java.util.ArrayList<>(java.util.Arrays.asList(
                text.isEmpty() ? new String[0] : text.split("\r?\n", -1)));
        int start = -1;
        for (int i = 0; i < lines.size(); i++) {
            if (lines.get(i).trim().equals("[" + section + "]")) {
                start = i;
                break;
            }
        }
        if (start < 0) {
            while (!lines.isEmpty() && lines.get(lines.size() - 1).trim().isEmpty()) lines.remove(lines.size() - 1);
            if (!lines.isEmpty()) lines.add("");
            lines.add("[" + section + "]");
            lines.add(entry);
            lines.add("");
            return String.join("\n", lines);
        }
        int end = lines.size();
        for (int i = start + 1; i < lines.size(); i++) {
            if (lines.get(i).trim().startsWith("[")) {
                end = i;
                break;
            }
        }
        final Pattern keyLine = Pattern.compile("^\\s*" + Pattern.quote(key) + "\\s*=");
        for (int i = start + 1; i < end; i++) {
            if (keyLine.matcher(lines.get(i)).find()) {
                lines.set(i, entry);
                return String.join("\n", lines);
            }
        }
        int at = end;
        while (at > start + 1 && lines.get(at - 1).trim().isEmpty()) at--;
        lines.add(at, entry);
        return String.join("\n", lines);
    }

    // --- the account -----------------------------------------------------------------------------

    /** The accounts service: Dolphin.ini's [Online] AccountsUrl when set (staging), else Brawl Online's. */
    static String accountsUrl(Context c) {
        try {
            final Matcher m = Pattern.compile("(?m)^\\s*AccountsUrl\\s*=\\s*(\\S+)\\s*$")
                    .matcher(readText(new File(userDir(c), "Config/Dolphin.ini")));
            if (m.find()) return m.group(1).replaceAll("/+$", "");
        } catch (IOException ignored) {
        }
        return DEFAULT_ACCOUNTS_URL;
    }

    /**
     * Signs in as the launcher does (accounts API: POST /v1/auth/login), writes the answer's user.json (the
     * account's uid, play key, connect code and name, exactly as the launcher writes it), then ends the
     * session again: the game needs only user.json, whose play key does not depend on a session.
     * Returns "name (CODE)"; throws with the server's message.
     */
    static String signIn(Context c, String email, String password) throws IOException {
        final JSONObject body = new JSONObject();
        try {
            body.put("email", email);
            body.put("password", password);
        } catch (JSONException e) {
            throw new IOException(e);
        }
        final String base = accountsUrl(c);
        final JSONObject response = request(c, "POST", base + "/v1/auth/login", null, body.toString());
        final String token = response.optString("sessionToken");
        final JSONObject user = response.optJSONObject("user");
        final JSONObject userJson = user == null ? null : user.optJSONObject("userJson");
        try {
            if (userJson == null) {
                throw new IOException(user != null && !user.optBoolean("emailVerified", true)
                        ? "Verify your email first (the link in Brawl Online's email), then sign in again."
                        : "This account can't play online yet: pick a connect code in Brawl Online's launcher first.");
            }
            final File file = userJson(c);
            //noinspection ResultOfMethodCallIgnored
            file.getParentFile().mkdirs();
            writeText(file, userJson.toString(2));
        } catch (JSONException e) {
            throw new IOException(e);
        } finally {
            if (!token.isEmpty()) {
                try {
                    request(c, "POST", base + "/v1/auth/logout", token, null);
                } catch (IOException e) {
                    Log.w(TAG, "signing in: ending the session failed: " + e.getMessage());
                }
            }
        }
        return userJson.optString("displayName") + " (" + userJson.optString("connectCode") + ")";
    }

    /** Signing out: user.json goes, as the game's own log out does. */
    static void signOut(Context c) {
        //noinspection ResultOfMethodCallIgnored
        userJson(c).delete();
    }

    private static JSONObject request(Context c, String method, String url, String token, String json) throws IOException {
        final HttpURLConnection http = (HttpURLConnection) new URL(url).openConnection();
        try {
            http.setRequestMethod(method);
            http.setConnectTimeout(15000);
            http.setReadTimeout(15000);
            http.setRequestProperty("Accept", "application/json");
            http.setRequestProperty("User-Agent", "EmissaryRecomp-Android/" + versionName(c));
            if (token != null) http.setRequestProperty("Authorization", "Bearer " + token);
            if (json != null) {
                http.setDoOutput(true);
                http.setRequestProperty("Content-Type", "application/json");
                try (OutputStream out = http.getOutputStream()) {
                    out.write(json.getBytes(StandardCharsets.UTF_8));
                }
            }
            final int status = http.getResponseCode();
            final InputStream in = status >= 400 ? http.getErrorStream() : http.getInputStream();
            final String text = in == null ? "" : new String(readAll(in), StandardCharsets.UTF_8);
            JSONObject o;
            try {
                o = text.trim().isEmpty() ? new JSONObject() : new JSONObject(text);
            } catch (JSONException e) {
                o = new JSONObject();
            }
            if (status >= 400) {
                final String message = o.optString("message");
                throw new IOException(!message.isEmpty() ? message
                        : status == 429 ? "Too many tries: wait a minute and try again." : "The server answered " + status + ".");
            }
            return o;
        } catch (java.net.UnknownHostException e) {
            throw new IOException("No connection to " + new URL(url).getHost() + ".");
        } finally {
            http.disconnect();
        }
    }

    private static String versionName(Context c) {
        try {
            return c.getPackageManager().getPackageInfo(c.getPackageName(), 0).versionName;
        } catch (Exception e) {
            return "unknown";
        }
    }

    // --- files -----------------------------------------------------------------------------------

    static void copyTree(File from, File to) throws IOException {
        if (from.isDirectory()) {
            if (!to.mkdirs() && !to.isDirectory()) throw new IOException("cannot create " + to);
            final File[] children = from.listFiles();
            if (children != null) for (File child : children) copyTree(child, new File(to, child.getName()));
            return;
        }
        try (InputStream in = new FileInputStream(from); OutputStream out = new FileOutputStream(to)) {
            final byte[] buffer = new byte[1 << 16];
            int n;
            while ((n = in.read(buffer)) > 0) out.write(buffer, 0, n);
        }
    }

    static void deleteRecursively(File file) {
        final File[] children = file.listFiles();
        if (children != null) for (File child : children) deleteRecursively(child);
        //noinspection ResultOfMethodCallIgnored
        file.delete();
    }

    private static byte[] readAll(InputStream in) throws IOException {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();
        final byte[] buffer = new byte[8192];
        int n;
        while ((n = in.read(buffer)) > 0) out.write(buffer, 0, n);
        return out.toByteArray();
    }

    private static String readText(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            return new String(readAll(in), StandardCharsets.UTF_8);
        }
    }

    private static String readTextOrEmpty(File file) {
        try {
            return file.isFile() ? readText(file) : "";
        } catch (IOException e) {
            return "";
        }
    }

    static void writeText(File file, String text) throws IOException {
        write(file, text.getBytes(StandardCharsets.UTF_8));
    }

    static void write(File file, byte[] bytes) throws IOException {
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(bytes);
        }
    }
}
