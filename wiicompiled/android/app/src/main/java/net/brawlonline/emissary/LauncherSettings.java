package net.brawlonline.emissary;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

/**
 * The launcher's settings (launcher/src/settings): only what was changed, in files/launcher-settings.json, as
 * {root keys..., "settings": {...}}; the page merges it over the desktop's defaults (src/android/default_settings.ts).
 */
final class LauncherSettings {
    /** launcher/src/settings/types.ts RootSettingsSchema: every other key lives under "settings". */
    private static final Set<String> ROOT_KEYS = new HashSet<>(Arrays.asList(
            "accounts", "modBuilds", "modsController", "modRoomGames", "modsHashVersion", "previousVersion",
            "pendingUpdateVersion", "lastRunVersion", "changelogPending", "changelogSeenAt", "rendererStorageMoved"));

    private final File file;
    private JSONObject stored;

    LauncherSettings(Context context) {
        file = new File(context.getFilesDir(), "launcher-settings.json");
        stored = load();
    }

    private JSONObject load() {
        try {
            if (file.isFile()) return new JSONObject(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8));
        } catch (Exception ignored) {
        }
        return new JSONObject();
    }

    synchronized JSONObject get() {
        return stored;
    }

    /** One root-level or nested setting's current stored value (null when only the default applies). */
    synchronized Object value(String key) {
        if (ROOT_KEYS.contains(key)) return stored.opt(key);
        final JSONObject settings = stored.optJSONObject("settings");
        return settings == null ? null : settings.opt(key);
    }

    /** SettingsManager.updateSettings: [{key, value}], each root-level or under "settings". */
    synchronized void update(JSONArray updates) throws JSONException, IOException {
        for (int i = 0; i < updates.length(); ++i) {
            final JSONObject update = updates.getJSONObject(i);
            final String key = update.getString("key");
            final Object value = update.opt("value");
            if (ROOT_KEYS.contains(key)) {
                stored.put(key, value == null ? JSONObject.NULL : value);
            } else {
                JSONObject settings = stored.optJSONObject("settings");
                if (settings == null) {
                    settings = new JSONObject();
                    stored.put("settings", settings);
                }
                settings.put(key, value == null ? JSONObject.NULL : value);
            }
        }
        save();
    }

    synchronized void putRoot(String key, Object value) throws IOException, JSONException {
        stored.put(key, value);
        save();
    }

    private void save() throws IOException {
        final File partial = new File(file.getPath() + ".partial");
        try (FileOutputStream out = new FileOutputStream(partial)) {
            out.write(stored.toString().getBytes(StandardCharsets.UTF_8));
        }
        if (!partial.renameTo(file)) throw new IOException("cannot write " + file);
    }
}
