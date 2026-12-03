package net.brawlonline.emissary;

/**
 * The launcher's IPC main endpoints on Android, by name (launcher/src/.../ipc.ts). Filled in as the screens that use
 * them are brought up; LauncherBridge logs the ones still missing.
 */
final class LauncherEndpoints {
    private LauncherEndpoints() {}

    static void register(LauncherBridge bridge) {
        bridge.handle("android:httpStream", payload -> LauncherHttp.stream(bridge, payload));
        bridge.handle("android:httpAbort", LauncherHttp::abort);
        LauncherGame.register(bridge);
        // launcher/src/settings/ipc.ts
        bridge.handle("updateSettings", payload -> {
            final org.json.JSONArray updates = payload.getJSONArray("updates");
            bridge.settings.update(updates);
            final org.json.JSONObject event = new org.json.JSONObject();
            event.put("updates", updates);
            bridge.emit("settings_settingChanged", event);
            return success();
        });
    }

    static org.json.JSONObject success() throws org.json.JSONException {
        return new org.json.JSONObject().put("success", true);
    }
}
