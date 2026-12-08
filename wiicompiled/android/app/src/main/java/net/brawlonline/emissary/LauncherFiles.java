package net.brawlonline.emissary;

import android.content.Context;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The launcher page's `fs` (brawlonline.net launcher/src/android/modules/fs.ts), inside the app's own folders only
 * (files/ and the cache), for the desktop main-process modules that run in the page: accounts' sessions, social's
 * chat history and shared files, spectate's live game file. Binary data travels as base64.
 */
final class LauncherFiles {
    private LauncherFiles() {}

    private static final Map<Integer, FileOutputStream> handles = new ConcurrentHashMap<>();
    private static final Map<Integer, RandomAccessFile> readers = new ConcurrentHashMap<>();
    private static final AtomicInteger nextHandle = new AtomicInteger(1);

    static JSONObject handle(Context context, JSONObject request) throws JSONException {
        final JSONObject answer = new JSONObject();
        try {
            final String op = request.getString("op");
            switch (op) {
                case "hwrite": {
                    final FileOutputStream out = handles.get(request.getInt("handle"));
                    if (out == null) return fail(answer, "EBADF", "no such file handle");
                    out.write(bytes(request));
                    return ok(answer);
                }
                case "hclose": {
                    final FileOutputStream out = handles.remove(request.getInt("handle"));
                    if (out != null) out.close();
                    final RandomAccessFile in = readers.remove(request.getInt("handle"));
                    if (in != null) in.close();
                    return ok(answer);
                }
                case "hread": {
                    final RandomAccessFile in = readers.get(request.getInt("handle"));
                    if (in == null) return fail(answer, "EBADF", "no such file handle");
                    final int length = Math.max(0, Math.min(request.getInt("length"), 16 << 20));
                    final long position = request.optLong("position", -1);
                    if (position >= 0) in.seek(position);
                    final byte[] buf = new byte[length];
                    int got = 0;
                    for (int n; got < length && (n = in.read(buf, got, length - got)) > 0; ) got += n;
                    answer.put("data", Base64.encodeToString(buf, 0, got, Base64.NO_WRAP));
                    return ok(answer);
                }
                case "hstat": {
                    final RandomAccessFile in = readers.get(request.getInt("handle"));
                    if (in == null) return fail(answer, "EBADF", "no such file handle");
                    answer.put("data", new JSONObject().put("size", in.length()).put("mtimeMs", 0).put("file", true).put("dir", false));
                    return ok(answer);
                }
                default:
                    break;
            }
            final File file = inside(context, request.getString("path"));
            switch (op) {
                case "read":
                    if (!file.isFile()) return fail(answer, "ENOENT", "no such file: " + file);
                    final byte[] data = Files.readAllBytes(file.toPath());
                    answer.put("data", request.optBoolean("binary")
                            ? Base64.encodeToString(data, Base64.NO_WRAP)
                            : new String(data, StandardCharsets.UTF_8));
                    break;
                case "write":
                case "append": {
                    final File parent = file.getParentFile();
                    if (parent != null && !parent.isDirectory()) return fail(answer, "ENOENT", "no such folder: " + parent);
                    try (FileOutputStream out = new FileOutputStream(file, op.equals("append"))) {
                        out.write(bytes(request));
                    }
                    break;
                }
                case "exists":
                    answer.put("data", String.valueOf(file.exists()));
                    break;
                case "stat":
                    if (!file.exists()) return fail(answer, "ENOENT", "no such file: " + file);
                    answer.put("data", new JSONObject()
                            .put("size", file.length())
                            .put("mtimeMs", file.lastModified())
                            .put("file", file.isFile())
                            .put("dir", file.isDirectory()));
                    break;
                case "readdir": {
                    final String[] names = file.list();
                    if (names == null) return fail(answer, "ENOENT", "no such folder: " + file);
                    final JSONArray list = new JSONArray();
                    for (String n : names) list.put(n);
                    answer.put("data", list);
                    break;
                }
                case "mkdir":
                    //noinspection ResultOfMethodCallIgnored
                    file.mkdirs();
                    if (!file.isDirectory()) return fail(answer, "EEXIST", "not a folder: " + file);
                    break;
                case "mkdtemp": {
                    final File dir = inside(context, file.getPath() + UUID.randomUUID().toString().substring(0, 6));
                    if (!dir.mkdirs()) return fail(answer, "EIO", "cannot make " + dir);
                    answer.put("data", dir.getAbsolutePath());
                    break;
                }
                case "rename": {
                    final File to = inside(context, request.getString("to"));
                    if (!file.exists()) return fail(answer, "ENOENT", "no such file: " + file);
                    if (to.exists() && !to.isDirectory() && !to.delete()) return fail(answer, "EPERM", "cannot replace " + to);
                    if (!file.renameTo(to)) return fail(answer, "EPERM", "cannot rename " + file);
                    break;
                }
                case "link": {
                    // A hard link's use here: create `to` only if it is not there yet (social/shared_files.ts).
                    final File to = inside(context, request.getString("to"));
                    if (to.exists()) return fail(answer, "EEXIST", "exists: " + to);
                    if (!file.isFile()) return fail(answer, "ENOENT", "no such file: " + file);
                    Files.copy(file.toPath(), to.toPath());
                    break;
                }
                case "delete":
                    if (!file.exists()) return fail(answer, "ENOENT", "no such file: " + file);
                    if (!file.delete()) return fail(answer, "EPERM", "cannot delete " + file);
                    break;
                case "rmdir":
                    if (!file.isDirectory()) return fail(answer, "ENOENT", "no such folder: " + file);
                    if (!file.delete()) return fail(answer, "ENOTEMPTY", "not empty: " + file);
                    break;
                case "rm":
                    if (!file.exists()) return fail(answer, "ENOENT", "no such file: " + file);
                    if (file.isDirectory() && !request.optBoolean("recursive")) return fail(answer, "EISDIR", "a folder: " + file);
                    Online.deleteRecursively(file);
                    break;
                case "open": {
                    final String flags = request.optString("flags", "r");
                    if (flags.contains("x") && file.exists()) return fail(answer, "EEXIST", "exists: " + file);
                    final int id = nextHandle.getAndIncrement();
                    if (flags.startsWith("r")) {
                        if (!file.isFile()) return fail(answer, "ENOENT", "no such file: " + file);
                        readers.put(id, new RandomAccessFile(file, "r"));
                    } else {
                        handles.put(id, new FileOutputStream(file, flags.startsWith("a")));
                    }
                    answer.put("data", id);
                    break;
                }
                default:
                    return fail(answer, "ENOSYS", "unknown fs op " + op);
            }
            return ok(answer);
        } catch (SecurityException e) {
            return fail(answer, "EACCES", e.getMessage());
        } catch (IOException e) {
            return fail(answer, "EIO", e.getMessage());
        }
    }

    private static byte[] bytes(JSONObject request) {
        if (request.has("dataBase64")) return Base64.decode(request.optString("dataBase64"), Base64.DEFAULT);
        return request.optString("data", "").getBytes(StandardCharsets.UTF_8);
    }

    private static JSONObject ok(JSONObject answer) throws JSONException {
        answer.put("ok", true);
        return answer;
    }

    private static JSONObject fail(JSONObject answer, String code, String message) throws JSONException {
        answer.put("ok", false);
        answer.put("code", code);
        answer.put("error", message);
        return answer;
    }

    private static File inside(Context context, String path) throws IOException {
        final File file = new File(path).getCanonicalFile();
        for (File root : new File[] {context.getFilesDir(), context.getCacheDir()}) {
            final String r = root.getCanonicalPath() + File.separator;
            if ((file.getPath() + File.separator).startsWith(r)) return file;
        }
        throw new SecurityException("outside the app's folders: " + path);
    }
}
