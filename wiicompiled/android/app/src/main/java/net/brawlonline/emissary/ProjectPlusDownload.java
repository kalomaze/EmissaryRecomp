package net.brawlonline.emissary;

import android.content.Context;
import android.util.Log;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.zip.CRC32;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/**
 * Gets Brawl Online's SD card on the phone, without a PC: what the desktop launcher does at its first Play
 * (brawlonline.net launcher/src/dolphin/install/pplus_release.ts, then sd_card.ts).
 *
 * <ol>
 * <li>From Project+'s own release (the launcher's pinned one, PPLUS_RELEASE), only the two things the game needs:
 * <code>user/Wii/sd.raw</code> (P+'s SD card) and <code>Sys/NetplaySave/</code> (the Brawl save template). They
 * are read out of the 1.85 GB zip with HTTP ranges, the card inflated as it arrives (no copy of the zip is kept,
 * and a dropped connection carries on from where it stopped). The zip's directory is checked against its pinned
 * sha256, and every file against its CRC-32 in that directory.</li>
 * <li>Brawl Online's game plugin (PPOnline.rel, shipped in the APK beside the launcher, checked against its
 * PPOnline.json) written onto the card at <code>/Project+/pf/plugins/PPOnline.rel</code>.</li>
 * </ol>
 * The card then is files/sd.raw, as an imported one is ({@link SetupActivity}).
 */
final class ProjectPlusDownload {
    private static final String TAG = "Emissary";

    /** Project+ v3.2.1's Netplay Windows zip (the files taken from it are the same on every OS). */
    static final String RELEASE = "v3.2.1";
    private static final String URL_ZIP = "https://github.com/Project-Plus-Development-Team/Project-Plus-Dolphin/releases/download/"
            + "v3.2.1/Project%2B.v3.2.1.Netplay.Windows.zip";
    private static final long ZIP_SIZE = 1854400373L;
    private static final long DIRECTORY_OFFSET = 1854241868L;
    private static final int DIRECTORY_SIZE = 158483;
    private static final String DIRECTORY_SHA256 = "56becf48efd9d600822a63244a1be7248a5cf14cdbb37d4af8263aa4739e998e";
    private static final String CARD_ENTRY = "user/Wii/sd.raw";
    private static final String SAVE_PREFIX = "Sys/NetplaySave/";
    static final String PLUGIN_ASSET = "plugins/PPOnline.rel", PLUGIN_MANIFEST_ASSET = "plugins/PPOnline.json";

    /** Bytes downloaded and written, about: the card's compressed size, and the card. */
    static final long DOWNLOAD_BYTES = 1829086447L, CARD_BYTES = 2097152000L;

    interface Progress {
        void update(String text, long done, long total);
    }

    private ProjectPlusDownload() {}

    /** Whether this APK has the plugin to put on the card. */
    static boolean available(Context c) {
        try (InputStream in = c.getAssets().open(PLUGIN_ASSET)) {
            return in.read() >= 0;
        } catch (IOException e) {
            return false;
        }
    }

    private static final class Entry {
        String name;
        int method;
        long crc, compressedSize, size, headerOffset;
    }

    /** Gets the card and the save template, and puts the plugin on the card. Returns the card (not yet in place). */
    static File run(Context c, Progress progress, AtomicBoolean cancel) throws IOException {
        final byte[] plugin = plugin(c);
        final File data = GameActivity.dataDir(c);
        final File partial = new File(data, "sd.raw.partial");
        final long need = CARD_BYTES + (64L << 20) - (partial.isFile() ? partial.length() : 0);
        if (data.getUsableSpace() < need) {
            throw new IOException("Project+'s SD card needs " + (need >> 20) + " MB free on the phone; it has "
                    + (data.getUsableSpace() >> 20) + " MB.");
        }
        progress.update("Reading Project+ " + RELEASE + "'s release", 0, 0);
        final byte[] directory = fetch(DIRECTORY_OFFSET, DIRECTORY_SIZE);
        if (!sha256(directory).equals(DIRECTORY_SHA256)) throw new IOException("Project+'s release is not the expected one");
        final List<Entry> entries = parseDirectory(directory);
        Entry card = null;
        final List<Entry> save = new ArrayList<>();
        long saveStart = Long.MAX_VALUE, saveEnd = 0;
        for (Entry e : entries) {
            if (e.name.equals(CARD_ENTRY)) card = e;
            if (e.name.startsWith(SAVE_PREFIX)) {
                save.add(e);
                saveStart = Math.min(saveStart, e.headerOffset);
            }
        }
        if (card == null || save.isEmpty()) throw new IOException("Project+'s release has no SD card or save template");
        // The save template's files are next to each other: one request, to the next entry after them.
        for (Entry e : entries) {
            if (e.headerOffset > saveStart && !e.name.startsWith(SAVE_PREFIX)) {
                saveEnd = saveEnd == 0 ? e.headerOffset : Math.min(saveEnd, e.headerOffset);
            }
        }
        if (saveEnd == 0) saveEnd = DIRECTORY_OFFSET;

        progress.update("Getting the netplay save template", 0, 0);
        final byte[] span = fetch(saveStart, (int) (saveEnd - saveStart));
        final File saveDir = Online.netplaySave(c), savePartial = new File(data, "NetplaySave.partial");
        Online.deleteRecursively(savePartial);
        for (Entry e : save) {
            final String rel = e.name.substring(SAVE_PREFIX.length());
            if (rel.isEmpty() || rel.contains("..") || rel.startsWith("/")) continue;
            final File out = new File(savePartial, rel);
            if (e.name.endsWith("/")) {
                //noinspection ResultOfMethodCallIgnored
                out.mkdirs();
                continue;
            }
            final int at = (int) (e.headerOffset - saveStart);
            final int dataAt = at + 30 + u16(span, at + 26) + u16(span, at + 28);
            if (u32(span, at) != 0x04034b50L || dataAt + e.compressedSize > span.length) throw new IOException("bad entry " + e.name);
            final byte[] bytes = e.method == 0
                    ? java.util.Arrays.copyOfRange(span, dataAt, dataAt + (int) e.compressedSize)
                    : inflate(span, dataAt, (int) e.compressedSize, (int) e.size);
            final CRC32 crc = new CRC32();
            crc.update(bytes);
            if (bytes.length != e.size || crc.getValue() != e.crc) throw new IOException("damaged: " + e.name);
            //noinspection ResultOfMethodCallIgnored
            out.getParentFile().mkdirs();
            try (OutputStream o = new FileOutputStream(out)) {
                o.write(bytes);
            }
        }
        Online.deleteRecursively(saveDir);
        if (!savePartial.renameTo(saveDir)) throw new IOException("cannot move the netplay save into place");
        if (!Online.hasNetplaySave(c)) throw new IOException("the release's save template has no Brawl save");

        downloadCard(card, partial, progress, cancel);

        progress.update("Putting Brawl Online's plugin on the SD card", 0, 0);
        try (Fat32Image image = new Fat32Image(partial, true)) {
            image.writeFile(Online.PLUGIN, plugin);
        }
        try (Fat32Image image = new Fat32Image(partial)) {
            final byte[] back = image.readFile(Online.PLUGIN);
            if (back == null || !java.util.Arrays.equals(back, plugin)) throw new IOException("the plugin does not read back from the SD card");
            if (image.readFile(Online.NETPLAY_CODESET) == null) throw new IOException("the SD card has no netplay codeset");
        }
        Log.i(TAG, "Project+ " + RELEASE + " SD card with the plugin (" + plugin.length + " bytes) made");
        return partial;
    }

    /** The plugin in the APK, checked against its manifest (as the launcher's sd_card.ts loadPlugin does). */
    private static byte[] plugin(Context c) throws IOException {
        final byte[] plugin, manifest;
        try (InputStream in = c.getAssets().open(PLUGIN_ASSET)) {
            plugin = readAll(in);
        } catch (IOException e) {
            throw new IOException("this app was built without Brawl Online's game plugin (PPOnline.rel)");
        }
        try (InputStream in = c.getAssets().open(PLUGIN_MANIFEST_ASSET)) {
            manifest = readAll(in);
        }
        try {
            final String sha = new JSONObject(new String(manifest, StandardCharsets.UTF_8)).getString("sha256");
            if (!sha.equalsIgnoreCase(sha256(plugin))) throw new IOException("the game plugin does not match its manifest");
        } catch (org.json.JSONException e) {
            throw new IOException("the game plugin's manifest is unreadable");
        }
        return plugin;
    }

    /**
     * The card, inflated into partial as it arrives. A connection that drops is opened again from the byte it
     * stopped at (the inflater keeps its place), a few times.
     */
    private static void downloadCard(Entry card, File partial, Progress progress, AtomicBoolean cancel) throws IOException {
        if (card.method != 8) throw new IOException("unexpected compression for the SD card");
        final byte[] header = fetch(card.headerOffset, 30);
        if (u32(header, 0) != 0x04034b50L) throw new IOException("bad SD card entry");
        final long start = card.headerOffset + 30 + u16(header, 26) + u16(header, 28);
        final long end = start + card.compressedSize;
        final Inflater inflater = new Inflater(true);
        final CRC32 crc = new CRC32();
        long position = start, written = 0;
        int failures = 0;
        final byte[] in = new byte[1 << 16], out = new byte[1 << 18];
        long lastShown = 0;
        try (FileOutputStream file = new FileOutputStream(partial)) {
            while (position < end) {
                HttpURLConnection http = null;
                try {
                    http = open(position, end - 1);
                    try (InputStream body = http.getInputStream()) {
                        int n;
                        while (position < end && (n = body.read(in, 0, (int) Math.min(in.length, end - position))) > 0) {
                            if (cancel.get()) throw new IOException("cancelled");
                            position += n;
                            inflater.setInput(in, 0, n);
                            while (!inflater.needsInput() && !inflater.finished()) {
                                final int got = inflater.inflate(out);
                                if (got == 0 && inflater.needsDictionary()) throw new IOException("bad SD card data");
                                if (got == 0) break;
                                file.write(out, 0, got);
                                crc.update(out, 0, got);
                                written += got;
                            }
                            failures = 0;
                            if (position - lastShown >= (8 << 20) || position == end) {
                                lastShown = position;
                                progress.update("Downloading Project+ " + RELEASE + "'s SD card: " + ((position - start) >> 20) + " / "
                                        + (card.compressedSize >> 20) + " MB", position - start, card.compressedSize);
                            }
                        }
                    }
                } catch (DataFormatException e) {
                    throw new IOException("bad SD card data: " + e.getMessage());
                } catch (IOException e) {
                    if (cancel.get() || ++failures > 8) throw e;
                    Log.w(TAG, "Project+ download: " + e + "; again from " + position);
                    try {
                        Thread.sleep(1000L * failures);
                    } catch (InterruptedException ie) {
                        throw new IOException("interrupted");
                    }
                } finally {
                    if (http != null) http.disconnect();
                }
            }
            file.getFD().sync();
        } finally {
            inflater.end();
        }
        if (written != card.size || crc.getValue() != card.crc) {
            //noinspection ResultOfMethodCallIgnored
            partial.delete();
            throw new IOException("the SD card arrived damaged; try again");
        }
    }

    private static HttpURLConnection open(long from, long to) throws IOException {
        final HttpURLConnection http = (HttpURLConnection) new URL(URL_ZIP).openConnection();
        http.setConnectTimeout(20000);
        http.setReadTimeout(30000);
        http.setInstanceFollowRedirects(true);
        http.setRequestProperty("Range", "bytes=" + from + "-" + to);
        http.setRequestProperty("User-Agent", "BrawlOnline-Android");
        final int status = http.getResponseCode();
        if (status != 206) {
            http.disconnect();
            throw new IOException("Project+'s release answered HTTP " + status);
        }
        return http;
    }

    private static byte[] fetch(long from, int count) throws IOException {
        if (from < 0 || from + count > ZIP_SIZE) throw new IOException("outside the release");
        IOException last = null;
        for (int attempt = 0; attempt < 4; ++attempt) {
            HttpURLConnection http = null;
            try {
                http = open(from, from + count - 1);
                try (InputStream in = http.getInputStream()) {
                    final byte[] bytes = readAll(in);
                    if (bytes.length != count) throw new IOException("short answer from Project+'s release");
                    return bytes;
                }
            } catch (IOException e) {
                last = e;
            } finally {
                if (http != null) http.disconnect();
            }
        }
        throw last;
    }

    /** The zip's central directory: its files (sizes and offsets from Zip64 fields where they are). */
    private static List<Entry> parseDirectory(byte[] d) throws IOException {
        final List<Entry> out = new ArrayList<>();
        int p = 0;
        while (p + 46 <= d.length && u32(d, p) == 0x02014b50L) {
            final Entry e = new Entry();
            e.method = u16(d, p + 10);
            e.crc = u32(d, p + 16);
            e.compressedSize = u32(d, p + 20);
            e.size = u32(d, p + 24);
            final int nameLength = u16(d, p + 28), extraLength = u16(d, p + 30), commentLength = u16(d, p + 32);
            e.headerOffset = u32(d, p + 42);
            e.name = new String(d, p + 46, nameLength, StandardCharsets.UTF_8);
            for (int q = p + 46 + nameLength, endExtra = q + extraLength; q + 4 <= endExtra; ) {
                final int id = u16(d, q), size = u16(d, q + 2);
                if (id == 1) {
                    int b = q + 4;
                    if (e.size == 0xFFFFFFFFL) { e.size = u64(d, b); b += 8; }
                    if (e.compressedSize == 0xFFFFFFFFL) { e.compressedSize = u64(d, b); b += 8; }
                    if (e.headerOffset == 0xFFFFFFFFL) e.headerOffset = u64(d, b);
                }
                q += 4 + size;
            }
            out.add(e);
            p += 46 + nameLength + extraLength + commentLength;
        }
        if (out.isEmpty()) throw new IOException("Project+'s release has no files");
        return out;
    }

    private static byte[] inflate(byte[] src, int at, int length, int size) throws IOException {
        final Inflater inflater = new Inflater(true);
        try {
            inflater.setInput(src, at, length);
            final byte[] out = new byte[size];
            int got = 0;
            while (got < size && !inflater.finished()) {
                final int n = inflater.inflate(out, got, size - got);
                if (n == 0 && (inflater.needsInput() || inflater.needsDictionary())) break;
                got += n;
            }
            return got == size ? out : java.util.Arrays.copyOf(out, got);
        } catch (DataFormatException e) {
            throw new IOException("bad data: " + e.getMessage());
        } finally {
            inflater.end();
        }
    }

    private static byte[] readAll(InputStream in) throws IOException {
        final ByteArrayOutputStream out = new ByteArrayOutputStream();
        final byte[] buffer = new byte[1 << 16];
        int n;
        while ((n = in.read(buffer)) > 0) out.write(buffer, 0, n);
        return out.toByteArray();
    }

    static String sha256(byte[] data) {
        try {
            final byte[] digest = MessageDigest.getInstance("SHA-256").digest(data);
            final StringBuilder s = new StringBuilder();
            for (byte b : digest) s.append(String.format("%02x", b & 0xff));
            return s.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static int u16(byte[] b, int o) {
        return (b[o] & 0xff) | ((b[o + 1] & 0xff) << 8);
    }

    private static long u32(byte[] b, int o) {
        return (b[o] & 0xffL) | ((b[o + 1] & 0xffL) << 8) | ((b[o + 2] & 0xffL) << 16) | ((b[o + 3] & 0xffL) << 24);
    }

    private static long u64(byte[] b, int o) {
        return u32(b, o) | (u32(b, o + 4) << 32);
    }
}
