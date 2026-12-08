package net.brawlonline.emissary;

import java.io.Closeable;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.util.ArrayList;
import java.util.List;

import javax.crypto.Cipher;
import javax.crypto.spec.IvParameterSpec;
import javax.crypto.spec.SecretKeySpec;

/**
 * A Wii disc image (.iso, .ciso or a single-file .wbfs): decodes the container, decrypts the data partition and
 * extracts it to the layout the game reads (sys/ and files/). Port of the desktop launcher's WiiDisc.cs, reading
 * through a FileChannel so it works on a file chosen with Android's document picker.
 */
final class WiiDisc implements Closeable {
    interface Progress {
        /** Called before each file; done of total files, and the file's path ("" at the end). */
        void update(int done, int total, String path) throws IOException;
    }

    static final String GAME = "RSBE01";

    private static final byte[] COMMON_KEY = hex("EBE42A225E8593E448D9C5457381AAF7");
    private static final int CLUSTER = 0x8000, CLUSTER_DATA = 0x7C00;

    private final Container disc;
    private final byte[] titleKey;
    private final long dataBase;
    private long cachedCluster = -1;
    private byte[] cachedPlain = new byte[0];

    final String gameId;
    final int revision;
    final String title;

    WiiDisc(FileChannel channel) throws IOException {
        disc = Container.open(channel);
        final byte[] header = disc.read(0, 0x60);
        gameId = new String(header, 0, 6, StandardCharsets.US_ASCII);
        revision = header[7] & 0xff;
        title = new String(header, 0x20, 0x40, StandardCharsets.US_ASCII).replaceAll("[\\x00 ]+$", "");
        if (!gameId.matches("[0-9A-Z]{6}")) throw new IOException("This file is not a Wii disc image.");

        // Partition table: four groups of (count, table offset >> 2); type 0 is the game data.
        long dataPartition = -1;
        for (int g = 0; g < 4 && dataPartition < 0; g++) {
            final byte[] group = disc.read(0x40000 + g * 8L, 8);
            final long count = u32(group, 0), table = u32(group, 4);
            for (long i = 0; i < count && i < 64; i++) {
                final byte[] entry = disc.read((table << 2) + i * 8, 8);
                if (u32(entry, 4) == 0) {
                    dataPartition = u32(entry, 0) << 2;
                    break;
                }
            }
        }
        if (dataPartition < 0) throw new IOException("The image has no game data partition.");

        final byte[] ticket = disc.read(dataPartition, 0x2C0);
        if (ticket[0x1F1] != 0) throw new IOException("Only discs using common key 0 are supported.");
        final byte[] iv = new byte[16];
        System.arraycopy(ticket, 0x1DC, iv, 0, 8);
        titleKey = decryptCbc(COMMON_KEY, iv, ticket, 0x1BF, 16);
        dataBase = dataPartition + (u32(ticket, 0x2B8) << 2);

        final byte[] boot = readData(0, 0x20);
        if (!new String(boot, 0, 6, StandardCharsets.US_ASCII).equals(gameId) || u32(boot, 0x18) != 0x5D1C9EA3L) {
            throw new IOException("The partition did not decrypt correctly; the image is damaged or not a plain Wii disc.");
        }
    }

    /** "" when this is a disc the game runs (Brawl USA; revisions 1 and 2 differ by one byte the build accounts for). */
    String problem() {
        if (!gameId.equals(GAME)) {
            return "That is " + gameId + " (" + title + "), not Super Smash Bros. Brawl for the USA (RSBE01). Only that disc works.";
        }
        if (revision != 1 && revision != 2) {
            return "That is Super Smash Bros. Brawl USA revision " + revision + "; revisions 1 and 2 work.";
        }
        return "";
    }

    /** Writes sys/ and files/ under outDir. Returns the number of files written. */
    int extract(File outDir, Progress progress) throws IOException {
        final byte[] boot = readData(0, 0x440);
        final long dolOff = u32(boot, 0x420) << 2, fstOff = u32(boot, 0x424) << 2, fstSize = u32(boot, 0x428) << 2;
        final byte[] dolHeader = readData(dolOff, 0x100);
        long dolSize = 0;
        for (int i = 0; i < 18; i++) {
            if (u32(dolHeader, 0x90 + 4 * i) != 0) {
                dolSize = Math.max(dolSize, u32(dolHeader, 4 * i) + u32(dolHeader, 0x90 + 4 * i));
            }
        }
        final byte[] apl = readData(0x2440, 0x20);
        final long aplSize = 0x20 + u32(apl, 0x14) + u32(apl, 0x18);
        // The file table comes from the image: bounded, and every name a plain file name, so a damaged or crafted
        // image can't write outside outDir or run away with memory.
        if (fstSize < 12 || fstSize > 16 << 20) throw new IOException("the disc's file table is damaged");
        final byte[] fst = readData(fstOff, (int) fstSize);
        final long entries = u32(fst, 8);
        if (entries < 1 || entries * 12 > fst.length) throw new IOException("the disc's file table is damaged");

        final List<Entry> files = new ArrayList<>();
        walk(fst, (int) entries, 1, (int) entries, "files", 0, files);

        final String root = outDir.getCanonicalPath() + File.separator;
        final int total = files.size() + 5;
        int done = 0;
        final List<Entry> all = new ArrayList<>();
        all.add(new Entry("sys/boot.bin", 0, 0x440));
        all.add(new Entry("sys/bi2.bin", 0x440, 0x2000));
        all.add(new Entry("sys/apploader.img", 0x2440, aplSize));
        all.add(new Entry("sys/main.dol", dolOff, dolSize));
        all.add(new Entry("sys/fst.bin", fstOff, fstSize));
        all.addAll(files);
        for (Entry e : all) {
            progress.update(done, total, e.path);
            final File file = new File(outDir, e.path);
            if (!file.getCanonicalPath().startsWith(root)) throw new IOException("the disc's file table has an unsafe file name");
            final File parent = file.getParentFile();
            if (parent != null && !parent.isDirectory() && !parent.mkdirs()) throw new IOException("cannot create " + parent);
            try (OutputStream out = new FileOutputStream(file)) {
                for (long o = 0; o < e.size; o += 1 << 20) {
                    final int n = (int) Math.min(1 << 20, e.size - o);
                    out.write(readData(e.offset + o, n), 0, n);
                }
            }
            done++;
        }
        progress.update(done, total, "");
        return done;
    }

    private static final class Entry {
        final String path;
        final long offset, size;

        Entry(String path, long offset, long size) {
            this.path = path;
            this.offset = offset;
            this.size = size;
        }
    }

    private static void walk(byte[] fst, int entries, int i, int end, String dir, int depth, List<Entry> out) throws IOException {
        if (depth > 32) throw new IOException("the disc's file table is damaged");
        final int nameBase = entries * 12;
        while (i < end) {
            final int nameOff = ((fst[i * 12 + 1] & 0xff) << 16) | ((fst[i * 12 + 2] & 0xff) << 8) | (fst[i * 12 + 3] & 0xff);
            final int start = nameBase + nameOff;
            int nameEnd = -1;
            for (int k = start; k < fst.length; k++) {
                if (fst[k] == 0) {
                    nameEnd = k;
                    break;
                }
            }
            if (start >= fst.length || nameEnd < 0) throw new IOException("the disc's file table is damaged");
            final String name = new String(fst, start, nameEnd - start, StandardCharsets.UTF_8);
            if (name.isEmpty() || name.equals(".") || name.equals("..") || name.matches(".*[/\\\\:\\x00-\\x1f].*")) {
                throw new IOException("the disc's file table has an unsafe file name");
            }
            final long a = u32(fst, i * 12 + 4), b = u32(fst, i * 12 + 8);
            if (fst[i * 12] != 0) {
                if (b <= i || b > end) throw new IOException("the disc's file table is damaged");
                walk(fst, entries, i + 1, (int) b, dir + "/" + name, depth + 1, out);
                i = (int) b;
            } else {
                out.add(new Entry(dir + "/" + name, a << 2, b));
                i++;
            }
        }
    }

    /** Bytes of the decrypted data partition. */
    private byte[] readData(long off, int count) throws IOException {
        final byte[] dst = new byte[count];
        int written = 0;
        while (written < count) {
            final long ci = (off + written) / CLUSTER_DATA;
            final int o = (int) ((off + written) % CLUSTER_DATA);
            if (ci != cachedCluster) {
                final byte[] raw = disc.read(dataBase + ci * CLUSTER, CLUSTER);
                final byte[] iv = new byte[16];
                System.arraycopy(raw, 0x3D0, iv, 0, 16);
                cachedPlain = decryptCbc(titleKey, iv, raw, 0x400, CLUSTER_DATA);
                cachedCluster = ci;
            }
            final int n = Math.min(count - written, CLUSTER_DATA - o);
            System.arraycopy(cachedPlain, o, dst, written, n);
            written += n;
        }
        return dst;
    }

    private static byte[] decryptCbc(byte[] key, byte[] iv, byte[] data, int offset, int length) throws IOException {
        try {
            final Cipher aes = Cipher.getInstance("AES/CBC/NoPadding");
            aes.init(Cipher.DECRYPT_MODE, new SecretKeySpec(key, "AES"), new IvParameterSpec(iv));
            return aes.doFinal(data, offset, length);
        } catch (GeneralSecurityException e) {
            throw new IOException("AES: " + e.getMessage(), e);
        }
    }

    private static long u32(byte[] b, int o) {
        return ((b[o] & 0xffL) << 24) | ((b[o + 1] & 0xffL) << 16) | ((b[o + 2] & 0xffL) << 8) | (b[o + 3] & 0xffL);
    }

    private static byte[] hex(String s) {
        final byte[] out = new byte[s.length() / 2];
        for (int i = 0; i < out.length; i++) out[i] = (byte) Integer.parseInt(s.substring(2 * i, 2 * i + 2), 16);
        return out;
    }

    @Override
    public void close() throws IOException {
        disc.close();
    }

    /** The raw (still encrypted) disc bytes behind each container format. */
    private abstract static class Container implements Closeable {
        final FileChannel file;

        Container(FileChannel file) {
            this.file = file;
        }

        static Container open(FileChannel file) throws IOException {
            final byte[] magic = new byte[4];
            readFully(file, 0, magic, 0, 4);
            final String m = new String(magic, StandardCharsets.US_ASCII);
            final long le = ByteBuffer.wrap(magic).order(ByteOrder.LITTLE_ENDIAN).getInt() & 0xffffffffL;
            // Dolphin's compressed formats and NKit images are the usual reason a dump is refused: say how to fix it.
            if (m.equals("RVZ\u0001") || m.equals("WIA\u0001") || le == 0xB10BC001L) {
                throw new IOException("This is a Dolphin compressed image (RVZ, WIA or GCZ). In Dolphin, right-click the game, "
                        + "choose Convert File, pick ISO, and choose the .iso it makes.");
            }
            if (file.size() > 0x204) {
                final byte[] nkit = new byte[4];
                readFully(file, 0x200, nkit, 0, 4);
                if (new String(nkit, StandardCharsets.US_ASCII).equals("NKIT")) {
                    throw new IOException("This is an NKit image, which leaves out parts of the disc. Restore it to a full ISO "
                            + "with NKit's Restore tool (or Dolphin's Convert File to ISO), then choose that.");
                }
            }
            if (m.equals("WBFS")) return new Wbfs(file);
            if (m.equals("CISO")) return new Ciso(file);
            return new Iso(file);
        }

        byte[] read(long off, int count) throws IOException {
            final byte[] dst = new byte[count];
            readInto(off, dst, 0, count);
            return dst;
        }

        abstract void readInto(long off, byte[] dst, int at, int count) throws IOException;

        static void readFully(FileChannel file, long off, byte[] dst, int at, int count) throws IOException {
            final ByteBuffer buffer = ByteBuffer.wrap(dst, at, count);
            while (buffer.hasRemaining()) {
                final int n = file.read(buffer, off + (buffer.position() - at));
                if (n <= 0) throw new IOException("Disc image is truncated.");
            }
        }

        @Override
        public void close() throws IOException {
            file.close();
        }
    }

    private static final class Iso extends Container {
        Iso(FileChannel file) {
            super(file);
        }

        @Override
        void readInto(long off, byte[] dst, int at, int count) throws IOException {
            readFully(file, off, dst, at, count);
        }
    }

    /** CISO: 0x8000-byte header ("CISO", block size LE, one byte per block: 1 = stored), then the stored blocks. */
    private static final class Ciso extends Container {
        private final long blockSize;
        private final int[] stored;

        Ciso(FileChannel file) throws IOException {
            super(file);
            final byte[] h = new byte[0x8000];
            readFully(file, 0, h, 0, h.length);
            blockSize = ByteBuffer.wrap(h, 4, 4).order(ByteOrder.LITTLE_ENDIAN).getInt() & 0xffffffffL;
            if (blockSize < 0x8000 || blockSize % 0x8000 != 0) throw new IOException("Unsupported CISO block size.");
            stored = new int[0x8000 - 8];
            for (int i = 0, k = 0; i < stored.length; i++) stored[i] = h[8 + i] == 1 ? k++ : -1;
        }

        @Override
        void readInto(long off, byte[] dst, int at, int count) throws IOException {
            while (count > 0) {
                final long i = off / blockSize, o = off % blockSize;
                final int n = (int) Math.min(count, blockSize - o);
                final int idx = i < stored.length ? stored[(int) i] : -1;
                if (idx < 0) java.util.Arrays.fill(dst, at, at + n, (byte) 0);
                else readFully(file, 0x8000 + idx * blockSize + o, dst, at, n);
                off += n;
                at += n;
                count -= n;
            }
        }
    }

    /** WBFS: the first disc slot of a single-file image (split .wbf1 parts can't be opened through the picker). */
    private static final class Wbfs extends Container {
        private final long blockSize;
        private final int[] wlba;

        Wbfs(FileChannel file) throws IOException {
            super(file);
            final byte[] h = new byte[512];
            readFully(file, 0, h, 0, h.length);
            final long hdSec = 1L << h[8];
            blockSize = 1L << h[9];
            final int n = (int) (143432L * 2 * 0x8000 / blockSize);
            final byte[] table = new byte[0x100 + n * 2];
            readFully(file, hdSec, table, 0, table.length);
            wlba = new int[n];
            for (int i = 0; i < n; i++) wlba[i] = ((table[0x100 + 2 * i] & 0xff) << 8) | (table[0x101 + 2 * i] & 0xff);
        }

        @Override
        void readInto(long off, byte[] dst, int at, int count) throws IOException {
            while (count > 0) {
                final long i = off / blockSize, o = off % blockSize;
                final int n = (int) Math.min(count, blockSize - o);
                final int w = i < wlba.length ? wlba[(int) i] : 0;
                if (w == 0) java.util.Arrays.fill(dst, at, at + n, (byte) 0);
                else readFully(file, w * blockSize + o, dst, at, n);
                off += n;
                at += n;
                count -= n;
            }
        }
    }
}
