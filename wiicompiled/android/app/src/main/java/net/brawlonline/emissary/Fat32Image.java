package net.brawlonline.emissary;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;

/**
 * Just enough FAT32 to read a file out of an SD card image (Dolphin's sd.raw), and to write one into an existing
 * folder of it: the image may start with a partition table (MBR) or directly with the volume. Used to take
 * Project+'s Gecko codes (RSBE01.GCT, GC.TXT) off the card, since the runtime reads codes beside an sd.raw from
 * UserData/Codes, and to put Brawl Online's plugin on P+'s card (ProjectPlusDownload), as the launcher's
 * sd_card.ts does.
 */
final class Fat32Image implements AutoCloseable {
    private final RandomAccessFile file;
    private long base;  // the volume's offset in the image: 0 until the partition table has been read
    private final long fatOffset, dataOffset, rootCluster, fatSize, clusterCount;
    private final int clusterSize, fats, bytesPerSector, fsInfoSector;

    Fat32Image(java.io.File image) throws IOException {
        this(image, false);
    }

    Fat32Image(java.io.File image, boolean writable) throws IOException {
        file = new RandomAccessFile(image, writable ? "rw" : "r");
        long start = 0;
        base = 0;
        byte[] sector = read(0, 512);
        final boolean volume = new String(sector, 0x52, 5, StandardCharsets.US_ASCII).equals("FAT32");
        if (!volume && (sector[0x1FE] & 0xff) == 0x55 && (sector[0x1FF] & 0xff) == 0xAA) {
            start = u32(sector, 0x1C6) * 512L;  // first partition
        }
        base = start;
        sector = read(0, 512);
        if (!new String(sector, 0x52, 5, StandardCharsets.US_ASCII).equals("FAT32")) {
            file.close();
            throw new IOException("not a FAT32 SD card image");
        }
        bytesPerSector = u16(sector, 11);
        final int sectorsPerCluster = sector[13] & 0xff;
        final int reserved = u16(sector, 14);
        fats = sector[16] & 0xff;
        fatSize = u32(sector, 36);
        rootCluster = u32(sector, 44);
        fsInfoSector = u16(sector, 48);
        clusterSize = bytesPerSector * sectorsPerCluster;
        fatOffset = (long) reserved * bytesPerSector;
        dataOffset = (reserved + fats * fatSize) * bytesPerSector;
        final long totalSectors = u16(sector, 19) != 0 ? u16(sector, 19) : u32(sector, 32);
        clusterCount = Math.min((totalSectors - reserved - fats * fatSize) / sectorsPerCluster, fatSize * bytesPerSector / 4 - 2);
    }

    /** The file at path ("/Project+/RSBE01.GCT", any case), or null. */
    byte[] readFile(String path) throws IOException {
        long cluster = rootCluster, size = -1;
        for (String part : path.split("/")) {
            if (part.isEmpty()) continue;
            final long[] entry = find(cluster, part);
            if (entry == null) return null;
            cluster = entry[0];
            size = entry[1];
        }
        if (size < 0 || size > 64 << 20) return null;
        final byte[] out = new byte[(int) size];
        int at = 0;
        for (long c = cluster; at < out.length && c >= 2 && c < 0x0FFFFFF8L; c = next(c)) {
            final int n = Math.min(clusterSize, out.length - at);
            System.arraycopy(read(dataOffset + (c - 2) * clusterSize, n), 0, out, at, n);
            at += n;
        }
        return at == out.length ? out : null;
    }

    /**
     * {first cluster, size, offset of its entry, offset of its first long-name entry (or its entry's)} of name in
     * the directory at cluster.
     */
    private long[] find(long dirCluster, String name) throws IOException {
        StringBuilder longName = new StringBuilder();
        long longStart = -1;
        for (long c = dirCluster; c >= 2 && c < 0x0FFFFFF8L; c = next(c)) {
            final byte[] dir = read(dataOffset + (c - 2) * clusterSize, clusterSize);
            for (int i = 0; i + 32 <= dir.length; i += 32) {
                final int first = dir[i] & 0xff;
                if (first == 0) return null;
                if (first == 0xE5) {
                    longName.setLength(0);
                    continue;
                }
                if ((dir[i + 11] & 0xff) == 0x0F) {
                    final byte[] chars = new byte[26];
                    System.arraycopy(dir, i + 1, chars, 0, 10);
                    System.arraycopy(dir, i + 14, chars, 10, 12);
                    System.arraycopy(dir, i + 28, chars, 22, 4);
                    String part = new String(chars, StandardCharsets.UTF_16LE);
                    final int nul = part.indexOf('\0');
                    if (nul >= 0) part = part.substring(0, nul);
                    if ((first & 0x40) != 0) {
                        longName.setLength(0);
                        longStart = dataOffset + (c - 2) * clusterSize + i;
                    }
                    longName.insert(0, part);
                    continue;
                }
                String entryName = longName.toString();
                final long entryAt = dataOffset + (c - 2) * clusterSize + i;
                final long nameAt = entryName.isEmpty() ? entryAt : longStart;
                longName.setLength(0);
                if (entryName.isEmpty()) {
                    final String base8 = new String(dir, i, 8, StandardCharsets.ISO_8859_1).trim();
                    final String ext = new String(dir, i + 8, 3, StandardCharsets.ISO_8859_1).trim();
                    entryName = ext.isEmpty() ? base8 : base8 + "." + ext;
                }
                if ((dir[i + 11] & 0x08) != 0 || !entryName.equalsIgnoreCase(name)) continue;
                final long cluster = ((long) u16(dir, i + 20) << 16) | u16(dir, i + 26);
                return new long[] {cluster, u32(dir, i + 28), entryAt, nameAt};
            }
        }
        return null;
    }

    /**
     * Writes data as the file at path ("/Project+/pf/plugins/PPOnline.rel"), whose folder must exist: a file
     * already there under that name is replaced. The name is kept as given (a long name, with a short one beside
     * it).
     */
    void writeFile(String path, byte[] data) throws IOException {
        final int slash = path.lastIndexOf('/');
        final String name = path.substring(slash + 1);
        long dir = rootCluster;
        for (String part : path.substring(0, Math.max(0, slash)).split("/")) {
            if (part.isEmpty()) continue;
            final long[] entry = find(dir, part);
            if (entry == null) throw new IOException("no folder " + part + " on the SD card");
            dir = entry[0];
        }
        final long[] old = find(dir, name);
        if (old != null) {
            freeChain(old[0]);
            // Its long-name entries and its entry: deleted, so the new ones can go anywhere.
            // (Long-name entries are next to their entry unless the folder's clusters part them: then only the entry.)
            final long from = old[3] <= old[2] && old[2] - old[3] <= 20 * 32 ? old[3] : old[2];
            for (long at = from; at <= old[2]; at += 32) writeAt(at, new byte[] {(byte) 0xE5});
        }
        final int clusters = (int) Math.max(1, (data.length + clusterSize - 1) / clusterSize);
        final long[] chain = allocate(clusters);
        for (int k = 0; k < chain.length; ++k) {
            final byte[] block = new byte[clusterSize];
            System.arraycopy(data, k * clusterSize, block, 0, Math.min(clusterSize, data.length - k * clusterSize));
            writeAt(dataOffset + (chain[k] - 2) * clusterSize, block);
            setFat(chain[k], k + 1 < chain.length ? chain[k + 1] : 0x0FFFFFFFL);
        }
        final byte[] shortName = shortName(dir, name);
        final byte[] entries = new byte[64];
        // The long name (up to 13 characters: one entry), then the short one.
        if (name.length() > 13) throw new IOException("name too long: " + name);
        int sum = 0;
        for (byte b : shortName) sum = (((sum & 1) << 7) + ((sum & 0xff) >> 1) + (b & 0xff)) & 0xff;
        entries[0] = 0x41;
        entries[11] = 0x0F;
        entries[13] = (byte) sum;
        final int[] slots = {1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30};
        for (int k = 0; k < 13; ++k) {
            final int ch = k < name.length() ? name.charAt(k) : k == name.length() ? 0 : 0xFFFF;
            entries[slots[k]] = (byte) ch;
            entries[slots[k] + 1] = (byte) (ch >> 8);
        }
        System.arraycopy(shortName, 0, entries, 32, 11);
        entries[32 + 11] = 0x20;  // archive
        final java.util.Calendar now = java.util.Calendar.getInstance();
        final int time = (now.get(java.util.Calendar.HOUR_OF_DAY) << 11) | (now.get(java.util.Calendar.MINUTE) << 5)
                | (now.get(java.util.Calendar.SECOND) / 2);
        final int date = ((now.get(java.util.Calendar.YEAR) - 1980) << 9) | ((now.get(java.util.Calendar.MONTH) + 1) << 5)
                | now.get(java.util.Calendar.DAY_OF_MONTH);
        for (int at : new int[] {14, 22}) put16(entries, 32 + at, time);
        for (int at : new int[] {16, 18, 24}) put16(entries, 32 + at, date);
        put16(entries, 32 + 20, (int) (chain[0] >>> 16));
        put16(entries, 32 + 26, (int) (chain[0] & 0xFFFF));
        put32(entries, 32 + 28, data.length);
        writeAt(freeSlots(dir, 2), entries);
        // FSInfo's free count, counted again (its next-free hint left to the reader).
        if (fsInfoSector > 0 && fsInfoSector < 0xFFFF) {
            final long info = (long) fsInfoSector * bytesPerSector;
            if (u32(read(info, 4), 0) == 0x41615252L) {
                final byte[] counts = new byte[8];
                put32(counts, 0, freeClusters());
                put32(counts, 4, 0xFFFFFFFFL);
                writeAt(info + 488, counts);
            }
        }
        file.getFD().sync();
    }

    /** A short name for name that no other entry in the folder has ("PPONLINE.REL", else "PPONLI~1.REL"...). */
    private byte[] shortName(long dir, String name) throws IOException {
        final int dot = name.lastIndexOf('.');
        final String stem = clean(dot > 0 ? name.substring(0, dot) : name), ext = clean(dot > 0 ? name.substring(dot + 1) : "");
        for (int n = 0; n < 100; ++n) {
            String s8 = stem;
            if (n > 0 || s8.length() > 8) {
                final String tail = "~" + Math.max(1, n);
                s8 = s8.substring(0, Math.min(s8.length(), 8 - tail.length())) + tail;
            }
            final String candidate = ext.isEmpty() ? s8 : s8 + "." + ext.substring(0, Math.min(3, ext.length()));
            if (find(dir, candidate) != null) continue;
            final byte[] out = new byte[11];
            java.util.Arrays.fill(out, (byte) ' ');
            final byte[] a = s8.getBytes(StandardCharsets.US_ASCII), b = ext.getBytes(StandardCharsets.US_ASCII);
            System.arraycopy(a, 0, out, 0, Math.min(8, a.length));
            System.arraycopy(b, 0, out, 8, Math.min(3, b.length));
            return out;
        }
        throw new IOException("no short name for " + name);
    }

    private static String clean(String s) {
        final StringBuilder b = new StringBuilder();
        for (char ch : s.toUpperCase(java.util.Locale.ROOT).toCharArray()) {
            if ((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || "!#$%&'()-@^_`{}~".indexOf(ch) >= 0) b.append(ch);
        }
        return b.length() > 0 ? b.toString() : "FILE";
    }

    /** The offset of count free entries in a row in the folder; it grows by a cluster when it has none. */
    private long freeSlots(long dir, int count) throws IOException {
        long last = dir;
        for (long c = dir; c >= 2 && c < 0x0FFFFFF8L; c = next(c)) {
            last = c;
            final byte[] block = read(dataOffset + (c - 2) * clusterSize, clusterSize);
            int run = 0;
            for (int i = 0; i + 32 <= block.length; i += 32) {
                final int first = block[i] & 0xff;
                if (first == 0) {
                    // The end of the folder: everything after is free. The entries must end inside this cluster with
                    // room for the end mark after them, or at the cluster's end (the chain's end ends the folder).
                    if (i - run * 32 + count * 32 <= block.length) return dataOffset + (c - 2) * clusterSize + i - run * 32;
                    break;
                }
                run = first == 0xE5 ? run + 1 : 0;
                if (run == count) return dataOffset + (c - 2) * clusterSize + i - (count - 1) * 32;
            }
        }
        final long added = allocate(1)[0];
        writeAt(dataOffset + (added - 2) * clusterSize, new byte[clusterSize]);
        setFat(added, 0x0FFFFFFFL);
        setFat(last, added);
        return dataOffset + (added - 2) * clusterSize;
    }

    /** count free clusters (marked used only as the caller chains them). */
    private long[] allocate(int count) throws IOException {
        final long[] out = new long[count];
        int found = 0;
        final int chunk = 64 * 1024;
        for (long first = 2; first < clusterCount + 2 && found < count; first += chunk / 4) {
            final int n = (int) Math.min(chunk / 4, clusterCount + 2 - first);
            final byte[] fat = read(fatOffset + first * 4, n * 4);
            for (int k = 0; k < n && found < count; ++k) {
                if ((u32(fat, k * 4) & 0x0FFFFFFFL) == 0) out[found++] = first + k;
            }
        }
        if (found < count) throw new IOException("the SD card is full");
        return out;
    }

    private long freeClusters() throws IOException {
        long free = 0;
        final int chunk = 64 * 1024;
        for (long first = 2; first < clusterCount + 2; first += chunk / 4) {
            final int n = (int) Math.min(chunk / 4, clusterCount + 2 - first);
            final byte[] fat = read(fatOffset + first * 4, n * 4);
            for (int k = 0; k < n; ++k) if ((u32(fat, k * 4) & 0x0FFFFFFFL) == 0) ++free;
        }
        return free;
    }

    private void freeChain(long cluster) throws IOException {
        while (cluster >= 2 && cluster < 0x0FFFFFF8L) {
            final long following = next(cluster);
            setFat(cluster, 0);
            cluster = following;
        }
    }

    /** Sets a cluster's FAT entry in every copy of the FAT (its top four bits kept). */
    private void setFat(long cluster, long value) throws IOException {
        for (int k = 0; k < fats; ++k) {
            final long at = fatOffset + (long) k * fatSize * bytesPerSector + cluster * 4;
            final long old = u32(read(at, 4), 0);
            final byte[] b = new byte[4];
            put32(b, 0, (old & 0xF0000000L) | (value & 0x0FFFFFFFL));
            writeAt(at, b);
        }
    }

    private void writeAt(long offset, byte[] bytes) throws IOException {
        file.seek(base + offset);
        file.write(bytes);
    }

    private static void put16(byte[] b, int o, int v) {
        b[o] = (byte) v;
        b[o + 1] = (byte) (v >> 8);
    }

    private static void put32(byte[] b, int o, long v) {
        for (int k = 0; k < 4; ++k) b[o + k] = (byte) (v >> (8 * k));
    }

    private long next(long cluster) throws IOException {
        return u32(read(fatOffset + cluster * 4, 4), 0) & 0x0FFFFFFFL;
    }

    private byte[] read(long offset, int count) throws IOException {
        final byte[] out = new byte[count];
        file.seek(base + offset);
        file.readFully(out);
        return out;
    }

    private static int u16(byte[] b, int o) {
        return (b[o] & 0xff) | ((b[o + 1] & 0xff) << 8);
    }

    private static long u32(byte[] b, int o) {
        return (b[o] & 0xffL) | ((b[o + 1] & 0xffL) << 8) | ((b[o + 2] & 0xffL) << 16) | ((b[o + 3] & 0xffL) << 24);
    }

    @Override
    public void close() throws IOException {
        file.close();
    }
}
