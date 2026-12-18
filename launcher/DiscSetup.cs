using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Compression;
using System.Text;

namespace BrawlRecompiled;

// Where the game is ([paths] dvd_root in Config.toml) and choosing it, without the window: both launchers' Play page
// use this. The game reads a disc image in place (so the image has to stay where it is), or an extracted folder:
// Disc/DATA, made by earlier versions of the launcher, put there by hand, or any folder picked with "Use an extracted
// game folder". An image is extracted only when the game can't read it but WiiDisc can.
static class DiscSetup
{
    // The launcher's own extraction, relative to <game folder>/UserData (one level below the root in both layouts),
    // so the whole folder can move.
    public const string ExtractedRoot = "../../Disc/DATA";
    public static readonly string[] ImageExtensions = { ".iso", ".ciso", ".wbfs", ".rvz", ".wia", ".gcz" };
    public const string ImageTypes = "Wii disc images (.iso, .ciso, .wbfs, .rvz, .wia, .gcz)";

    public enum Kind { None, Folder, Image }

    public sealed record Status(bool Ok, string Text, string Path, Kind Kind);

    // dvd_root as the game resolves it: relative to UserData; unset means Disc/DATA.
    public static string ResolveRoot(string userData, string? configured, string discDir) =>
        string.IsNullOrEmpty(configured) ? discDir : Path.GetFullPath(Path.Combine(userData, configured));

    // Whether the game is set up, and where. Cheap: reads the image's header, never the runtime.
    public static Status Check(string userData, string? configured, string discDir)
    {
        string path = ResolveRoot(userData, configured, discDir);
        if (File.Exists(path))
        {
            Header header;
            try { header = ReadHeader(path); }
            catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                return new(false, $"The disc image can't be read ({e.Message}): {path}\nChoose your disc image again.", path, Kind.Image);
            }
            if (WiiDisc.ProblemOf(header.Id, header.Revision, header.Title) is { Length: > 0 } problem)
                return new(false, problem + " (" + path + ")", path, Kind.Image);
            return new(true, "Super Smash Bros. Brawl (USA) is ready: " + path, path, Kind.Image);
        }
        string boot = Path.Combine(path, "sys", "boot.bin");
        if (File.Exists(boot))
        {
            var bytes = new byte[8];
            using (var f = File.OpenRead(boot)) f.ReadExactly(bytes, 0, 8);
            string id = Encoding.ASCII.GetString(bytes, 0, 6);
            if (id != WiiDisc.Game || !WiiDisc.IsSupportedRevision(bytes[7]))
                return new(false, $"The disc folder holds {id} revision {bytes[7]}, not Super Smash Bros. Brawl USA revision 1 or 2: {path}", path, Kind.Folder);
            return new(true, "Super Smash Bros. Brawl (USA) is ready: " + path, path, Kind.Folder);
        }
        if (!string.IsNullOrEmpty(configured) && !Directory.Exists(path) && LooksLikeImage(path))
            return new(false, "Your disc image isn't there any more: " + path + "\nThe game reads it every time, so it has to stay where it was " +
                              "chosen. If it is on a drive that isn't connected, connect it; if it was moved or renamed, choose it again.", path, Kind.Image);
        return new(false, "No game disc set up yet. Choose your Super Smash Bros. Brawl disc image below; the game plays it from where it is.", path, Kind.None);
    }

    public static bool LooksLikeImage(string path) =>
        ImageExtensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase) ||
        Path.GetExtension(path).StartsWith(".wbf", StringComparison.OrdinalIgnoreCase);

    // What dvd_root says for an image: relative when it is inside the game folder (which can then move with it),
    // else its full path.
    public static string RootValue(string image, string installRoot, string userData)
    {
        string full = Path.GetFullPath(image);
        string rootDir = Path.TrimEndingDirectorySeparator(Path.GetFullPath(installRoot)) + Path.DirectorySeparatorChar;
        var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        return full.StartsWith(rootDir, comparison) ? Path.GetRelativePath(userData, full).Replace('\\', '/') : full;
    }

    public static bool SamePath(string a, string b) =>
        string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(a)), Path.TrimEndingDirectorySeparator(Path.GetFullPath(b)),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    // ----- The launcher's own look at an image: which game, which revision, which format. -----

    public sealed record Header(string Format, string Id, int Revision, string Title);

    public static Header ReadHeader(string path)
    {
        var magic = new byte[4];
        using (var f = File.OpenRead(path))
        {
            if (f.Length < 0x60) throw new InvalidDataException("the file is too small to be a disc image");
            f.ReadExactly(magic, 0, 4);
            string m = Encoding.ASCII.GetString(magic);
            if (m is "RVZ\u0001" or "WIA\u0001")
            {
                // The disc header's first 0x80 bytes are kept in the WIA header (wia_disc_t at 0x48, its dhead at +0x10).
                var head = new byte[0x80];
                f.Position = 0x58;
                f.ReadExactly(head, 0, head.Length);
                return FromDiscHeader(m == "RVZ\u0001" ? "rvz" : "wia", head);
            }
            if (BinaryPrimitives.ReadUInt32LittleEndian(magic) == 0xB10BC001u)
                return FromDiscHeader("gcz", GczFirstBytes(f, 0x80));
        }
        using var disc = WiiDisc.Open(path);  // ISO, CISO, WBFS: also proves the game partition decrypts
        string format = disc.Format;
        return new(format, disc.GameId, disc.Revision, disc.Title);
    }

    static Header FromDiscHeader(string format, byte[] head)
    {
        string id = Encoding.ASCII.GetString(head, 0, 6);
        if (!id.All(c => c is >= '0' and <= '9' or >= 'A' and <= 'Z') || BinaryPrimitives.ReadUInt32BigEndian(head.AsSpan(0x18, 4)) != 0x5D1C9EA3u)
            throw new InvalidDataException("this is not a Wii disc image");
        return new(format, id, head[7], Encoding.ASCII.GetString(head, 0x20, 0x40).TrimEnd('\0', ' '));
    }

    // GCZ: a 32-byte header (block size at 0x18, block count at 0x1C), a 64-bit pointer per block (top bit: stored
    // uncompressed), a 32-bit hash per block, then the blocks, zlib-compressed.
    static byte[] GczFirstBytes(FileStream f, int count)
    {
        var header = new byte[32];
        f.Position = 0;
        f.ReadExactly(header, 0, 32);
        uint blockSize = BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(0x18, 4));
        uint blocks = BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(0x1C, 4));
        if (blocks < 2 || blockSize < count || blockSize > 1 << 24) throw new InvalidDataException("the GCZ header is damaged");
        var pointers = new byte[16];
        f.ReadExactly(pointers, 0, 16);
        ulong first = BinaryPrimitives.ReadUInt64LittleEndian(pointers.AsSpan(0, 8));
        ulong next = BinaryPrimitives.ReadUInt64LittleEndian(pointers.AsSpan(8, 8)) & ~(1UL << 63);
        bool stored = (first >> 63) != 0;
        first &= ~(1UL << 63);
        if (next <= first || next - first > blockSize + 64) throw new InvalidDataException("the GCZ header is damaged");
        f.Position = 32 + 12L * blocks + (long)first;
        var block = new byte[next - first];
        f.ReadExactly(block, 0, block.Length);
        var result = new byte[count];
        if (stored) Array.Copy(block, result, count);
        else
        {
            using var z = new ZLibStream(new MemoryStream(block), CompressionMode.Decompress);
            z.ReadExactly(result, 0, count);
        }
        return result;
    }

    // ----- The game's own look (WiiCompiled --probe-disc / --save-dir, main.cpp). -----

    // "disc-probe: ok format=rvz id=RSBE01 revision=1" or "disc-probe: error kind=unsupported message=...".
    // Ran is false when the game couldn't be asked (missing, crashed, no answer).
    public sealed record Probe(bool Ran, bool Ok, string Kind, string Format, string Id, int Revision, string Message)
    {
        public static Probe NotRun(string why) => new(false, false, "", "", "", -1, why);
    }

    public static Probe ParseProbe(string output)
    {
        foreach (var raw in output.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            if (!line.StartsWith("disc-probe: ", StringComparison.Ordinal)) continue;
            string rest = line["disc-probe: ".Length..];
            bool ok = rest.StartsWith("ok", StringComparison.Ordinal);
            if (!ok && !rest.StartsWith("error", StringComparison.Ordinal)) break;
            string message = "";
            int at = rest.IndexOf(" message=", StringComparison.Ordinal);
            if (at >= 0) { message = rest[(at + " message=".Length)..]; rest = rest[..at]; }
            var fields = rest.Split(' ', StringSplitOptions.RemoveEmptyEntries).Skip(1)
                .Select(p => p.Split('=', 2)).Where(p => p.Length == 2).ToDictionary(p => p[0], p => p[1]);
            return new(true, ok, fields.GetValueOrDefault("kind", ""), fields.GetValueOrDefault("format", ""), fields.GetValueOrDefault("id", ""),
                int.TryParse(fields.GetValueOrDefault("revision"), out int revision) ? revision : -1, message);
        }
        return Probe.NotRun("the game gave no answer about the image");
    }

    public static Probe RunProbe(string gameExe, string image) =>
        RunGame(gameExe, new[] { "--probe-disc", Path.GetFullPath(image) }, out string output) is string why ? Probe.NotRun(why) : ParseProbe(output);

    // The NAND folder the game keeps this setup's saves in (save_key.h), or null when the game can't be asked.
    public static string? RuntimeSaveDir(string gameExe)
    {
        if (RunGame(gameExe, new[] { "--save-dir" }, out string output) != null) return null;
        foreach (var raw in output.Split('\n'))
            if (raw.TrimEnd('\r') is var line && line.StartsWith("save-dir: ", StringComparison.Ordinal) && line.Length > 10)
                return line[10..];
        return null;
    }

    // The game's save folder for Brawl (title/00010000/52534245/data) in the NAND the game uses. Without the game to
    // ask, the launcher's own reckoning, which knows folders only (WiiSave.DataDir).
    public static string SaveDataDir(string gameExe, string userData, string discRoot) =>
        RuntimeSaveDir(gameExe) is { } nand
            ? Path.Combine(nand, "title", "00010000", (WiiSave.TitleIdOf(WiiDisc.Game) & 0xFFFFFFFF).ToString("x8"), "data")
            : WiiSave.DataDir(userData, discRoot, WiiDisc.Game);

    // Runs the game for one of its queries; null when it answered, else why not.
    static string? RunGame(string gameExe, string[] args, out string output)
    {
        output = "";
        if (!File.Exists(gameExe)) return "the game files (the engine folder) are missing";
        string dir = Path.GetDirectoryName(Path.GetFullPath(gameExe))!;
        var start = new ProcessStartInfo(gameExe)
        {
            WorkingDirectory = dir, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8,
        };
        foreach (var arg in args) start.ArgumentList.Add(arg);
        if (!OperatingSystem.IsWindows())
        {
            // Some unpackers drop the executable bit (#24); the game's few bundled libraries sit beside it.
            try { File.SetUnixFileMode(gameExe, File.GetUnixFileMode(gameExe) | UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute); }
            catch (Exception) { }
            start.Environment["LD_LIBRARY_PATH"] = dir + (Environment.GetEnvironmentVariable("LD_LIBRARY_PATH") is { Length: > 0 } more ? ":" + more : "");
        }
        try
        {
            using var process = Process.Start(start);
            if (process == null) return "the game could not be started";
            var stdout = process.StandardOutput.ReadToEndAsync();
            _ = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(60000))
            {
                try { process.Kill(true); } catch (Exception) { }
                return "the game did not answer";
            }
            output = stdout.Result;
            return null;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or IOException or InvalidOperationException)
        {
            return "the game could not be started (" + e.Message + ")";
        }
    }

    // ----- Choosing an image. -----

    public enum Action { UseImage, Extract, Refuse }

    public sealed record Decision(Action Action, string Message);

    // What to do with the image the player picked: play it in place when the game reads it, extract it (as earlier
    // versions always did) when only WiiDisc can, or say why not.
    public static Decision Decide(string image, Func<string, Probe> probe)
    {
        Header? header = null;
        string headerError = "";
        try { header = ReadHeader(image); }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException) { headerError = e.Message; }
        if (header != null && WiiDisc.ProblemOf(header.Id, header.Revision, header.Title) is { Length: > 0 } problem)
            return new(Action.Refuse, problem);
        bool extractable = header is { Format: "iso" or "ciso" or "wbfs" };
        var answer = probe(image);
        if (answer.Ok)
        {
            if (WiiDisc.ProblemOf(answer.Id, answer.Revision, header?.Title ?? answer.Id) is { Length: > 0 } wrong)
                return new(Action.Refuse, wrong);
            return new(Action.UseImage, $"The game plays this {answer.Format.ToUpperInvariant()} image where it is. Keep it there: moving, renaming or deleting it means choosing it again.");
        }
        if (extractable && (!answer.Ran || answer.Kind == "unsupported"))
            return new(Action.Extract, (answer.Ran ? "The game can't read this image directly (" + answer.Message + ")" : "The game could not check this image (" + answer.Message + ")") +
                                       ", so it is extracted into the Disc folder (about 7 GB) instead.");
        if (answer.Kind == "unsupported")
            return new(Action.Refuse, "The game can't read this image: " + answer.Message + ". In Dolphin, right-click the game, choose Convert File, and " +
                                      "pick RVZ (with zstd compression) or ISO; then choose the file it makes.");
        string why = answer.Ran ? answer.Message : headerError.Length > 0 ? headerError : answer.Message;
        return new(Action.Refuse, "Could not read that image: " + why);
    }

    // ----- The extracted copy an image replaces. -----

    // Bytes in a folder (what deleting it gives back); 0 when it can't be read.
    public static long FolderSize(string dir)
    {
        try { return new DirectoryInfo(dir).EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => f.Length); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return 0; }
    }

    public static string Size(long bytes) => bytes >= 1L << 30 ? $"{bytes / (double)(1L << 30):0.0} GB" : $"{bytes / (double)(1 << 20):0} MB";

    // Whether to offer deleting the launcher's Disc/DATA: it exists, and the game now plays an image that isn't in it.
    public static bool CanDeleteExtraction(string current, string discDir)
    {
        if (!Directory.Exists(discDir) || !File.Exists(current)) return false;
        string inside = Path.TrimEndingDirectorySeparator(Path.GetFullPath(discDir)) + Path.DirectorySeparatorChar;
        return !Path.GetFullPath(current).StartsWith(inside, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
    }

    // Deletes the launcher's Disc/DATA (and Disc/ once empty). Only after the player said yes.
    public static void DeleteExtraction(string discDir)
    {
        Directory.Delete(discDir, true);
        string parent = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(discDir))!;
        try { if (!Directory.EnumerateFileSystemEntries(parent).Any()) Directory.Delete(parent); } catch (IOException) { }
    }
}
