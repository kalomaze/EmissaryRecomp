// Headless checks of the launchers' disc setup. Synthetic files only, unless a game executable and real images are
// given: dotnet run -- [<WiiCompiled or brawl-engine> [image...]]
using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using BrawlRecompiled;

int failures = 0;
void Check(bool ok, string what)
{
    Console.WriteLine((ok ? "ok    " : "FAIL  ") + what);
    if (!ok) failures++;
}

string work = Path.Combine(Path.GetTempPath(), "launcher-tests-" + Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(work);
try
{
    // ----- Config.toml values: any path survives a round trip, as the game's TOML reader would read it. -----
    string config = Path.Combine(work, "Config.toml");
    foreach (var value in new[]
             {
                 "../../Disc/DATA", @"D:\Games\Brawl\brawl.iso", @"C:\Users\Zoë\Jeux d'été\Brawl #1.rvz", "/home/ゲーム/brawl \"rev 1\".wbfs",
                 "/mnt/usb/it's here #2/brawl.iso", @"\\server\share\brawl.ciso",
             })
    {
        var c = new GameConfig(config);
        c.Set("video", "vsync", "true  # a comment");
        c.SetString("paths", "dvd_root", value);
        c.Save();
        var again = new GameConfig(config);
        Check(again.Get("paths", "dvd_root") == value, "dvd_root round trip: " + value);
        Check(again.Get("video", "vsync") == "true", "comment after a value still stripped");
    }

    // ----- --probe-disc lines. -----
    var p = DiscSetup.ParseProbe("[runtime] something first\ndisc-probe: ok format=rvz id=RSBE01 revision=1\n");
    Check(p is { Ran: true, Ok: true, Format: "rvz", Id: "RSBE01", Revision: 1 }, "probe ok parsed after a log line");
    p = DiscSetup.ParseProbe("disc-probe: error kind=unsupported message=WIA/RVZ compressed with LZMA (convert it to zstd or none)\r\n");
    Check(p is { Ran: true, Ok: false, Kind: "unsupported" } && p.Message == "WIA/RVZ compressed with LZMA (convert it to zstd or none)", "probe error with spaces in its message");
    Check(!DiscSetup.ParseProbe("Segmentation fault\n").Ran, "no probe line: not run");

    // ----- The launcher's own header check of each format it can't extract. -----
    byte[] DiscHeader(string id, int revision)
    {
        var h = new byte[0x80];
        Encoding.ASCII.GetBytes(id).CopyTo(h, 0);
        h[7] = (byte)revision;
        BinaryPrimitives.WriteUInt32BigEndian(h.AsSpan(0x18), 0x5D1C9EA3u);
        Encoding.ASCII.GetBytes("SUPER SMASH BROS. BRAWL").CopyTo(h, 0x20);
        return h;
    }
    string Rvz(string name, string id, int revision, string magic = "RVZ\u0001")
    {
        var bytes = new byte[0x400];
        Encoding.ASCII.GetBytes(magic).CopyTo(bytes, 0);
        DiscHeader(id, revision).CopyTo(bytes, 0x58);
        string path = Path.Combine(work, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }
    string Gcz(string name, string id, int revision)
    {
        var block0 = new byte[0x8000];
        DiscHeader(id, revision).CopyTo(block0, 0);
        var packed = new MemoryStream();
        using (var z = new ZLibStream(packed, CompressionLevel.Optimal, leaveOpen: true)) z.Write(block0);
        var data = packed.ToArray();
        var file = new MemoryStream();
        var head = new byte[32];
        BinaryPrimitives.WriteUInt32LittleEndian(head, 0xB10BC001u);
        BinaryPrimitives.WriteUInt64LittleEndian(head.AsSpan(8), (ulong)data.Length + 16);
        BinaryPrimitives.WriteUInt64LittleEndian(head.AsSpan(16), 0x10000);
        BinaryPrimitives.WriteUInt32LittleEndian(head.AsSpan(0x18), 0x8000);
        BinaryPrimitives.WriteUInt32LittleEndian(head.AsSpan(0x1C), 2);
        file.Write(head);
        var pointers = new byte[16];
        BinaryPrimitives.WriteUInt64LittleEndian(pointers.AsSpan(8), (ulong)data.Length);
        file.Write(pointers);
        file.Write(new byte[8]);  // hashes
        file.Write(data);
        file.Write(new byte[16]);
        string path = Path.Combine(work, name);
        File.WriteAllBytes(path, file.ToArray());
        return path;
    }
    var rvz = Rvz("brawl.rvz", "RSBE01", 1);
    var wia = Rvz("brawl.wia", "RSBE01", 1, "WIA\u0001");
    var gcz = Gcz("brawl.gcz", "RSBE01", 1);
    Check(DiscSetup.ReadHeader(rvz) is { Format: "rvz", Id: "RSBE01", Revision: 1 }, "RVZ header");
    Check(DiscSetup.ReadHeader(wia) is { Format: "wia", Id: "RSBE01", Revision: 1 }, "WIA header");
    Check(DiscSetup.ReadHeader(gcz) is { Format: "gcz", Id: "RSBE01", Revision: 1 }, "GCZ header");
    var junk = Path.Combine(work, "notes.iso");
    File.WriteAllBytes(junk, new byte[0x1000]);

    // ----- Choosing an image. -----
    DiscSetup.Probe Ok(string format, string id = "RSBE01", int revision = 1) => new(true, true, "", format, id, revision, "");
    DiscSetup.Probe Error(string kind, string message) => new(true, false, kind, "", "", -1, message);
    Check(DiscSetup.Decide(rvz, _ => Ok("rvz")).Action == DiscSetup.Action.UseImage, "readable RVZ: played in place");
    Check(DiscSetup.Decide(gcz, _ => Ok("gcz")).Action == DiscSetup.Action.UseImage, "readable GCZ: played in place");
    var lzma = DiscSetup.Decide(rvz, _ => Error("unsupported", "LZMA"));
    Check(lzma.Action == DiscSetup.Action.Refuse && lzma.Message.Contains("Convert File"), "unsupported RVZ (no WiiDisc fallback): refused, with how to convert");
    Check(DiscSetup.Decide(Rvz("pal.rvz", "RSBP01", 1), _ => Ok("rvz", "RSBP01")).Action == DiscSetup.Action.Refuse, "another region: refused");
    Check(DiscSetup.Decide(Rvz("rev0.rvz", "RSBE01", 0), _ => Ok("rvz", "RSBE01", 0)).Action == DiscSetup.Action.Refuse, "another revision: refused");
    Check(DiscSetup.Decide(Rvz("rev2.rvz", "RSBE01", 2), _ => Ok("rvz", "RSBE01", 2)).Action == DiscSetup.Action.UseImage, "revision 2: accepted");
    Check(DiscSetup.Decide(rvz, _ => DiscSetup.Probe.NotRun("missing")).Action == DiscSetup.Action.Refuse, "game can't be asked, RVZ: refused (can't extract)");
    var notDisc = DiscSetup.Decide(junk, _ => Error("not-a-disc", "this is not a Wii disc"));
    Check(notDisc.Action == DiscSetup.Action.Refuse && notDisc.Message.Contains("not a Wii disc"), "not a disc: refused with the game's reason");

    // ----- Status of what is set up. -----
    string root = Path.Combine(work, "Brawl Recompiled"), userData = Path.Combine(root, "engine", "UserData"), discDir = Path.Combine(root, "Disc", "DATA");
    Directory.CreateDirectory(userData);
    var none = DiscSetup.Check(userData, null, discDir);
    Check(!none.Ok && none.Kind == DiscSetup.Kind.None, "nothing set up");
    Directory.CreateDirectory(Path.Combine(discDir, "sys"));
    File.WriteAllBytes(Path.Combine(discDir, "sys", "boot.bin"), DiscHeader("RSBE01", 1));
    var byHand = DiscSetup.Check(userData, null, discDir);
    Check(byHand.Ok && byHand.Kind == DiscSetup.Kind.Folder && DiscSetup.SamePath(byHand.Path, discDir), "disc put in Disc/DATA by hand, no dvd_root");
    string rev2Dir = Path.Combine(root, "Disc", "REV2");
    Directory.CreateDirectory(Path.Combine(rev2Dir, "sys"));
    File.WriteAllBytes(Path.Combine(rev2Dir, "sys", "boot.bin"), DiscHeader("RSBE01", 2));
    Check(DiscSetup.Check(userData, null, rev2Dir) is { Ok: true, Kind: DiscSetup.Kind.Folder }, "revision 2 folder: accepted");
    Check(DiscSetup.Check(userData, DiscSetup.ExtractedRoot, discDir) is { Ok: true, Kind: DiscSetup.Kind.Folder }, "the launcher's extraction (../../Disc/DATA)");
    var outside = DiscSetup.RootValue(rvz, root, userData);
    Check(Path.IsPathRooted(outside) && DiscSetup.SamePath(outside, rvz), "image elsewhere: absolute dvd_root");
    var insideImage = Path.Combine(root, "Disc", "brawl.rvz");
    File.Copy(rvz, insideImage);
    var inside = DiscSetup.RootValue(insideImage, root, userData);
    Check(inside == "../../Disc/brawl.rvz", "image inside the game folder: relative dvd_root (" + inside + ")");
    Check(DiscSetup.Check(userData, inside, discDir) is { Ok: true, Kind: DiscSetup.Kind.Image }, "relative image resolves");
    Check(DiscSetup.Check(userData, outside, discDir) is { Ok: true, Kind: DiscSetup.Kind.Image }, "image ready");
    var gone = DiscSetup.Check(userData, Path.Combine(work, "unplugged", "brawl.rvz"), discDir);
    Check(!gone.Ok && gone.Kind == DiscSetup.Kind.Image && gone.Text.Contains("isn't there any more"), "missing image (moved, deleted, drive unplugged): its own message");
    var goneWbfs = DiscSetup.Check(userData, Path.Combine(work, "unplugged", "brawl.wbfs"), discDir);
    Check(!goneWbfs.Ok && goneWbfs.Kind == DiscSetup.Kind.Image, "missing WBFS too");
    Check(DiscSetup.Check(userData, junk, discDir) is { Ok: false, Kind: DiscSetup.Kind.Image }, "unreadable image file: not ready");

    // ----- The extracted copy an image replaces. -----
    Check(DiscSetup.CanDeleteExtraction(rvz, discDir), "offer to delete Disc/DATA once an image elsewhere plays");
    Check(!DiscSetup.CanDeleteExtraction(discDir, discDir), "never while Disc/DATA itself is the game");
    var inData = Path.Combine(discDir, "brawl.rvz");
    File.Copy(rvz, inData);
    Check(!DiscSetup.CanDeleteExtraction(inData, discDir), "never when the image lives inside Disc/DATA");
    Check(!DiscSetup.CanDeleteExtraction(Path.Combine(work, "unplugged", "brawl.rvz"), discDir), "never when the image is missing");
    DiscSetup.DeleteExtraction(discDir);
    Check(!Directory.Exists(discDir) && Directory.Exists(Path.Combine(root, "Disc")), "deleted Disc/DATA; Disc/ kept while it holds the image");

    // ----- With the real game and real images. -----
    if (args.Length >= 1)
    {
        string game = Path.GetFullPath(args[0]);
        foreach (var image in args.Skip(1))
        {
            var probe = DiscSetup.RunProbe(game, image);
            Console.WriteLine($"      probe {Path.GetFileName(image)}: ran={probe.Ran} ok={probe.Ok} format={probe.Format} id={probe.Id} revision={probe.Revision} {probe.Kind} {probe.Message}");
            var header = DiscSetup.ReadHeader(image);
            Console.WriteLine($"      header {header.Format} {header.Id} rev {header.Revision}");
            Check(probe.Ok && probe.Id == header.Id && probe.Revision == header.Revision, "the game and the launcher agree on " + Path.GetFileName(image));
            var decision = DiscSetup.Decide(image, i => DiscSetup.RunProbe(game, i));
            Console.WriteLine($"      decision {decision.Action}: {decision.Message}");
        }
        var missing = DiscSetup.RunProbe(game, Path.Combine(work, "nothing.iso"));
        Check(missing is { Ran: true, Ok: false, Kind: "io" }, "the game on a missing image: kind=io");
        var junkProbe = DiscSetup.RunProbe(game, junk);
        Check(junkProbe is { Ran: true, Ok: false }, "the game on a non-disc: " + junkProbe.Kind);
        Console.WriteLine("      save-dir: " + DiscSetup.RuntimeSaveDir(game));
    }
}
finally
{
    try { Directory.Delete(work, true); } catch (IOException) { }
}
Console.WriteLine(failures == 0 ? "all passed" : $"{failures} failed");
return failures == 0 ? 0 : 1;
