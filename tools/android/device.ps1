<#
Sets up Emissary on a phone or tablet without root, over USB (or wireless) debugging: installs the APK and
copies the game, the online card, the netplay save and an account into the app's internal storage:

    powershell -ExecutionPolicy Bypass -File tools\android\device.ps1 [-Serial <id>] [-Install] [-Account <user.json>]
        [-Netplay <folder>] [-Disc <folder>] [-Offline] [-Force]

Why internal storage: on a device without root, files adb pushes into the app's external folder
(Android/data/net.brawlonline.emissary/files) stay the shell's, and the game can't read them (on the emulator,
online.ps1 hands them over with adb root). `run-as` (the debug APK is debuggable) runs as the app itself and can
write its internal storage: folders go by `adb push` to /data/local/tmp and `run-as cp` from there (a tar piped
into `adb exec-in` stalled over USB on a Pixel 7), the 2 GB card the same way, small files by `adb exec-in run-as ... cat`; every copy is
checked by size before its stamp is written. Once files/data exists in internal storage the app (GameActivity.dataDir) and the
runtime (host_platform.cpp AndroidAppDirectory) use it instead of the external folder.

  - the extracted disc (Disc\DATA: sys/, files/) as files/data/game (6.8 GB; skipped when the device has it);
  - the online card, the PC launcher's netplay\pponline-sd\sd.raw, as files/data/sd.raw + sd.raw.online
    (skipped when the stamp matches); with -Offline nothing online is copied (any P+ card can then be imported
    from the setup screen);
  - NetplaySave, the launcher's netplay\User\NetplaySave;
  - files/data/User: Dolphin.ini's [Online] settings that mean the same on a phone, and with -Account the
    account's user.json (uid, play key, connect code: the PC launcher's own with `-Account launcher`, or a file
    such as one the accounts API's /v1/me/user-json gave). Without it, sign in on the setup screen.

The device's Wi-Fi should be on the same network as the PC it plays against: mm then hands both the other's LAN
address (no -C / Dolphin.ini network overrides, unlike the emulator).
#>
[CmdletBinding()]
param(
    [string]$Serial = '',
    [switch]$Install,
    [string]$Apk = '',
    [string]$Account = '',
    [string]$Netplay = (Join-Path $env:APPDATA 'Brawl Online\netplay'),
    [string]$Disc = '',
    [switch]$Offline,
    [switch]$Force,
    [string]$Sdk = 'D:\WinPrograms\Android\sdk'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$adb = Join-Path $Sdk 'platform-tools\adb.exe'
$package = 'net.brawlonline.emissary'
if (-not $Disc) { $Disc = Join-Path $root 'Disc\DATA' }
if (-not $Apk) { $Apk = Join-Path $root 'wiicompiled\android\app\build\outputs\apk\debug\app-debug.apk' }
$target = @(); if ($Serial) { $target = @('-s', $Serial) }
$adbCmd = "`"$adb`"" + $(if ($Serial) { " -s $Serial" } else { '' })

function Adb([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = & $adb @target @Arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    if ($code -ne 0) { throw "adb $($Arguments -join ' ') failed ($code): $($out -join "`n")" }
    return $out
}
# A command as the app, in its internal files folder (run-as starts in /data/user/0/<package>).
function AsApp([string]$Command) {
    return ((Adb @('shell', "run-as $package sh -c '$Command'")) -join "`n").Trim()
}
# Binary pipes through cmd.exe (PowerShell 5's pipeline is text).
function RunCmd([string]$Line) {
    cmd.exe /c $Line
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Line" }
}
# Total bytes of the files under a folder of the app's (stat of each file: du would count folders too).
function DeviceBytes([string]$Dir) {
    $sizes = (Adb @('shell', "run-as $package sh -c 'find $Dir -type f -exec stat -c %s {} +'")) | Where-Object { $_ -match '^\d+$' }
    return ($sizes | ForEach-Object { [int64]$_ } | Measure-Object -Sum).Sum
}
# Copies local folders into a folder of the app's: adb push to /data/local/tmp (reliable and fast over USB; a tar
# piped into `adb exec-in` stalled on a Pixel 7 after 40 MB), then cp as the app, then checks the bytes arrived.
function CopyTree([string[]]$Sources, [string]$Dest) {
    $tmp = '/data/local/tmp/emissary-push'
    Adb @('shell', "rm -rf $tmp && mkdir -p $tmp") | Out-Null
    Adb (@('push', '--sync') + $Sources + @("$tmp/")) | Select-Object -Last 1
    Adb @('shell', "chmod -R a+rX $tmp") | Out-Null
    AsApp "rm -rf $Dest && mkdir -p $Dest && cp -r $tmp/. $Dest/" | Out-Null
    Adb @('shell', "rm -rf $tmp") | Out-Null
    $want = ($Sources | ForEach-Object { Get-ChildItem -Recurse -File -LiteralPath $_ } | Measure-Object -Sum Length).Sum
    $have = DeviceBytes $Dest
    if ($have -ne $want) { throw "copy into $Dest incomplete: $have of $want bytes" }
}
function PushText([string]$Text, [string]$Remote) {
    $tmp = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($tmp, $Text.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
        RunCmd "$adbCmd exec-in run-as $package sh -c `"cat > $Remote`" < `"$tmp`""
    } finally { Remove-Item $tmp -Force }
}

# 0. The device.
$devices = Adb @('devices') | Select-Object -Skip 1 | Where-Object { $_ -match '\tdevice$' }
if (-not $Serial -and @($devices).Count -gt 1) {
    throw "more than one device: pick one with -Serial ($((@($devices) | ForEach-Object { ($_ -split '\t')[0] }) -join ', '))"
}
$model = (Adb @('shell', 'getprop ro.product.model')) -join ''
$abi = (Adb @('shell', 'getprop ro.product.cpu.abi')) -join ''
$soc = (Adb @('shell', 'getprop ro.soc.model')) -join ''
$sdkLevel = (Adb @('shell', 'getprop ro.build.version.sdk')) -join ''
"device: $model ($abi, $soc, API $sdkLevel)"
$free = ((Adb @('shell', 'df -k /data | tail -1')) -join '') -split '\s+'
if ($free.Count -ge 4) { "free on /data: $([math]::Round([double]$free[3] / 1MB, 1)) GB" }

# 1. The app.
$installed = (Adb @('shell', "pm list packages $package")) -join '' -match [regex]::Escape($package)
if ($Install -or -not $installed) {
    if (-not (Test-Path $Apk)) { throw "no APK at $Apk (tools\android\build.ps1 first)" }
    "installing $Apk ($([math]::Round((Get-Item $Apk).Length / 1MB)) MB)..."
    Adb @('install', '-r', '-g', $Apk) | Select-Object -Last 1
}
Adb @('shell', "am force-stop $package") | Out-Null
try { AsApp 'id' | Out-Null } catch { throw "run-as $package doesn't work: is the APK a debug build? ($_)" }
AsApp 'mkdir -p files/data/User/Config files/data/User/Online files/data/User/Logs files/data/User/Replays' | Out-Null
$data = 'files/data'
$dataAbs = "/data/user/0/$package/files/data"

# 2. The disc.
$haveDisc = (AsApp "test -f $data/game/sys/main.dol && cat $data/game/.disc-stamp 2>/dev/null; true")
$stamp = "Disc\DATA: $((Get-ChildItem -Recurse -File $Disc | Measure-Object -Sum Length).Sum) bytes"
if ($Force -or $haveDisc -ne $stamp) {
    if (-not (Test-Path (Join-Path $Disc 'sys\main.dol'))) { throw "no extracted disc at $Disc (sys\main.dol)" }
    "copying the disc (6.8 GB: minutes over USB 3; 11 min into the emulator)..."
    $t = [Diagnostics.Stopwatch]::StartNew()
    CopyTree @((Join-Path $Disc 'sys'), (Join-Path $Disc 'files')) "$data/game"
    PushText "$stamp`n" "$data/game/.disc-stamp"
    "disc: copied in $([math]::Round($t.Elapsed.TotalMinutes, 1)) min"
} else { 'disc: already there' }

if (-not $Offline) {
    # 3. The online card.
    $card = Join-Path $Netplay 'pponline-sd\sd.raw'
    if (-not (Test-Path $card)) { throw "no online card at $card (has the launcher played online on this PC?)" }
    $item = Get-Item -LiteralPath $card
    $manifest = Join-Path $Netplay 'pponline-sd\manifest.json'
    $plugin = if (Test-Path $manifest) { (Get-Content $manifest -Raw | ConvertFrom-Json).plugin.sha256 } else { 'unknown' }
    $cardStamp = "pushed by tools/android/device.ps1 from the launcher's pponline-sd: $($item.Length) bytes, " +
                 "written $($item.LastWriteTimeUtc.ToString('o')), plugin sha256 $plugin"
    if ($Force -or (AsApp "cat $data/sd.raw.online 2>/dev/null; true") -ne $cardStamp) {
        "copying the online card ($([math]::Round($item.Length / 1MB)) MB)..."
        AsApp "rm -f $data/sd.raw.online $data/sd.raw; rm -rf $data/Codes" | Out-Null
        # adb push + run-as cp, as the folders go: a 2 GB file streamed into `adb exec-in` stalled too (77 MB in, on a
        # Galaxy S24 Ultra).
        $tmp = '/data/local/tmp/emissary-sd.raw'
        Adb @('push', $card, $tmp) | Select-Object -Last 1
        Adb @('shell', "chmod a+r $tmp") | Out-Null
        AsApp "cp $tmp $data/sd.raw" | Out-Null
        Adb @('shell', "rm -f $tmp") | Out-Null
        $size = AsApp "stat -c %s $data/sd.raw"
        if ($size -ne "$($item.Length)") { throw "online card incomplete on the device: $size of $($item.Length) bytes" }
        PushText "$cardStamp`n" "$data/sd.raw.online"
    } else { 'online card: already there' }

    # 4. The netplay save template.
    $save = Join-Path $Netplay 'User\NetplaySave'
    if (-not (Test-Path $save)) { throw "no NetplaySave at $save" }
    'copying NetplaySave...'
    CopyTree @(Get-ChildItem -LiteralPath $save | ForEach-Object FullName) "$data/NetplaySave"

    # 5. Dolphin.ini's [Online]: what of the launcher's means the same on a phone (online.ps1's list), never its
    #    network overrides (a forced port or LAN address is for one machine's network).
    $keep = 'SaveReplays|Music|StreamGames|DisableChat|ChatInMatches|ChatTextSize|MatchmakingPingLimit|' +
            'PPlusRelease|PotatoMode|InputDisplay|InputDisplayEveryone|LoadFastForward|' +
            'MatchmakingHost|MatchmakingHost6|MatchmakingPort|AccountsUrl|DevAccountsUrl|UseDevServer'
    $ini = @('[Online]', "ReplayDir = $dataAbs/User/Replays")
# Input delay: 3 frames on a phone, not the PC's setting (phones add frames of their own; rarer rollbacks vs a PC).
$ini += 'InputDelay = 3'
    $section = ''
    $launcherIni = Join-Path $Netplay 'User\Config\Dolphin.ini'
    if (Test-Path $launcherIni) {
        foreach ($line in Get-Content -LiteralPath $launcherIni) {
            if ($line -match '^\s*\[(.+)\]\s*$') { $section = $Matches[1]; continue }
            if ($section -eq 'Online' -and $line -match "^\s*($keep)\s*=") { $ini += $line.Trim() }
        }
    }
    PushText (($ini -join "`n") + "`n") "$data/User/Config/Dolphin.ini"
    "Dolphin.ini [Online]: $($ini.Count - 1) settings"

    # 6. The account.
    if ($Account) {
        $userJson = if ($Account -eq 'launcher') { Join-Path $Netplay 'User\Online\user.json' } else { $Account }
        if (-not (Test-Path $userJson)) { throw "no user.json at $userJson" }
        $info = Get-Content $userJson -Raw | ConvertFrom-Json
        if (-not $info.playKey -or -not $info.connectCode) { throw "$userJson has no play key or connect code" }
        RunCmd "$adbCmd exec-in run-as $package sh -c `"cat > $data/User/Online/user.json`" < `"$userJson`""
        $quick = Join-Path $Netplay 'User\Online\quick-chat.json'
        if (Test-Path $quick) { RunCmd "$adbCmd exec-in run-as $package sh -c `"cat > $data/User/Online/quick-chat.json`" < `"$quick`"" }
        "account: $($info.displayName) ($($info.connectCode))"
    } elseif (-not (AsApp "test -f $data/User/Online/user.json && echo yes; true")) {
        'account: none (sign in on the setup screen, or run again with -Account)'
    }
}

$du = AsApp "du -sh $data 2>/dev/null | cut -f1"
"done: $dataAbs holds $du. Start the app (tools\android\run.ps1$(if ($Serial) { " -Serial $Serial" }))."
