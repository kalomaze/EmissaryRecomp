<#
Sets up Brawl Online's online play on the connected device from this PC's Brawl Online launcher, as the
launcher sets up a desktop EmissaryRecomp before Play (brawlonline.net launcher/src/dolphin/emissary/launch.ts):

    powershell -ExecutionPolicy Bypass -File tools\android\online.ps1 [-Account] [-Netplay <folder>] [-SkipCard]

  - the online SD card: the launcher's netplay\pponline-sd\sd.raw (Project+ with Brawl Online's PPOnline.rel)
    as files/sd.raw, with files/sd.raw.online saying it is one (the app takes /Project+/NETPLAY.GCT and gc.txt
    off it as the codes at each online start);
  - the netplay save template, netplay\User\NetplaySave, as files/NetplaySave (copied fresh into files/NAND at
    each online start; the player's own saves wait in NAND.offline);
  - the core's User folder, files/User: Config/Dolphin.ini with the launcher's [Online] settings that mean
    the same on a phone (server overrides for staging included; the PC's paths and LAN address left out),
    and with -Account the signed-in account (Online/user.json: uid, play key, connect code) and the quick
    chat messages. Without -Account, sign in on the device (the setup screen's "Sign in").

The chat identity key is not copied: each install has its own (docs/design/chat.md, decision 5).

The app's "Play online" switch (the setup screen, on by default) decides whether a start plays online.
On the emulator the files are given to the app's user with adb root (files adb pushes are the shell's).
#>
[CmdletBinding()]
param(
    [string]$Netplay = (Join-Path $env:APPDATA 'Brawl Online\netplay'),
    [switch]$Account,
    [switch]$SkipCard,
    [string]$Sdk = 'D:\WinPrograms\Android\sdk'
)

$ErrorActionPreference = 'Stop'
$adb = Join-Path $Sdk 'platform-tools\adb.exe'
$package = 'net.brawlonline.emissary'
$files = "/sdcard/Android/data/$package/files"

function Adb([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = & $adb @Arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    if ($code -ne 0) { throw "adb $($Arguments -join ' ') failed ($code): $($out -join "`n")" }
    return $out
}
function Shell([string]$Command) { return (Adb @('shell', $Command)) -join "`n" }
function PushText([string]$Text, [string]$Remote) {
    $tmp = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($tmp, $Text.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
        Adb @('push', $tmp, $Remote) | Out-Null
    } finally { Remove-Item $tmp -Force }
}

$card = Join-Path $Netplay 'pponline-sd\sd.raw'
$save = Join-Path $Netplay 'User\NetplaySave'
$userDir = Join-Path $Netplay 'User'
foreach ($need in @($save, (Join-Path $userDir 'Config\Dolphin.ini')) + $(if ($SkipCard) { @() } else { @($card) })) {
    if (-not (Test-Path -LiteralPath $need)) { throw "not found: $need (has the launcher played online on this PC?)" }
}
if ((Shell "pm list packages $package") -notmatch [regex]::Escape($package)) {
    throw "$package is not installed: tools\android\build.ps1 -Install first"
}
Shell "mkdir -p $files/User/Config $files/User/Online $files/User/Logs $files/User/Replays" | Out-Null

# 1. The online card (2 GB: pushed unless the device has this very card, by the stamp written with it; a plain P+
#    card is the same size, so the size says nothing).
if (-not $SkipCard) {
    $item = Get-Item -LiteralPath $card
    $manifest = Join-Path $Netplay 'pponline-sd\manifest.json'
    $plugin = if (Test-Path $manifest) { (Get-Content $manifest -Raw | ConvertFrom-Json).plugin.sha256 } else { 'unknown' }
    $stamp = "pushed by tools/android/online.ps1 from the launcher's pponline-sd: $($item.Length) bytes, " +
             "written $($item.LastWriteTimeUtc.ToString('o')), plugin sha256 $plugin"
    $there = (Shell "cat $files/sd.raw.online 2>/dev/null; true").Trim()
    if ($there -ne $stamp) {
        "pushing the online card ($([math]::Round($item.Length / 1MB)) MB)..."
        Shell "rm -f $files/sd.raw.online" | Out-Null
        Adb @('push', $card, "$files/sd.raw") | Select-Object -Last 1
        PushText "$stamp`n" "$files/sd.raw.online"
    } else {
        "online card: already there"
    }
    Shell "rm -rf $files/Codes" | Out-Null
}

# 2. The netplay save template.
"pushing NetplaySave..."
Shell "rm -rf $files/NetplaySave" | Out-Null
Adb @('push', $save, "$files/") | Select-Object -Last 1

# 3. The core's User folder: Dolphin.ini's [Online], what of it means the same on a phone.
$keep = 'SaveReplays|Music|StreamGames|DisableChat|ChatInMatches|ChatTextSize|MatchmakingPingLimit|' +
        'PPlusRelease|PotatoMode|InputDisplay|InputDisplayEveryone|LoadFastForward|' +
        'MatchmakingHost|MatchmakingHost6|MatchmakingPort|AccountsUrl|DevAccountsUrl|UseDevServer|IPv6|UPnP'
$ini = @('[Online]', "ReplayDir = $files/User/Replays".Replace('/sdcard/', '/storage/emulated/0/'))
# Input delay: 3 frames on a phone, not the PC's setting (phones add frames of their own; rarer rollbacks vs a PC).
$ini += 'InputDelay = 3'
$section = ''
foreach ($line in Get-Content -LiteralPath (Join-Path $userDir 'Config\Dolphin.ini')) {
    if ($line -match '^\s*\[(.+)\]\s*$') { $section = $Matches[1]; continue }
    if ($section -eq 'Online' -and $line -match "^\s*($keep)\s*=") { $ini += $line.Trim() }
}
PushText (($ini -join "`n") + "`n") "$files/User/Config/Dolphin.ini"
"Dolphin.ini [Online]: $($ini.Count - 1) settings"

if ($Account) {
    $userJson = Join-Path $userDir 'Online\user.json'
    if (-not (Test-Path $userJson)) { throw "the launcher is not signed in ($userJson missing)" }
    $info = Get-Content $userJson -Raw | ConvertFrom-Json
    Adb @('push', $userJson, "$files/User/Online/user.json") | Out-Null
    $quick = Join-Path $userDir 'Online\quick-chat.json'
    if (Test-Path $quick) { Adb @('push', $quick, "$files/User/Online/quick-chat.json") | Out-Null }
    "account: $($info.displayName) ($($info.connectCode))"
}

# 4. Files adb pushed belong to the shell: give them to the app (emulator / rooted device). /sdcard is FUSE, whose
#    owner and label are not the files' own: those are on the storage under it, /data/media/0.
$rooted = $false
try { Adb @('root') | Out-Null; Start-Sleep -Seconds 2; Adb @('wait-for-device') | Out-Null; $rooted = $true } catch { }
$lower = "/data/media/0/Android/data/$package/files"
if ($rooted) {
    $owner = (Shell "stat -c '%u:%g' $lower").Trim()
    # The files the app makes carry its own categories (user 0, app id N: cN%256, c256+N/256, c512, c768), which
    # the folder itself does not.
    $context = ((Shell "ls -Zd $lower") -split '\s+')[0] -replace ':s0(:.*)?$', ':s0'
    if ($owner -match '^(\d+):') {
        $app = [int]$Matches[1] % 100000 - 10000
        $context += ":c$($app % 256),c$(256 + [math]::Floor($app / 256) % 256),c512,c768"
    }
}
if ($rooted -and $owner -match '^\d+:\d+$' -and $context -match '^u:object_r:') {
    Shell "cd $lower && chown -R $owner sd.raw sd.raw.online NetplaySave User; chcon -R $context sd.raw sd.raw.online NetplaySave User; true" | Out-Null
    "files given to the app ($owner, $context)"
} else {
    Write-Warning "no adb root: if the game can't read the pushed files, import them from the setup screen instead"
}
"done: start the app (tools\android\run.ps1); the setup screen ('Emissary setup') shows Brawl Online's state"
