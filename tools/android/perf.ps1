<#
Measures how fast Emissary runs on a device: turns on the runtime's fps log (debug.nsmbw.logfps, a line every 2 s:
vi.cpp NSMBW_LOG_FPS), runs the game for -Seconds while you (or a script) play, then summarizes it and saves
everything in build\logs\perf-<Name>-*:

    powershell -ExecutionPolicy Bypass -File tools\android\perf.ps1 [-Serial <id>] [-Seconds 120] [-Name s24-menus]
        [-NoRestart] [-Keep]

  - fps per 2 s window: mean, lowest, the share of windows under 59 fps; game-thread ms per frame (the game's
    own work: 16.7 ms is the whole budget at 60 fps), worst frame and frames over 20 ms;
  - the device's temperature and thermal status before and after (a phone that throttles is slow later);
  - from Brawl Online's core log (an online match): the gprb session lines (rollbacks, desyncs) and each match's
    `recomp display:` pacing line.

-NoRestart measures an app that is already running (start it, get to where you want to measure, then run this).
-Keep leaves the fps log on afterwards. The summary is also written as perf-<Name>.md.
#>
[CmdletBinding()]
param(
    [string]$Serial = '',
    [int]$Seconds = 120,
    [string]$Name = 'run',
    [switch]$NoRestart,
    [switch]$Keep,
    [string]$Sdk = 'D:\WinPrograms\Android\sdk'
)

$adb = Join-Path $Sdk 'platform-tools\adb.exe'
$target = @(); if ($Serial) { $target = @('-s', $Serial) }
$package = 'net.brawlonline.emissary'
$logs = Join-Path (Resolve-Path "$PSScriptRoot\..\..").Path 'build\logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$ErrorActionPreference = 'Continue'
function Sh([string]$Command) { return ((& $adb @target shell $Command 2>&1) | ForEach-Object { "$_" }) -join "`n" }

$internal = (Sh "run-as $package sh -c 'test -d files/data && echo yes' 2>/dev/null").Trim() -eq 'yes'
if ($internal) { $data = 'files/data'; $read = "run-as $package " } else { $data = "/sdcard/Android/data/$package/files"; $read = '' }

function Thermal {
    $status = (Sh "dumpsys thermalservice 2>/dev/null | grep -m1 'Thermal Status'").Trim()
    $battery = (Sh 'dumpsys battery | grep -m1 temperature').Trim() -replace '\D', ''
    $temp = if ($battery) { "battery $([double]$battery / 10) C" } else { 'battery ?' }
    return "$temp, $(if ($status) { $status } else { 'thermal status ?' })"
}

$model = (Sh 'getprop ro.product.model').Trim()
$soc = (Sh 'getprop ro.soc.model').Trim()
$abi = (Sh 'getprop ro.product.cpu.abi').Trim()
$before = Thermal
Sh 'setprop debug.nsmbw.logfps 1' | Out-Null
$started = Get-Date
if (-not $NoRestart) {
    Sh "am force-stop $package" | Out-Null
    & $adb @target shell am start -n "$package/.GameActivity" 2>&1 | Out-Null
    "started; measuring for $Seconds s on $model..."
} else {
    "measuring the running app for $Seconds s on $model (the fps log starts at the app's next start if it was off)..."
}
Start-Sleep -Seconds $Seconds
$after = Thermal
if (-not $Keep) { Sh 'setprop debug.nsmbw.logfps ""' | Out-Null }

$latest = (Sh "${read}ls -t $data/Logs 2>/dev/null | head -1").Trim()
$console = Join-Path $logs "perf-$Name-console.txt"
$core = Join-Path $logs "perf-$Name-core.txt"
if ($latest) { (Sh "${read}cat $data/Logs/$latest/console.log") | Out-File -LiteralPath $console -Encoding utf8 }
(Sh "${read}cat $data/User/Logs/dolphin.log 2>/dev/null") | Out-File -LiteralPath $core -Encoding utf8
cmd /c "`"$adb`"$(if ($Serial) { " -s $Serial" }) exec-out screencap -p > `"$logs\perf-$Name.png`""

$windows = @()
if (Test-Path $console) {
    foreach ($line in Get-Content $console) {
        if ($line -match 'fps ([\d.]+): game ([\d.]+) ms .*worst frame ([\d.]+) ms, jitter ([\d.]+) ms, (\d+) over 20 ms') {
            $windows += [pscustomobject]@{ Fps = [double]$Matches[1]; Game = [double]$Matches[2]; Worst = [double]$Matches[3]
                                          Jitter = [double]$Matches[4]; Over20 = [int]$Matches[5] }
        }
    }
}
$out = @("# Emissary speed: $Name", '', "Device: $model ($soc, $abi), $(if ($internal) { 'internal' } else { 'external' }) storage",
         "Run: $Seconds s from $($started.ToString('yyyy-MM-dd HH:mm'))$(if ($NoRestart) { ', app already running' })",
         "Before: $before", "After: $after", '')
if ($windows.Count) {
    $fps = $windows | Measure-Object -Property Fps -Average -Minimum
    $game = $windows | Measure-Object -Property Game -Average -Maximum
    $under = @($windows | Where-Object { $_.Fps -lt 59 }).Count
    $out += "| | |", "|---|---|",
            "| 2 s windows | $($windows.Count) |",
            "| fps mean / lowest | $([math]::Round($fps.Average, 1)) / $([math]::Round($fps.Minimum, 1)) |",
            "| windows under 59 fps | $under ($([math]::Round(100.0 * $under / $windows.Count))%) |",
            "| game thread ms/frame mean / highest window | $([math]::Round($game.Average, 2)) / $([math]::Round($game.Maximum, 2)) (budget 16.7) |",
            "| worst single frame | $([math]::Round(($windows | Measure-Object -Property Worst -Maximum).Maximum, 1)) ms |",
            "| frames over 20 ms | $(($windows | Measure-Object -Property Over20 -Sum).Sum) |", ''
    $out += 'Per window (fps, game ms): ' + (($windows | ForEach-Object { "$($_.Fps)/$($_.Game)" }) -join ' ')
} else {
    $out += 'No fps lines: the log turns on at the app''s start (run without -NoRestart), or the game never reached its first frame.'
}
if (Test-Path $core) {
    $online = Get-Content $core | Select-String -Pattern 'session ended|desync|recomp display:|Connection success|Match ID' |
              ForEach-Object { $_.Line.Substring(0, [Math]::Min(300, $_.Line.Length)) }
    if ($online) { $out += '', '## Online (core log)', '', ($online | ForEach-Object { "    $_" }) }
}
$md = Join-Path $logs "perf-$Name.md"
$out | Out-File -LiteralPath $md -Encoding utf8
$out
"saved: $md, $console, $core, $logs\perf-$Name.png"
