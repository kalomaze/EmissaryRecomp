<#
Starts Emissary on the connected device, waits, then saves a screenshot, logcat, the runtime's console log and
Brawl Online's core log (User/Logs/dolphin.log) from that run into build\logs\android-<Name>.*, and prints the
console log's tail.

    powershell -ExecutionPolicy Bypass -File tools\android\run.ps1 [-Serial <id>] [-Seconds 40] [-Name run] [-Pattern regex]

The app's data is in its external folder, or in internal storage (files/data) on a device set up by device.ps1:
that one is read through `run-as`.
#>
[CmdletBinding()]
param(
    [string]$Serial = '',
    [int]$Seconds = 40,
    [string]$Name = 'run',
    [string]$Pattern = '',
    [int]$Tail = 40,
    [string]$Sdk = 'D:\WinPrograms\Android\sdk',
    [switch]$NoRestart
)

$adb = Join-Path $Sdk 'platform-tools\adb.exe'
$target = @(); if ($Serial) { $target = @('-s', $Serial) }
$adbCmd = "`"$adb`"" + $(if ($Serial) { " -s $Serial" } else { '' })
$package = 'net.brawlonline.emissary'
$logs = Join-Path (Resolve-Path "$PSScriptRoot\..\..").Path 'build\logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$ErrorActionPreference = 'Continue'

# Where the data is, and a shell command prefix that can read it.
$internal = ((& $adb @target shell "run-as $package sh -c 'test -d files/data && echo yes' 2>/dev/null") -join '').Trim() -eq 'yes'
if ($internal) { $data = 'files/data'; $read = "run-as $package " } else { $data = "/sdcard/Android/data/$package/files"; $read = '' }

if (-not $NoRestart) {
    & $adb @target shell am force-stop $package
    & $adb @target logcat -c
    & $adb @target shell am start -n "$package/.GameActivity" 2>&1 | Out-Null
}
Start-Sleep -Seconds $Seconds
cmd /c "$adbCmd exec-out screencap -p > `"$logs\android-$Name.png`""
& $adb @target logcat -d 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath (Join-Path $logs "android-$Name-logcat.txt") -Encoding utf8
$gamePid = (& $adb @target shell pidof $package) -join ''
"process: $(if ($gamePid) { "running (pid $gamePid)" } else { 'not running' }); data: $data"
$latest = ((& $adb @target shell "${read}ls -t $data/Logs 2>/dev/null | head -1") -join '').Trim()
if ($latest) {
    "log: $data/Logs/$latest"
    & $adb @target shell "${read}cat $data/Logs/$latest/console.log" 2>&1 | ForEach-Object { "$_" } |
        Out-File -LiteralPath (Join-Path $logs "android-$Name-console.txt") -Encoding utf8
    $lines = Get-Content (Join-Path $logs "android-$Name-console.txt")
} else {
    'no runtime log yet; logcat for the app:'
    $lines = Get-Content (Join-Path $logs "android-$Name-logcat.txt") |
        Select-String -Pattern "$package|SDL|Emissary|DEBUG|libmain|AndroidRuntime|WiiCompiled|F/|E/" | ForEach-Object Line
}
& $adb @target shell "${read}cat $data/User/Logs/dolphin.log 2>/dev/null" 2>&1 | ForEach-Object { "$_" } |
    Out-File -LiteralPath (Join-Path $logs "android-$Name-core.txt") -Encoding utf8
if ($Pattern) { $lines = $lines | Select-String -Pattern $Pattern | ForEach-Object Line }
$lines | Select-Object -Last $Tail | ForEach-Object { $_.Substring(0, [Math]::Min(240, $_.Length)) }
"screenshot: $logs\android-$Name.png; core log: $logs\android-$Name-core.txt"
