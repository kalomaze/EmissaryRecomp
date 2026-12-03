<#
Builds the runtime's CTest tests for Android (arm64-v8a) and runs them on a connected device.

    powershell -ExecutionPolicy Bypass -File tools\android\test.ps1 [-Serial <adb serial>] [-Filter <regex>] [-Jobs 16]

The tests are configured in their own folder (build/android-arm64-tests) from the translated tree build.ps1 made
(build/source/wiicompiled/runtime), with the product off and the optional suites on (interpreter, snapshot store,
paired singles), lean memory as the app has it. The JIT's tests need MKW_JIT, which is x86-64 only, so they are not
built. Each test's command, arguments, environment and working directory come from CTest (--show-only=json-v1); the
executables are pushed to /data/local/tmp/mkw-tests and run there over adb (shell user: no app sandbox). A test whose
command is not one of the built executables (a CMake script) is reported as skipped.
#>
[CmdletBinding()]
param(
    [string]$Serial = '',
    [string]$Filter = '',
    [int]$Jobs = 16,
    [string]$Sdk = 'D:\WinPrograms\Android\sdk',
    [string]$NdkVersion = '29.0.14206865'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$toolchain = Join-Path $root 'toolchain'
$build = Join-Path $root 'build'
$testBuild = Join-Path $build 'android-arm64-tests'
$ndk = Join-Path $Sdk "ndk\$NdkVersion"
$adb = Join-Path $Sdk 'platform-tools\adb.exe'
$logs = Join-Path $build 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
function CMakePath([string]$Path) { [IO.Path]::GetFullPath($Path).Replace('\', '/') }
function Run([string]$Log, [string]$Exe, [string[]]$Arguments) {
    Write-Host "+ $Exe $($Arguments -join ' ')"
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $logs $Log) | Select-Object -Last 0
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    if ($code -ne 0) {
        Get-Content (Join-Path $logs $Log) | Select-String -Pattern ' error[: ]|FAILED|Error|error:' |
            Select-Object -First 25 | ForEach-Object Line
        throw "$Exe failed ($code); log: $(Join-Path $logs $Log)"
    }
}
$adbArgs = if ($Serial) { @('-s', $Serial) } else { @() }

$source = Join-Path $build 'source\wiicompiled\runtime'
if (-not (Test-Path $source)) { throw "no translated tree at ${source}: run tools\android\build.ps1 first" }
$cmake = Join-Path $toolchain 'CMake\bin\cmake.exe'
$ctest = Join-Path $toolchain 'CMake\bin\ctest.exe'
$ninja = Join-Path $toolchain 'Ninja\ninja.exe'
$lock = Get-Content (Join-Path $root 'brawl_online.lock') -Raw | ConvertFrom-Json

# 1. Configure and build every test target.
$savedPath = $env:PATH
$env:PATH = "$toolchain\CMake\bin;$toolchain\Ninja;$toolchain\py312\tools;C:\Program Files\Git\cmd;$env:SystemRoot\System32;$env:SystemRoot"
try {
    Run 'android-tests-configure.log' $cmake @(
        '-S', (CMakePath $source), '-B', (CMakePath $testBuild), '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM=$(CMakePath $ninja)",
        "-DCMAKE_TOOLCHAIN_FILE=$(CMakePath (Join-Path $ndk 'build\cmake\android.toolchain.cmake'))",
        '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-30', '-DANDROID_STL=c++_static',
        '-DCMAKE_BUILD_TYPE=Release', '-DAURORA_SDL3_PROVIDER=vendor', '-DCMAKE_POLICY_DEFAULT_CMP0168=NEW',
        "-DPython3_EXECUTABLE=$(CMakePath (Join-Path $toolchain 'py312\tools\python.exe'))",
        "-DBRAWL_ONLINE_ROOT=$(CMakePath (Join-Path $build 'brawl-online-android'))",
        "-DBRAWL_ONLINE_APP_VERSION=$($lock.appVersion)", '-DMKW_RELEASE_VERSION=',
        '-DMKW_FLAT_MEMORY=OFF', '-DMKW_LEAN_MEMORY=ON',
        '-DMKW_BUILD_PRODUCTS=OFF', '-DMKW_BUILD_INTERPRETER_TESTS=ON', '-DMKW_BUILD_SNAPSHOT_TESTS=ON',
        '-DMKW_BUILD_PSQ_TESTS=ON'
    )
    # The test executables (CTest leaves a test's command out until its executable exists, and most are excluded
    # from the default build): the targets the CTest file runs.
    $targets = @{}
    foreach ($m in (Select-String -Path (Join-Path $testBuild 'CTestTestfile.cmake') -Pattern 'add_test\(\S+ "([^"]+)"' -AllMatches)) {
        foreach ($g in $m.Matches) {
            $exe = [IO.Path]::GetFileNameWithoutExtension($g.Groups[1].Value)
            if ($exe -like 'mkw_*') { $targets[$exe] = $true }
        }
    }
    if ($targets.Count -eq 0) { throw 'no test executables in the CTest file' }
    Run 'android-tests-build.log' $cmake (@('--build', $testBuild, '--parallel', "$Jobs", '--target') + [string[]]$targets.Keys)
    $json = & $ctest --test-dir $testBuild --show-only=json-v1 | Out-String | ConvertFrom-Json
} finally {
    $env:PATH = $savedPath
}

# 2. Push the executables (and the source tests folder, for tests that read files beside them).
$remote = '/data/local/tmp/mkw-tests'
& $adb @adbArgs shell "rm -rf $remote; mkdir -p $remote" | Out-Null
foreach ($exe in $targets.Keys) {
    $path = Get-ChildItem -LiteralPath $testBuild -Recurse -Filter $exe -File | Select-Object -First 1
    if (-not $path) { Write-Warning "not built: $exe"; continue }
    & $adb @adbArgs push $path.FullName "$remote/$exe" | Out-Null
}
& $adb @adbArgs push (Join-Path $source 'tests') "$remote/tests" | Out-Null
& $adb @adbArgs shell "chmod 755 $remote/mkw_*" | Out-Null

# 3. Run them.
$results = @()
foreach ($t in $json.tests) {
    if ($Filter -and $t.name -notmatch $Filter) { continue }
    $exe = if ($t.command) { [IO.Path]::GetFileNameWithoutExtension($t.command[0]) } else { '' }
    if (-not $targets.ContainsKey($exe)) {
        $results += [pscustomobject]@{ Test = $t.name; Result = 'skipped'; Seconds = 0; Detail = "command $exe" }
        continue
    }
    $env_ = @()
    foreach ($p in $t.properties) {
        if ($p.name -eq 'ENVIRONMENT') { $env_ += $p.value }
    }
    $args_ = @($t.command | Select-Object -Skip 1 | ForEach-Object { "'" + ($_ -replace "'", "'\''") + "'" })
    $line = "cd $remote && " + (($env_ | ForEach-Object { "export '" + ($_ -replace "'", "'\''") + "';" }) -join ' ') +
            " ./$exe $($args_ -join ' ') > $remote/$($t.name).log 2>&1; echo EXIT=`$?"
    $start = Get-Date
    $out = & $adb @adbArgs shell $line | Out-String
    $seconds = [math]::Round(((Get-Date) - $start).TotalSeconds, 1)
    $code = if ($out -match 'EXIT=(\d+)') { [int]$Matches[1] } else { -1 }
    $detail = ''
    if ($code -ne 0) {
        $detail = (& $adb @adbArgs shell "tail -5 $remote/$($t.name).log" | Out-String).Trim()
    }
    $results += [pscustomobject]@{ Test = $t.name; Result = $(if ($code -eq 0) { 'passed' } else { "FAILED ($code)" });
                                   Seconds = $seconds; Detail = $detail }
    '{0,-50} {1}' -f $t.name, $results[-1].Result
}
$results | Export-Csv -NoTypeInformation (Join-Path $logs 'android-tests.csv')
$passed = @($results | Where-Object Result -eq 'passed').Count
$failed = @($results | Where-Object Result -like 'FAILED*').Count
$skipped = @($results | Where-Object Result -eq 'skipped').Count
"`n$passed passed, $failed failed, $skipped skipped (results: $(Join-Path $logs 'android-tests.csv'))"
foreach ($r in ($results | Where-Object Result -like 'FAILED*')) { "--- $($r.Test)`n$($r.Detail)" }
if ($failed) { exit 1 }
