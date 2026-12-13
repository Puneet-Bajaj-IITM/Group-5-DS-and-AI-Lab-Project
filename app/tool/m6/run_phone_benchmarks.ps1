<#
 The F2 / F4 phone measurements in ONE command (from the app/ folder):

   pwsh -File tool/m6/run_phone_benchmarks.ps1 -Device RZCX70EPNTV

 (PowerShell 7 is preferred: Windows PowerShell 5 writes the logs as UTF-16, which latency_report.py also reads.)

 It pushes the golden-photo spec and the Space's 9 preset photos to the phone, runs the per-stage timing
 test (native C against Dart, alternating in the same run) and the latency benchmark (on-device Dart,
 on-device native, Hugging Face Space cold and warm), and writes
   results/m6/latency/{stage_timings.csv, latency_runs.csv, agreement.csv, summary.md} and the two raw logs.
 Do it on a charged phone with battery saver off, cool, on Wi-Fi. Add -NoSpace to skip the Space, -Rounds N for
 more or fewer runs (default 11 for the stage timings, 10 for the benchmark).
 The golden photos are downloaded on this computer (SHA-1 checked) and pushed to the phone, which needs no internet
 for them; only the Space calls need the phone online.
#>
param(
  [Parameter(Mandatory = $true)][string]$Device,
  [string]$Flutter = 'C:\flutter\bin\flutter.bat',
  [string]$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
  [int]$Rounds = 10,
  [switch]$NoSpace
)
$ErrorActionPreference = 'Stop'
$app = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$out = Join-Path (Split-Path -Parent $app) 'results\m6\latency'
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location $app

python (Join-Path $app 'tool\m6\fetch_golden_photos.py')
& $Adb -s $Device shell rm -rf /data/local/tmp/golden_photos
& $Adb -s $Device push (Join-Path $app 'build\golden_photos') /data/local/tmp/golden_photos
& $Adb -s $Device shell rm -rf /data/local/tmp/space_examples
& $Adb -s $Device shell mkdir -p /data/local/tmp/space_examples
& $Adb -s $Device push (Join-Path $app 'test\golden\golden_photos.json') /data/local/tmp/golden_photos.json
Get-ChildItem (Join-Path (Split-Path -Parent $app) 'deploy\space\examples') -Filter *.jpg |
  ForEach-Object { & $Adb -s $Device push $_.FullName /data/local/tmp/space_examples/ }

$battery = & $Adb -s $Device shell dumpsys battery
$saver = & $Adb -s $Device shell settings get global low_power
"battery: $(($battery | Select-String 'level').Line.Trim()), low_power (battery saver): $saver" | Tee-Object (Join-Path $out 'phone_state.txt')
if ($saver -match '1') { Write-Warning 'Battery saver is ON: the CPU is throttled and these numbers are not for the report.' }

$timingLog = Join-Path $out 'timing_raw.log'
$benchLog = Join-Path $out 'benchmark_raw.log'
$golden = '--dart-define=GOLDEN_PHOTOS_FILE=/data/local/tmp/golden_photos.json'
$goldenDir = '--dart-define=GOLDEN_PHOTO_DIR=/data/local/tmp/golden_photos'

# Flutter prints harmless warnings on stderr; under 'Stop', Windows PowerShell 5 would treat them as fatal.
$ErrorActionPreference = 'Continue'
& $Flutter test integration_test/photo_timing_test.dart -d $Device --plain-name 'photo pixel work' $golden $goldenDir "--dart-define=ROUNDS=$($Rounds + 1)" 2>&1 | Tee-Object $timingLog
$space = if ($NoSpace) { '--dart-define=SPACE=off' } else { '--dart-define=SPACE=on' }
& $Flutter test integration_test/latency_benchmark_test.dart -d $Device $golden $goldenDir '--dart-define=SPACE_EXAMPLES_DIR=/data/local/tmp/space_examples' "--dart-define=ROUNDS=$Rounds" $space 2>&1 | Tee-Object $benchLog

python (Join-Path $app 'tool\m6\latency_report.py') $timingLog $benchLog $out
