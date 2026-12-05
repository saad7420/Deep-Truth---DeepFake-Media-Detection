<#
.SYNOPSIS
  Deep Truth test runner: produces a dated evidence folder for the report.

.DESCRIPTION
  Runs, in order:
    1. Backend + pipeline regression suite (pytest, tests/)  - includes the
       original SRM-filter and fitted-head suites
    2. Web console type-check   (TypeScript, client/)
    3. Web console lint         (ESLint, client/)
    4. Extension type-check     (TypeScript, extension/source/)
    5. Extension build          (esbuild, extension/source/)
    6. Optional: end-to-end model run on TEST/ media   (-EndToEnd, ~10 min CPU)
    7. Optional: media of known origin through the worker's analysis path
       (-Known "type:path",..., report Functional Testing 4)

  Everything is written to docs\test-evidence\<timestamp>\ :
    run.log        full console output of every step
    pytest.xml     JUnit XML from pytest (one entry per test)
    summary.txt    PASS/FAIL per step
    e2e.json       model results (only with -EndToEnd)

  The backend tests use a temporary database, temporary upload folder and an
  in-memory Redis, so no real case data is read or changed.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -EndToEnd
#>
param(
    [switch]$EndToEnd,
    [switch]$SkipFrontend,
    # Optional media of known origin, as "type:path" (report Functional Testing 4), e.g.
    #   -Known "image:TEST\eval\valor_ai_image.jpg","video:D:\media\phone.mp4"
    [string[]]$Known = @()
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$Stamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$Out = Join-Path $Root "docs\test-evidence\$Stamp"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Log = Join-Path $Out "run.log"
$Results = [System.Collections.Generic.List[object]]::new()

function Write-Log([string]$Text, [string]$Colour = "Gray") {
    Write-Host $Text -ForegroundColor $Colour
    # Retry briefly if another program (an editor, a log viewer) holds the file.
    for ($i = 0; $i -lt 20; $i++) {
        try { Add-Content -Path $Log -Value $Text -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep -Milliseconds 250 }
    }
    Write-Host "WARNING: could not write to $Log" -ForegroundColor Yellow
}

# "powershell -File script.ps1 -Known a,b" passes the list as one string; split it
# again at each "image:", "video:" or "audio:" prefix.
$Known = @($Known | ForEach-Object { $_ -split ',(?=(?:image|video|audio):)' } | Where-Object { $_ })

function Invoke-Step([string]$Name, [string]$Dir, [scriptblock]$Command) {
    Write-Log ""
    Write-Log ("=" * 78) "DarkCyan"
    Write-Log "STEP: $Name" "Cyan"
    Write-Log "DIR : $Dir" "DarkGray"
    Write-Log ("=" * 78) "DarkCyan"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Push-Location $Dir
    try {
        & $Command 2>&1 | ForEach-Object { Write-Log ("$_") }
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    $sw.Stop()
    $status = if ($code -eq 0) { "PASS" } else { "FAIL" }
    $colour = if ($code -eq 0) { "Green" } else { "Red" }
    Write-Log ("RESULT: {0}  (exit code {1}, {2:N1} s)" -f $status, $code, $sw.Elapsed.TotalSeconds) $colour
    $Results.Add([pscustomobject]@{ Step = $Name; Result = $status; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1) })
}

function Get-Version([string]$Exe, [string[]]$VersionArgs) {
    try { (& $Exe @VersionArgs 2>&1 | Select-Object -First 1) -as [string] } catch { "not found" }
}

# ── Environment record ──────────────────────────────────────────────────────
Write-Log "DEEP TRUTH - AUTOMATED TEST EVIDENCE" "White"
Write-Log ("Started   : {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"))
Write-Log ("OS        : {0}" -f (Get-CimInstance Win32_OperatingSystem).Caption)
Write-Log ("PowerShell: {0}" -f $PSVersionTable.PSVersion)
Write-Log ("Python    : {0}" -f (Get-Version "python" @("--version")))
Write-Log ("Node.js   : {0}" -f (Get-Version "node" @("--version")))
Write-Log ("FFmpeg    : {0}" -f (Get-Version "ffmpeg" @("-version")))
Push-Location $Root
Write-Log ("Git commit: {0}" -f (Get-Version "git" @("rev-parse", "--short", "HEAD")))
$dirty = (git status --porcelain 2>$null | Measure-Object).Count
Write-Log ("Git state : {0} changed/untracked path(s)" -f $dirty)
Pop-Location
Write-Log ("Evidence  : {0}" -f $Out)

# ── 1. Python ───────────────────────────────────────────────────────────────
$junit = Join-Path $Out "pytest.xml"
Invoke-Step "Backend + pipeline regression suite (pytest)" $Root {
    python -u -m pytest -c tests\pytest.ini --rootdir tests tests -v -rA --junitxml "$junit"
}

# ── 2-5. Frontend ───────────────────────────────────────────────────────────
if (-not $SkipFrontend) {
    $client = Join-Path $Root "client"
    $ext = Join-Path $Root "extension\source"
    Invoke-Step "Web console type-check (tsc --noEmit)" $client { npx --no-install tsc --noEmit -p . ; if ($LASTEXITCODE -eq 0) { "tsc: 0 type errors" } }
    Invoke-Step "Web console lint (eslint app)" $client { npx --no-install eslint app --max-warnings 0 ; if ($LASTEXITCODE -eq 0) { "eslint: 0 errors, 0 warnings" } }
    if (-not (Test-Path (Join-Path $ext "node_modules"))) {
        Invoke-Step "Extension dependencies (npm ci)" $ext { npm ci --no-audit --no-fund }
    }
    Invoke-Step "Extension type-check (tsc --noEmit)" $ext { npx --no-install tsc --noEmit ; if ($LASTEXITCODE -eq 0) { "tsc: 0 type errors" } }
    Invoke-Step "Extension build (esbuild)" $ext { npm run build }
}

# ── 6. Models (optional) ────────────────────────────────────────────────────
if ($EndToEnd) {
    $e2e = Join-Path $Out "e2e.json"
    Invoke-Step "End-to-end model run on TEST media (CPU)" $Root { python -u tests\e2e_models.py --out "$e2e" }
}
if ($Known.Count -gt 0) {
    $knownOut = Join-Path $Out "known_media.json"
    Invoke-Step "Known-origin media through the worker's analysis path (CPU)" $Root { python -u tests\e2e_known_media.py --out "$knownOut" @Known }
}

# ── Summary ─────────────────────────────────────────────────────────────────
Write-Log ""
Write-Log ("=" * 78) "White"
Write-Log "SUMMARY" "White"
$table = $Results | Format-Table -AutoSize | Out-String
Write-Log $table
$table | Set-Content -Path (Join-Path $Out "summary.txt") -Encoding utf8
$failed = @($Results | Where-Object Result -eq "FAIL").Count
if ($failed -eq 0) {
    Write-Log "ALL STEPS PASSED" "Green"
} else {
    Write-Log "$failed STEP(S) FAILED" "Red"
}
Write-Log ("Finished  : {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"))
exit $failed
