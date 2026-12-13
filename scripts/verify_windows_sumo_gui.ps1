# NexusTwin ITS — Windows SUMO_HOME Inspector & SUMO-GUI + TraCI Verification Script
# Run in Windows PowerShell from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts/verify_windows_sumo_gui.ps1

$ErrorActionPreference = "Stop"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " NexusTwin ITS — Windows SUMO_HOME & SUMO-GUI TraCI Verification " -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

# 1. Inspect Process, User, and Machine SUMO_HOME environment variables
$procHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "Process")
$userHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "User")
$machHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "Machine")

Write-Host "`n[1/5] Environment Variables:" -ForegroundColor Yellow
Write-Host "  Process SUMO_HOME : $(if ($procHome) { $procHome } else { '<NOT SET>' })"
Write-Host "  User    SUMO_HOME : $(if ($userHome) { $userHome } else { '<NOT SET>' })"
Write-Host "  Machine SUMO_HOME : $(if ($machHome) { $machHome } else { '<NOT SET>' })"

$activeSumoHome = $procHome
if (-not $activeSumoHome) { $activeSumoHome = $userHome }
if (-not $activeSumoHome) { $activeSumoHome = $machHome }

# Search common Eclipse SUMO install locations if missing or invalid
$candidateDirs = @(
    "C:\Program Files (x86)\Eclipse\Sumo",
    "C:\Program Files\Eclipse\Sumo",
    "C:\sumo"
)

if (-not $activeSumoHome -or -not (Test-Path $activeSumoHome)) {
    Write-Host "  [WARN] Active SUMO_HOME is unset or points to a non-existent folder." -ForegroundColor Red
    foreach ($cand in $candidateDirs) {
        if (Test-Path (Join-Path $cand "bin\sumo-gui.exe")) {
            Write-Host "  [FOUND] Installed Eclipse SUMO detected at: $cand" -ForegroundColor Green
            $activeSumoHome = $cand
            $env:SUMO_HOME = $cand
            $env:Path = "$cand\bin;$env:Path"
            Write-Host "  [FIX] Set SUMO_HOME permanently with:" -ForegroundColor Cyan
            Write-Host "        [Environment]::SetEnvironmentVariable('SUMO_HOME', '$cand', 'User')" -ForegroundColor Gray
            break
        }
    }
}

if (-not $activeSumoHome -or -not (Test-Path $activeSumoHome)) {
    Write-Host "`n[FAIL] Eclipse SUMO installation was not found. Install from https://eclipse.dev/sumo/ and re-run." -ForegroundColor Red
    exit 1
}

# 2. Verify required SUMO executables & tools directory
Write-Host "`n[2/5] Checking SUMO Binaries & Tools under $activeSumoHome :" -ForegroundColor Yellow
$requiredFiles = @(
    "bin\sumo.exe",
    "bin\sumo-gui.exe",
    "bin\netconvert.exe",
    "tools\traci\__init__.py"
)
$allPresent = $true
foreach ($rel in $requiredFiles) {
    $full = Join-Path $activeSumoHome $rel
    if (Test-Path $full) {
        Write-Host "  [OK]   $full" -ForegroundColor Green
    } else {
        Write-Host "  [MISS] $full" -ForegroundColor Red
        $allPresent = $false
    }
}
if (-not $allPresent) {
    Write-Host "[FAIL] SUMO_HOME directory is incomplete. Reinstall Eclipse SUMO or point SUMO_HOME to the root install folder." -ForegroundColor Red
    exit 1
}

# 3. Check installed version & PATH alignment
Write-Host "`n[3/5] Verifying Installed SUMO Version & PATH:" -ForegroundColor Yellow
$sumoGuiExe = Join-Path $activeSumoHome "bin\sumo-gui.exe"
$sumoExe = Join-Path $activeSumoHome "bin\sumo.exe"
$netconvertExe = Join-Path $activeSumoHome "bin\netconvert.exe"

$versionOut = & $sumoExe --version | Select-Object -First 2
$versionOut | ForEach-Object { Write-Host "  $_" -ForegroundColor White }

$pathEntries = $env:Path -split ";"
$binDir = Join-Path $activeSumoHome "bin"
if ($pathEntries -contains $binDir) {
    Write-Host "  [OK]   PATH includes $binDir" -ForegroundColor Green
} else {
    Write-Host "  [WARN] PATH does not include $binDir (adding for current session)." -ForegroundColor Yellow
    $env:Path = "$binDir;$env:Path"
}

# 4. Ensure SUMO network file is compiled
Write-Host "`n[4/5] Checking Compiled Network (sumo/intersection.net.xml):" -ForegroundColor Yellow
if (-not (Test-Path "sumo\intersection.net.xml")) {
    Write-Host "  Compiling sumo/intersection.net.xml via netconvert..." -ForegroundColor Cyan
    & $netconvertExe --node-files=sumo\intersection.nod.xml --edge-files=sumo\intersection.edg.xml --output-file=sumo\intersection.net.xml
}
Write-Host "  [OK]   sumo\intersection.net.xml ready." -ForegroundColor Green

# 5. Launch live SUMO-GUI <-> TraCI handshake test
Write-Host "`n[5/5] Testing Live TraCI <-> SUMO-GUI Communication:" -ForegroundColor Yellow
$env:SUMO_HOME = $activeSumoHome
python scripts\test_traci_gui.py --gui
if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[PASS] SUMO_HOME and live TraCI <-> SUMO-GUI communication verified!" -ForegroundColor Green
} else {
    Write-Host "`n[FAIL] TraCI <-> SUMO-GUI test returned exit code $LASTEXITCODE." -ForegroundColor Red
    exit $LASTEXITCODE
}
