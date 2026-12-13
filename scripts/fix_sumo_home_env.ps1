# NexusTwin ITS — Inspect Windows SUMO_HOME & Auto-Update .env with Verified Path
# Run in Windows PowerShell from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts/fix_sumo_home_env.ps1

$ErrorActionPreference = "Stop"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " NexusTwin ITS — Windows SUMO_HOME Inspector & .env Synchronizer " -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

function Test-ValidSumoDir([string]$dirPath) {
    if ([string]::IsNullOrWhiteSpace($dirPath)) { return $false }
    $clean = $dirPath.Trim().Trim('"').Trim("'")
    if (-not (Test-Path $clean)) { return $false }
    $hasSumo = Test-Path (Join-Path $clean "bin\sumo.exe")
    $hasGui  = Test-Path (Join-Path $clean "bin\sumo-gui.exe")
    $hasTools = Test-Path (Join-Path $clean "tools\traci\__init__.py")
    return ($hasSumo -and $hasGui -and $hasTools)
}

# 1. Inspect existing SUMO_HOME values across Process, User, Machine, and .env
$procHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "Process")
$userHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "User")
$machHome = [Environment]::GetEnvironmentVariable("SUMO_HOME", "Machine")

$envFilePath = Join-Path (Get-Location) ".env"
$envExamplePath = Join-Path (Get-Location) ".env.example"
$dotEnvHome = $null

if (Test-Path $envFilePath) {
    $match = Select-String -Path $envFilePath -Pattern '^\s*SUMO_HOME\s*=\s*(.+)$' | Select-Object -First 1
    if ($match) {
        $dotEnvHome = $match.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
    }
}

Write-Host "`n[1/4] Current SUMO_HOME Inspection:" -ForegroundColor Yellow
Write-Host "  Process SUMO_HOME : $(if ($procHome) { $procHome } else { '<NOT SET>' })"
Write-Host "  User    SUMO_HOME : $(if ($userHome) { $userHome } else { '<NOT SET>' })"
Write-Host "  Machine SUMO_HOME : $(if ($machHome) { $machHome } else { '<NOT SET>' })"
Write-Host "  .env    SUMO_HOME : $(if ($dotEnvHome) { $dotEnvHome } else { '<NOT SET>' })"

# 2. Validate existing or auto-discover installed Windows SUMO path
$candidates = @(
    $procHome,
    $userHome,
    $machHome,
    $dotEnvHome,
    "C:\Program Files (x86)\Eclipse\Sumo",
    "C:\Program Files\Eclipse\Sumo",
    "C:\sumo",
    (Join-Path $env:LOCALAPPDATA "Programs\Eclipse\Sumo")
)

# Also inspect PATH for sumo-gui.exe
$whichGui = Get-Command "sumo-gui.exe" -ErrorAction SilentlyContinue
if ($whichGui) {
    $parentBin = Split-Path $whichGui.Source -Parent
    $candidates += (Split-Path $parentBin -Parent)
}

$validSumoHome = $null
foreach ($cand in $candidates) {
    if (Test-ValidSumoDir $cand) {
        $validSumoHome = $cand.Trim().Trim('"').Trim("'")
        break
    }
}

if (-not $validSumoHome) {
    Write-Host "`n[FAIL] No valid Eclipse SUMO installation found on this Windows system." -ForegroundColor Red
    Write-Host "Install Eclipse SUMO from https://eclipse.dev/sumo/ and re-run this script." -ForegroundColor Yellow
    exit 1
}

Write-Host "`n[2/4] Verified Local Windows SUMO Installation:" -ForegroundColor Green
Write-Host "  Valid Path : $validSumoHome"
& (Join-Path $validSumoHome "bin\sumo.exe") --version | Select-Object -First 2 | ForEach-Object {
    Write-Host "  $_" -ForegroundColor White
}

# 3. Create or update .env with the verified SUMO_HOME path
Write-Host "`n[3/4] Updating .env with Verified SUMO_HOME:" -ForegroundColor Yellow
if (-not (Test-Path $envFilePath)) {
    if (Test-Path $envExamplePath) {
        Copy-Item $envExamplePath $envFilePath
        Write-Host "  Created .env from .env.example" -ForegroundColor Cyan
    } else {
        New-Item -ItemType File -Path $envFilePath -Force | Out-Null
    }
}

$escapedLine = "SUMO_HOME=`"$validSumoHome`""
$content = Get-Content -Path $envFilePath -Raw
if ($content -match '(?m)^\s*SUMO_HOME\s*=.*$') {
    $updated = [regex]::Replace($content, '(?m)^\s*SUMO_HOME\s*=.*$', $escapedLine)
} else {
    $updated = $content.TrimEnd() + "`r`n" + $escapedLine + "`r`n"
}
Set-Content -Path $envFilePath -Value $updated -Encoding UTF8
Write-Host "  [OK] .env updated -> $escapedLine" -ForegroundColor Green

# 4. Sync current PowerShell session environment & PATH
Write-Host "`n[4/4] Syncing Session Environment:" -ForegroundColor Yellow
$env:SUMO_HOME = $validSumoHome
$binDir = Join-Path $validSumoHome "bin"
if (-not (($env:Path -split ";") -contains $binDir)) {
    $env:Path = "$binDir;$env:Path"
}
Write-Host "  [OK] Current session SUMO_HOME & PATH synchronized." -ForegroundColor Green
Write-Host "  To persist permanently in Windows User Env Vars, run:" -ForegroundColor Cyan
Write-Host "    [Environment]::SetEnvironmentVariable('SUMO_HOME', '$validSumoHome', 'User')" -ForegroundColor Gray
