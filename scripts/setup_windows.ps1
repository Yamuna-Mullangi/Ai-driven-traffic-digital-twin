# Windows PowerShell One-Command Local Setup for NexusTwin ITS (SUMO + Python + PostgreSQL)
$ErrorActionPreference = "Stop"

Write-Host "=== NexusTwin ITS Windows Setup ===" -ForegroundColor Cyan

# 1. Verify SUMO_HOME
if (-not $env:SUMO_HOME) {
    $defaultSumo = "C:\Program Files (x86)\Eclipse\Sumo"
    if (Test-Path $defaultSumo) {
        $env:SUMO_HOME = $defaultSumo
        Write-Host "Detected SUMO_HOME at $defaultSumo" -ForegroundColor Green
    } else {
        Write-Warning "SUMO_HOME not set. Install Eclipse SUMO from https://eclipse.dev/sumo/ and set SUMO_HOME."
    }
}

# 2. Build SUMO network XML from nodes + edges
if (Get-Command netconvert -ErrorAction SilentlyContinue) {
    Write-Host "Compiling SUMO road network (sumo/intersection.net.xml)..."
    netconvert -n sumo/intersection.nod.xml -e sumo/intersection.edg.xml -o sumo/intersection.net.xml --tls.guess true
} else {
    Write-Warning "netconvert not in PATH. Add %SUMO_HOME%\bin to PATH and run: netconvert -n sumo/intersection.nod.xml -e sumo/intersection.edg.xml -o sumo/intersection.net.xml"
}

# 3. Create Python virtual environment and install dependencies
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# 4. Install frontend/Node dependencies
npm install

Write-Host "`nSetup complete! Next steps:" -ForegroundColor Green
Write-Host "  1. Download PEMS-BAY:    python scripts/download_pems_bay.py"
Write-Host "  2. Initialize Postgres:  python -c `"from backend.database import init_db; init_db()`""
Write-Host "  3. Start SUMO FastAPI:   uvicorn backend.main:app --host 0.0.0.0 --port 8000"
Write-Host "  4. Start Web Digital Twin: npm run dev"
