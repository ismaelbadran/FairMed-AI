# Starts the FairMed AI Backend (FastAPI, port 8765) and Frontend (Next.js, port 3000), each in its own PowerShell window,
# and returns immediately (it does not wait for the servers). Stop them with .\scripts\stop-all.ps1
# Usage:  .\scripts\start-all.ps1            (development)
#         .\scripts\start-all.ps1 -Production  (npm run build, then npm run start)
param([switch]$Production, [int]$BackendPort = 8765, [int]$FrontendPort = 3000)
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$fe = Join-Path $root "frontend"
if (-not (Test-Path $py)) { Write-Error "Missing .venv - see README (python -m venv .venv; pip install -r requirements.txt)"; exit 1 }
foreach ($p in @($BackendPort, $FrontendPort)) {
  if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { Write-Error "Port $p is already in use. Run .\scripts\stop-all.ps1 or pass -BackendPort / -FrontendPort."; exit 1 }
}
$origins = "http://localhost:$FrontendPort,http://127.0.0.1:$FrontendPort"
$api = "http://127.0.0.1:$BackendPort"
$backendCmd = "`$env:FRONTEND_ORIGINS='$origins'; Set-Location '$root'; & '$py' -m uvicorn backend.main:app --port $BackendPort"
# The Frontend port goes through the PORT variable: PowerShell swallows "--", so "npm run start -- -p 3000" would lose the flag.
$next = if ($Production) { "npm run build; npm run start" } else { "npm run dev" }
$frontendCmd = "`$env:PORT='$FrontendPort'; `$env:NEXT_PUBLIC_API_BASE_URL='$api'; Set-Location '$fe'; $next"
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoExit", "-Command", $backendCmd | Out-Null
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoExit", "-Command", $frontendCmd | Out-Null
Write-Host "Backend : $api/docs   (health: $api/api/health)"
Write-Host "Frontend: http://localhost:$FrontendPort   (production build takes ~1 minute before it answers)"
